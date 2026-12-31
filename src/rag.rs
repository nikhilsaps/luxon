//! RAG (retrieval-augmented generation). Mirrors Jan's design: documents are
//! attached to a thread, chunked (512 chars / 64 overlap), embedded, and
//! stored in a per-thread vector index. The model reaches them through three
//! internal tools wired into the same tool-calling loop as MCP:
//!   - list_attachments: what files are indexed on this thread
//!   - retrieve: semantic search, returns top_k cited snippets
//!   - get_chunks: fetch a chunk range from one file
//!
//! Embeddings go through an OpenAI-compatible /v1/embeddings endpoint (a cloud
//! provider or a local llama-server embedding model), so there is no heavy
//! in-process model dependency.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const CHUNK_SIZE_CHARS: usize = 512;
pub const OVERLAP_CHARS: usize = 64;
pub const DEFAULT_TOP_K: usize = 3;

/// Split text into overlapping character windows, on word-ish boundaries where
/// possible. Returns chunks in document order.
pub fn chunk_text(text: &str, size: usize, overlap: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let size = size.max(1);
    let overlap = overlap.min(size - 1);
    let step = size - overlap;
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let end = (start + size).min(chars.len());
        let chunk: String = chars[start..end].iter().collect();
        let trimmed = chunk.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
        if end == chars.len() {
            break;
        }
        start += step;
    }
    out
}

/// Cosine similarity of two equal-length vectors. Returns 0.0 on mismatch or
/// zero-norm.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

// ---------------------------------------------------------------------------
// Persistent per-thread index
// ---------------------------------------------------------------------------

#[derive(Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub order: usize,
    pub text: String,
    pub embedding: Vec<f32>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct IndexedFile {
    pub file_id: String,
    pub name: String,
    pub chunks: Vec<Chunk>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct ThreadIndex {
    pub files: Vec<IndexedFile>,
}

impl ThreadIndex {
    pub fn total_chunks(&self) -> usize {
        self.files.iter().map(|f| f.chunks.len()).sum()
    }

    /// Top-k chunks by cosine similarity to a query embedding, optionally
    /// filtered to a set of file ids. Returns (file_name, file_id, order,
    /// score, text).
    pub fn retrieve(
        &self,
        query_emb: &[f32],
        top_k: usize,
        file_ids: &[String],
    ) -> Vec<(String, String, usize, f32, String)> {
        let mut scored: Vec<(String, String, usize, f32, String)> = Vec::new();
        for f in &self.files {
            if !file_ids.is_empty() && !file_ids.contains(&f.file_id) {
                continue;
            }
            for c in &f.chunks {
                let score = cosine(query_emb, &c.embedding);
                scored.push((f.name.clone(), f.file_id.clone(), c.order, score, c.text.clone()));
            }
        }
        scored.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k.max(1));
        scored
    }

    pub fn get_chunks(&self, file_id: &str, start: usize, end: usize) -> Vec<(usize, String)> {
        self.files
            .iter()
            .find(|f| f.file_id == file_id)
            .map(|f| {
                f.chunks
                    .iter()
                    .filter(|c| c.order >= start && c.order <= end)
                    .map(|c| (c.order, c.text.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// OpenAI tool definitions for the three RAG internal tools. Names are plain
/// (no server prefix) so they read like Jan's internal tools.
pub fn tool_defs(top_k_cap: usize) -> Vec<Value> {
    let cap = top_k_cap.max(1);
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "list_attachments",
                "description": "List files attached to and indexed on the current thread.",
                "parameters": { "type": "object", "properties": {}, "required": [] }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "retrieve",
                "description": "Retrieve relevant snippets from locally attached, indexed documents. Pass a search query only, not raw document text.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "What to search for" },
                        "top_k": { "type": "number", "description": "Max snippets to return", "minimum": 1, "maximum": cap, "default": DEFAULT_TOP_K },
                        "file_ids": { "type": "array", "items": { "type": "string" }, "description": "Optional: restrict to these file ids" }
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "get_chunks",
                "description": "Fetch chunks from one file by inclusive order range. For a single chunk use start_order == end_order.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_id": { "type": "string" },
                        "start_order": { "type": "number" },
                        "end_order": { "type": "number" }
                    },
                    "required": ["file_id", "start_order", "end_order"]
                }
            }
        }),
    ]
}

/// True if a tool name belongs to the RAG internal set.
pub fn is_rag_tool(name: &str) -> bool {
    matches!(name, "list_attachments" | "retrieve" | "get_chunks")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunking_overlaps_and_covers() {
        let text: String = (0..1000).map(|i| ((b'a' + (i % 26) as u8) as char)).collect();
        let chunks = chunk_text(&text, 512, 64);
        assert!(chunks.len() >= 2, "long text splits");
        // consecutive chunks overlap by `overlap` chars
        let a: Vec<char> = chunks[0].chars().collect();
        let b: Vec<char> = chunks[1].chars().collect();
        let tail: String = a[a.len() - 64..].iter().collect();
        let head: String = b[..64].iter().collect();
        assert_eq!(tail, head, "64-char overlap preserved");
    }

    #[test]
    fn cosine_basics() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(cosine(&[1.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn retrieve_ranks_by_similarity() {
        let idx = ThreadIndex {
            files: vec![IndexedFile {
                file_id: "f1".into(),
                name: "doc.txt".into(),
                chunks: vec![
                    Chunk { order: 0, text: "cats".into(), embedding: vec![1.0, 0.0] },
                    Chunk { order: 1, text: "dogs".into(), embedding: vec![0.0, 1.0] },
                ],
            }],
        };
        let hits = idx.retrieve(&[0.9, 0.1], 1, &[]);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].4, "cats");
    }

    // Deterministic fake /v1/embeddings: any text mentioning "cat" maps to
    // [1,0], anything else to [0,1]. Exercises the real HTTP embed path.
    #[test]
    #[ignore]
    fn rag_embed_and_retrieve_roundtrip() {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let addr = server.server_addr().to_ip().unwrap();
        let base = format!("http://{}:{}/v1", addr.ip(), addr.port());
        let handle = std::thread::spawn(move || {
            for mut req in server.incoming_requests() {
                let mut b = String::new();
                use std::io::Read;
                let _ = req.as_reader().read_to_string(&mut b);
                let v: Value = serde_json::from_str(&b).unwrap();
                let inputs = v["input"].as_array().cloned().unwrap_or_default();
                let data: Vec<Value> = inputs
                    .iter()
                    .map(|t| {
                        let s = t.as_str().unwrap_or("").to_lowercase();
                        let emb = if s.contains("cat") { [1.0, 0.0] } else { [0.0, 1.0] };
                        json!({ "embedding": emb })
                    })
                    .collect();
                let payload = json!({ "data": data }).to_string();
                let resp = tiny_http::Response::from_string(payload).with_header(
                    "Content-Type: application/json".parse::<tiny_http::Header>().unwrap(),
                );
                let _ = req.respond(resp);
            }
        });

        let cfg = EmbedConfig {
            base_url: base,
            api_key: String::new(),
            model: "fake-embed".into(),
        };
        assert!(cfg.is_ready());

        // Ingest two short docs (each one chunk).
        let cats = build_indexed_file(&cfg, "cats.txt", "a fluffy cat purrs on the mat").unwrap();
        let cars = build_indexed_file(&cfg, "cars.txt", "a fast engine roars down the road").unwrap();
        assert_eq!(cats.chunks.len(), 1);
        let mut index = ThreadIndex::default();
        index.files.push(cats);
        index.files.push(cars);
        assert_eq!(index.total_chunks(), 2);

        let rag = RagState::new(cfg);

        // list_attachments
        let la = rag.handle(&index, "list_attachments", json!({})).unwrap();
        assert!(la.text.contains("cats.txt"), "lists cats.txt: {}", la.text);
        assert!(la.text.contains("cars.txt"));

        // retrieve a cat query -> cats.txt ranks top
        let r = rag
            .handle(&index, "retrieve", json!({ "query": "tell me about a cat", "top_k": 1 }))
            .unwrap();
        assert!(!r.is_error);
        assert!(r.text.contains("cats.txt"), "cat query retrieves cats.txt: {}", r.text);
        assert!(r.text.contains("fluffy cat"), "returns the cat snippet: {}", r.text);
        assert!(!r.text.contains("cars.txt"), "does not return the car doc");

        drop(handle);
        println!("RAG roundtrip ok: ingest -> embed -> retrieve cited cats.txt");
    }
}

// ---------------------------------------------------------------------------
// Embeddings (OpenAI-compatible /v1/embeddings)
// ---------------------------------------------------------------------------

/// Embedding endpoint config. base_url already includes the provider root
/// (e.g. https://api.openai.com/v1 or http://127.0.0.1:8080/v1).
#[derive(Clone, Default)]
pub struct EmbedConfig {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

impl EmbedConfig {
    pub fn is_ready(&self) -> bool {
        !self.base_url.is_empty() && !self.model.is_empty()
    }
}

/// Chunk + embed a document into an IndexedFile ready to push onto a
/// ThreadIndex. `name` is the display name (file name); a fresh file_id is
/// minted. Blocks on the embeddings endpoint.
pub fn build_indexed_file(
    cfg: &EmbedConfig,
    name: &str,
    text: &str,
) -> Result<IndexedFile, String> {
    let pieces = chunk_text(text, CHUNK_SIZE_CHARS, OVERLAP_CHARS);
    if pieces.is_empty() {
        return Err("document is empty after chunking".into());
    }
    let embeddings = embed_texts(cfg, &pieces)?;
    if embeddings.len() != pieces.len() {
        return Err(format!(
            "embedding count {} != chunk count {}",
            embeddings.len(),
            pieces.len()
        ));
    }
    let chunks = pieces
        .into_iter()
        .zip(embeddings)
        .enumerate()
        .map(|(order, (text, embedding))| Chunk { order, text, embedding })
        .collect();
    Ok(IndexedFile {
        file_id: uuid::Uuid::new_v4().simple().to_string(),
        name: name.to_string(),
        chunks,
    })
}

/// Embed a batch of texts. Returns one vector per input, in order.
pub fn embed_texts(cfg: &EmbedConfig, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
    if !cfg.is_ready() {
        return Err("no embedding model configured".into());
    }
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let url = format!("{}/embeddings", cfg.base_url.trim_end_matches('/'));
    let mut req = ureq::post(&url).header("Content-Type", "application/json");
    if !cfg.api_key.is_empty() {
        req = req.header("Authorization", &format!("Bearer {}", cfg.api_key));
    }
    let body = json!({ "model": cfg.model, "input": texts });
    let mut resp = match req.send_json(&body) {
        Ok(r) => r,
        Err(ureq::Error::StatusCode(code)) => return Err(format!("embeddings HTTP {code}")),
        Err(e) => return Err(format!("embeddings request failed: {e}")),
    };
    let v: Value = resp
        .body_mut()
        .read_json()
        .map_err(|e| format!("bad embeddings response: {e}"))?;
    let arr = v["data"]
        .as_array()
        .ok_or("embeddings response missing data[]")?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let emb = item["embedding"]
            .as_array()
            .ok_or("embedding entry missing vector")?
            .iter()
            .map(|x| x.as_f64().unwrap_or(0.0) as f32)
            .collect();
        out.push(emb);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// RagState + Router: execute the three internal tools for the active thread
// ---------------------------------------------------------------------------

use crate::mcp::{McpManager, ToolExec, ToolResult};
use std::sync::Arc;

/// Shared RAG state: embed config + a function to load a thread's index.
/// Index loading is delegated to the store via a boxed loader so rag.rs stays
/// free of store wiring.
#[derive(Clone)]
pub struct RagState {
    pub embed: EmbedConfig,
    pub top_k_cap: usize,
}

impl RagState {
    pub fn new(embed: EmbedConfig) -> Self {
        Self { embed, top_k_cap: 10 }
    }

    /// Execute a RAG tool against a thread's index.
    pub fn handle(&self, index: &ThreadIndex, name: &str, args: Value) -> Result<ToolResult, String> {
        match name {
            "list_attachments" => {
                let lines: Vec<String> = index
                    .files
                    .iter()
                    .map(|f| format!("- {} (id={}, {} chunks)", f.name, f.file_id, f.chunks.len()))
                    .collect();
                let text = if lines.is_empty() {
                    "No files attached to this thread.".to_string()
                } else {
                    format!("Attached files:\n{}", lines.join("\n"))
                };
                Ok(ToolResult { text, is_error: false })
            }
            "retrieve" => {
                let query = args["query"].as_str().unwrap_or("").to_string();
                if query.trim().is_empty() {
                    return Err("retrieve needs a non-empty query".into());
                }
                let top_k = args["top_k"].as_u64().unwrap_or(DEFAULT_TOP_K as u64) as usize;
                let file_ids: Vec<String> = args["file_ids"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                    .unwrap_or_default();
                let q_emb = embed_texts(&self.embed, &[query])?
                    .into_iter()
                    .next()
                    .ok_or("failed to embed query")?;
                let hits = index.retrieve(&q_emb, top_k, &file_ids);
                if hits.is_empty() {
                    return Ok(ToolResult { text: "No relevant snippets found.".into(), is_error: false });
                }
                let text = hits
                    .iter()
                    .map(|(name, fid, order, score, t)| {
                        format!("[{name} #{order} id={fid} score={score:.3}]\n{t}")
                    })
                    .collect::<Vec<_>>()
                    .join("\n\n");
                Ok(ToolResult { text, is_error: false })
            }
            "get_chunks" => {
                let file_id = args["file_id"].as_str().unwrap_or("");
                let start = args["start_order"].as_u64().unwrap_or(0) as usize;
                let end = args["end_order"].as_u64().unwrap_or(start as u64) as usize;
                let chunks = index.get_chunks(file_id, start, end);
                if chunks.is_empty() {
                    return Ok(ToolResult { text: "No chunks in that range.".into(), is_error: false });
                }
                let text = chunks
                    .iter()
                    .map(|(o, t)| format!("#{o}\n{t}"))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                Ok(ToolResult { text, is_error: false })
            }
            _ => Err(format!("unknown rag tool: {name}")),
        }
    }
}

/// Routes a tool call to RAG internal tools or the MCP manager. Holds the
/// active thread's index snapshot so retrieve/list/get_chunks have data.
pub struct Router {
    pub mcp: McpManager,
    pub rag: Option<RagState>,
    pub index: ThreadIndex,
}

impl ToolExec for Router {
    fn call(&self, name: &str, args: Value) -> Result<ToolResult, String> {
        if is_rag_tool(name) {
            match &self.rag {
                Some(r) => r.handle(&self.index, name, args),
                None => Err("RAG is not configured (no embedding model)".into()),
            }
        } else {
            self.mcp.call(name, args)
        }
    }
}

/// Convenience: build an Arc<dyn ToolExec> router.
pub fn make_router(mcp: McpManager, rag: Option<RagState>, index: ThreadIndex) -> Arc<dyn ToolExec> {
    Arc::new(Router { mcp, rag, index })
}
