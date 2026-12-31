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
}
