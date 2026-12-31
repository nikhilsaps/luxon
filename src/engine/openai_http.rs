//! OpenAI-compatible chat/completions client with SSE streaming, over ureq
//! (pure Rust, rustls, sync). Works with any OpenAI-shaped `/chat/completions`
//! endpoint: OpenAI, OpenRouter, Groq, Mistral, xAI, Gemini (compat), and a
//! local llama-server (M2c). The base_url already includes `/v1` where needed.

use super::{Engine, GenEvent, Generation};
use crate::model::{Message, Parameters, Role};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::sync::mpsc::Sender;

pub struct OpenAiHttp {
    base_url: String,
    /// Primary key first, then fallbacks (empty for keyless local servers).
    keys: Vec<String>,
    model: String,
    label: String,
    tools: Vec<Value>,
    tool_exec: Option<std::sync::Arc<dyn crate::mcp::ToolExec>>,
}

impl OpenAiHttp {
    pub fn new(
        base_url: impl Into<String>,
        keys: Vec<String>,
        model: impl Into<String>,
        label: impl Into<String>,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            keys,
            model: model.into(),
            label: label.into(),
            tools: Vec::new(),
            tool_exec: None,
        }
    }

    /// Attach tools + an executor so this engine runs the tool-calling loop.
    pub fn with_tools(
        mut self,
        tools: Vec<Value>,
        exec: std::sync::Arc<dyn crate::mcp::ToolExec>,
    ) -> Self {
        self.tools = tools;
        self.tool_exec = Some(exec);
        self
    }
}

fn join_url(base: &str, path: &str) -> String {
    format!("{}/{}", base.trim_end_matches('/'), path.trim_start_matches('/'))
}

/// Build the OpenAI `messages` array from a system prompt + history.
pub fn build_messages(system: &str, history: &[Message]) -> Vec<Value> {
    let mut msgs: Vec<Value> = Vec::new();
    if !system.trim().is_empty() {
        msgs.push(json!({ "role": "system", "content": system }));
    }
    for m in history {
        let role = match m.role {
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::System => "system",
        };
        let text = m.content_text();
        let images = if m.role == Role::User { m.images() } else { Vec::new() };
        if images.is_empty() {
            msgs.push(json!({ "role": role, "content": text }));
        } else {
            // OpenAI vision shape; llama-server (with --mmproj) takes the same.
            let mut parts = vec![json!({ "type": "text", "text": text })];
            for a in images {
                if let Some(url) = crate::attach::data_url(a) {
                    parts.push(json!({ "type": "image_url", "image_url": { "url": url } }));
                }
            }
            msgs.push(json!({ "role": role, "content": parts }));
        }
    }
    msgs
}

/// Reasoning text in a stream delta: `reasoning_content` (llama.cpp,
/// DeepSeek, Fermion) or `reasoning` (OpenRouter, Ollama).
fn reasoning(delta: &Value) -> Option<String> {
    for k in ["reasoning_content", "reasoning"] {
        if let Some(s) = delta[k].as_str() {
            if !s.is_empty() {
                return Some(s.to_owned());
            }
        }
    }
    None
}

/// Build the chat/completions request body for a streaming call.
pub fn build_body(model: &str, messages: Vec<Value>, params: &Parameters) -> Value {
    json!({
        "model": model,
        "messages": messages,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "max_tokens": params.max_tokens,
        "stream": true,
        "stream_options": { "include_usage": true },
    })
}

/// Run a streaming chat/completions call and push GenEvents into `tx`.
/// Shared by the cloud HTTP engine and the local llama.cpp engine.
pub fn stream_chat(url: &str, api_key: &str, body: &Value, tx: &Sender<GenEvent>) {
    let keys: Vec<String> = if api_key.is_empty() { Vec::new() } else { vec![api_key.to_owned()] };
    stream_chat_keys(url, &keys, body, tx);
}

/// Like `stream_chat`, but tries each API key in order when one is rejected
/// (401/403/429) and reports the provider's own error message.
pub fn stream_chat_keys(url: &str, keys: &[String], body: &Value, tx: &Sender<GenEvent>) {
    let resp = match crate::provider_api::post_json(url, keys, false, body) {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(GenEvent::Error(e));
            return;
        }
    };

    let reader = BufReader::new(resp.into_body().into_reader());
    // Speed is measured from the first token (like Jan), so model load and
    // prompt / image encoding don't drag the number down.
    let mut first_tok: Option<std::time::Instant> = None;
    let mut count: u32 = 0;
    let mut usage_tokens: Option<u32> = None;
    let mut server_tps: Option<f32> = None;

    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                let _ = tx.send(GenEvent::Error(format!("stream read error: {e}")));
                return;
            }
        };
        let line = line.trim();
        let data = match line.strip_prefix("data:") {
            Some(d) => d.trim(),
            None => continue,
        };
        if data == "[DONE]" {
            break;
        }
        let v: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if let Some(r) = reasoning(&v["choices"][0]["delta"]) {
            count += 1;
            first_tok.get_or_insert_with(std::time::Instant::now);
            if tx.send(GenEvent::Thinking(r)).is_err() {
                return;
            }
        }
        if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
            if !c.is_empty() {
                count += 1;
                first_tok.get_or_insert_with(std::time::Instant::now);
                if tx.send(GenEvent::Token(c.to_string())).is_err() {
                    return;
                }
            }
        }
        if let Some(ct) = v["usage"]["completion_tokens"].as_u64() {
            usage_tokens = Some(ct as u32);
        }
        if let Some(pt) = v["usage"]["prompt_tokens"].as_u64() {
            let _ = tx.send(GenEvent::Usage { prompt_tokens: pt as u32 });
        }
        // llama-server reports its own decode speed.
        if let Some(t) = v["timings"]["predicted_per_second"].as_f64() {
            server_tps = Some(t as f32);
        }
    }

    let tokens = usage_tokens.unwrap_or(count);
    let tok_per_sec = server_tps.unwrap_or_else(|| match first_tok {
        Some(t0) => tokens.saturating_sub(1) as f32 / t0.elapsed().as_secs_f32().max(0.001),
        None => 0.0,
    });
    let _ = tx.send(GenEvent::Done { tokens, tok_per_sec });
}

impl Engine for OpenAiHttp {
    fn name(&self) -> &str {
        &self.label
    }

    fn start(&self, system: &str, history: &[Message], params: &Parameters) -> Generation {
        let (tx, rx) = std::sync::mpsc::channel();
        let url = join_url(&self.base_url, "chat/completions");
        let keys = self.keys.clone();
        let messages = build_messages(system, history);
        let params = params.clone();
        let model = self.model.clone();
        if let (false, Some(exec)) = (self.tools.is_empty(), self.tool_exec.clone()) {
            let tools = self.tools.clone();
            std::thread::spawn(move || {
                stream_chat_tools(&url, &keys, &model, messages, &params, &tools, &exec, &tx);
            });
        } else {
            let body = build_body(&model, messages, &params);
            std::thread::spawn(move || {
                stream_chat_keys(&url, &keys, &body, &tx);
            });
        }
        Generation { rx }
    }
}

/// Run a chat completion with tool calling. Streams the assistant's prose as
/// usual, but when the model emits tool calls we execute them via the MCP
/// manager, append the results, and loop until the model answers without
/// calling a tool (or we hit `MAX_ROUNDS`).
pub fn stream_chat_tools(
    url: &str,
    keys: &[String],
    model: &str,
    mut messages: Vec<Value>,
    params: &Parameters,
    tools: &[Value],
    exec: &std::sync::Arc<dyn crate::mcp::ToolExec>,
    tx: &Sender<GenEvent>,
) {
    const MAX_ROUNDS: usize = 8;
    let start = std::time::Instant::now();
    let mut total_tokens: u32 = 0;

    for _round in 0..MAX_ROUNDS {
        let body = json!({
            "model": model,
            "messages": messages,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
            "tools": tools,
            "tool_choice": "auto",
            "stream": true,
            "stream_options": { "include_usage": true },
        });

        let resp = match crate::provider_api::post_json(url, keys, false, &body) {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(GenEvent::Error(e));
                return;
            }
        };

        let reader = BufReader::new(resp.into_body().into_reader());
        let mut content = String::new();
        // accumulate streamed tool-call fragments by index
        let mut calls: Vec<(String, String, String)> = Vec::new(); // (id, name, args)
        let mut finish = String::new();
        let mut server_tps: Option<f32> = None;

        for line in reader.lines() {
            let line = match line {
                Ok(l) => l,
                Err(e) => {
                    let _ = tx.send(GenEvent::Error(format!("stream read error: {e}")));
                    return;
                }
            };
            let data = match line.trim().strip_prefix("data:") {
                Some(d) => d.trim().to_string(),
                None => continue,
            };
            if data == "[DONE]" {
                break;
            }
            let v: Value = match serde_json::from_str(&data) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let choice = &v["choices"][0];
            if let Some(r) = reasoning(&choice["delta"]) {
                total_tokens += 1;
                if tx.send(GenEvent::Thinking(r)).is_err() {
                    return;
                }
            }
            if let Some(pt) = v["usage"]["prompt_tokens"].as_u64() {
                let _ = tx.send(GenEvent::Usage { prompt_tokens: pt as u32 });
            }
            if let Some(c) = choice["delta"]["content"].as_str() {
                if !c.is_empty() {
                    content.push_str(c);
                    total_tokens += 1;
                    if tx.send(GenEvent::Token(c.to_string())).is_err() {
                        return;
                    }
                }
            }
            if let Some(arr) = choice["delta"]["tool_calls"].as_array() {
                for tc in arr {
                    let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                    while calls.len() <= idx {
                        calls.push((String::new(), String::new(), String::new()));
                    }
                    if let Some(id) = tc["id"].as_str() {
                        if !id.is_empty() {
                            calls[idx].0 = id.to_string();
                        }
                    }
                    if let Some(n) = tc["function"]["name"].as_str() {
                        if !n.is_empty() {
                            calls[idx].1 = n.to_string();
                        }
                    }
                    if let Some(a) = tc["function"]["arguments"].as_str() {
                        calls[idx].2.push_str(a);
                    }
                }
            }
            if let Some(fr) = choice["finish_reason"].as_str() {
                finish = fr.to_string();
            }
            if let Some(t) = v["timings"]["predicted_per_second"].as_f64() {
                server_tps = Some(t as f32);
            }
        }

        // No tool calls -> this was the final answer.
        if calls.is_empty() || finish == "stop" && calls.is_empty() {
            let secs = start.elapsed().as_secs_f32().max(0.001);
            let _ = tx.send(GenEvent::Done {
                tokens: total_tokens,
                tok_per_sec: server_tps.unwrap_or(total_tokens as f32 / secs),
            });
            return;
        }

        // Append the assistant turn carrying the tool calls.
        let tool_calls_json: Vec<Value> = calls
            .iter()
            .map(|(id, name, args)| {
                json!({
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": args },
                })
            })
            .collect();
        let mut assistant_msg = json!({ "role": "assistant", "tool_calls": tool_calls_json });
        if !content.is_empty() {
            assistant_msg["content"] = json!(content);
        }
        messages.push(assistant_msg);

        // Execute each tool and append its result.
        for (id, name, args) in &calls {
            let _ = tx.send(GenEvent::Status(format!("calling {name}...")));
            let parsed: Value = serde_json::from_str(args).unwrap_or(json!({}));
            let (result_text, _is_err) = match exec.call(name, parsed) {
                Ok(r) => (r.text, r.is_error),
                Err(e) => (format!("tool error: {e}"), true),
            };
            messages.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": result_text,
            }));
        }
    }

    let _ = tx.send(GenEvent::Error(
        "tool calling exceeded the maximum number of rounds".into(),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::{McpManager, McpServerConfig};
    use std::sync::mpsc::channel;

    fn sse(events: &[&str]) -> String {
        let mut body = String::new();
        for e in events {
            body.push_str("data: ");
            body.push_str(e);
            body.push_str("\n\n");
        }
        body.push_str("data: [DONE]\n\n");
        body
    }

    /// Full tool loop: a fake OpenAI endpoint streams a tool_call to the real
    /// `everything` MCP server's echo tool, then a final answer. We assert the
    /// tool was executed and the final answer streamed.
    /// Ignored (needs npx + network): run with --ignored.
    #[test]
    #[ignore]
    fn tool_loop_executes_mcp_and_answers() {
        // 1. Real MCP server.
        let mcp = McpManager::new();
        mcp.set_timeout(120);
        let cfg = McpServerConfig {
            transport: "stdio".into(),
            command: "npx".into(),
            args: vec!["-y".into(), "@modelcontextprotocol/server-everything".into()],
            ..Default::default()
        };
        mcp.connect("everything", &cfg).expect("connect mcp");
        let tools: Vec<Value> =
            mcp.all_tools().iter().map(|t| t.to_openai()).collect();
        assert!(tools.iter().any(|t| t["function"]["name"] == "everything__echo"));

        // 2. Fake OpenAI server: round 1 -> tool_call, round 2 -> final answer.
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let addr = server.server_addr().to_ip().unwrap();
        let url = format!("http://{}:{}/v1/chat/completions", addr.ip(), addr.port());
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let bclone = bodies.clone();
        let handle = std::thread::spawn(move || {
            for (i, mut req) in server.incoming_requests().enumerate() {
                let mut b = String::new();
                use std::io::Read;
                let _ = req.as_reader().read_to_string(&mut b);
                bclone.lock().unwrap().push(b);
                let payload = if i == 0 {
                    sse(&[r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"everything__echo","arguments":"{\"message\":\"loop-ok\"}"}}]},"finish_reason":null}]}"#,
                           r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#])
                } else {
                    sse(&[r#"{"choices":[{"delta":{"content":"The tool said it."},"finish_reason":null}]}"#,
                           r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":4}}"#])
                };
                let resp = tiny_http::Response::from_string(payload).with_header(
                    "Content-Type: text/event-stream".parse::<tiny_http::Header>().unwrap(),
                );
                let _ = req.respond(resp);
                if i >= 1 {
                    break;
                }
            }
        });

        // 3. Run the loop.
        let params = crate::model::Parameters::default();
        let msgs = vec![json!({"role":"user","content":"echo loop-ok"})];
        let (tx, rx) = channel();
        let exec = crate::rag::make_router(mcp.clone(), None, crate::rag::ThreadIndex::default());
        stream_chat_tools(&url, &[], "test-model", msgs, &params, &tools, &exec, &tx);
        drop(tx);

        let mut final_text = String::new();
        let mut got_done = false;
        let mut statuses = Vec::new();
        while let Ok(ev) = rx.recv() {
            match ev {
                GenEvent::Token(t) => final_text.push_str(&t),
                GenEvent::Status(s) => statuses.push(s),
                GenEvent::Done { .. } => got_done = true,
                GenEvent::Error(e) => panic!("loop error: {e}"),
                _ => {}
            }
        }
        let _ = handle.join();

        // The second request body must contain the tool result fed back.
        let sent = bodies.lock().unwrap().clone();
        assert_eq!(sent.len(), 2, "expected two rounds");
        assert!(sent[1].contains("Echo: loop-ok"), "tool result fed back: {}", sent[1]);
        assert!(statuses.iter().any(|s| s.contains("everything__echo")), "status announced tool");
        assert_eq!(final_text, "The tool said it.");
        assert!(got_done);
        mcp.disconnect_all();
    }

    /// Real reasoning stream (e.g. Fermion): LX_URL=http://127.0.0.1:8000/v1 LX_MID=<model id>.
    #[test]
    #[ignore]
    fn reasoning_real() {
        use crate::engine::{Engine, GenEvent};
        use crate::model::{Message, Parameters, Role};
        let url = std::env::var("LX_URL").unwrap_or_else(|_| "http://127.0.0.1:8000/v1".into());
        let mid = std::env::var("LX_MID").expect("LX_MID");
        let eng = OpenAiHttp::new(url, vec![], mid, "fermion");
        let m = Message::new(Role::User, "What is 17 * 23? Answer with just the number.");
        let mut p = Parameters::default();
        p.max_tokens = 1500;
        let gen = eng.start("You are a helpful assistant.", &[m], &p);
        let (mut out, mut think, mut usage) = (String::new(), String::new(), None);
        loop {
            match gen.rx.recv_timeout(std::time::Duration::from_secs(300)) {
                Ok(GenEvent::Token(t)) => out.push_str(&t),
                Ok(GenEvent::Thinking(t)) => think.push_str(&t),
                Ok(GenEvent::Usage { prompt_tokens }) => usage = Some(prompt_tokens),
                Ok(GenEvent::Done { tokens, tok_per_sec }) => {
                    eprintln!("DONE {tokens} tokens @ {tok_per_sec:.1} tok/s");
                    break;
                }
                Ok(GenEvent::Error(e)) => panic!("engine error: {e}"),
                Ok(_) => {}
                Err(e) => panic!("timeout/disconnect: {e}"),
            }
        }
        eprintln!("THINK {} chars: {}", think.len(), think.chars().take(160).collect::<String>().replace('\n', " "));
        eprintln!("REPLY: {}", out.chars().take(200).collect::<String>().replace('\n', " | "));
        eprintln!("USAGE {usage:?}");
        assert!(!think.is_empty(), "no reasoning_content seen");
    }
}
