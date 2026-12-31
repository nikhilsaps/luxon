//! A local OpenAI-compatible HTTP server (Jan's "Local API Server").
//!
//! Exposes `GET /v1/models` and `POST /v1/chat/completions` on 127.0.0.1 so
//! other apps can talk to whatever model luxon currently has selected. Backed
//! by the exact same `EngineConfig` the GUI uses, so behaviour is identical.
//! Streaming (`stream: true`) is real SSE, driven token-by-token off the
//! engine's channel through a `Read` adapter.

use crate::engine::llamacpp::LlamaManager;
use crate::engine::{EngineConfig, GenEvent};
use crate::model::{Message, Parameters, Role};
use serde_json::{json, Value};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub struct LocalServer {
    running: Arc<AtomicBool>,
    port: u16,
    last_error: Arc<Mutex<Option<String>>>,
}

impl Default for LocalServer {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalServer {
    pub fn new() -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            port: 0,
            last_error: Arc::new(Mutex::new(None)),
        }
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|e| e.clone())
    }

    pub fn start(
        &mut self,
        port: u16,
        cfg: Arc<Mutex<EngineConfig>>,
        llama: Arc<Mutex<LlamaManager>>,
    ) -> Result<(), String> {
        if self.is_running() {
            return Ok(());
        }
        let server = tiny_http::Server::http(("127.0.0.1", port))
            .map_err(|e| format!("bind 127.0.0.1:{port} failed: {e}"))?;
        self.port = port;
        self.running.store(true, Ordering::Relaxed);
        if let Ok(mut e) = self.last_error.lock() {
            *e = None;
        }
        let running = self.running.clone();
        std::thread::spawn(move || {
            loop {
                if !running.load(Ordering::Relaxed) {
                    break;
                }
                match server.recv_timeout(Duration::from_millis(400)) {
                    Ok(Some(req)) => handle(req, &cfg, &llama),
                    Ok(None) => continue,
                    Err(_) => break,
                }
            }
            // `server` drops here, releasing the port.
        });
        Ok(())
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
    }
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn json_response(status: u16, body: String) -> tiny_http::Response<std::io::Cursor<Vec<u8>>> {
    let data = body.into_bytes();
    let header = tiny_http::Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..])
        .expect("valid header");
    tiny_http::Response::from_data(data)
        .with_status_code(status)
        .with_header(header)
}

fn handle(
    mut req: tiny_http::Request,
    cfg: &Arc<Mutex<EngineConfig>>,
    llama: &Arc<Mutex<LlamaManager>>,
) {
    let url = req.url().to_string();
    let method = req.method().to_string().to_uppercase();

    // ---- GET /v1/models ----
    if method == "GET" && url.starts_with("/v1/models") {
        let label = cfg.lock().map(|c| c.label()).unwrap_or_else(|_| "mock".into());
        let body = json!({
            "object": "list",
            "data": [{ "id": label, "object": "model", "owned_by": "luxon" }],
        });
        let _ = req.respond(json_response(200, body.to_string()));
        return;
    }

    // ---- POST /v1/chat/completions ----
    if method == "POST" && url.starts_with("/v1/chat/completions") {
        let mut raw = String::new();
        if req.as_reader().read_to_string(&mut raw).is_err() {
            let _ = req.respond(json_response(400, err_json("could not read request body")));
            return;
        }
        let parsed: Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                let _ = req.respond(json_response(400, err_json(&format!("bad json: {e}"))));
                return;
            }
        };

        let (system, history) = split_messages(&parsed);
        let params = params_from(&parsed);
        let stream = parsed.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

        let (engine, model_label) = {
            let c = cfg.lock().expect("cfg");
            (c.build(llama.clone()), c.label())
        };
        let gen = engine.start(&system, &history, &params);

        if stream {
            let header =
                tiny_http::Header::from_bytes(&b"Content-Type"[..], &b"text/event-stream"[..])
                    .expect("valid header");
            let reader = SseReader::new(gen.rx, model_label);
            let response = tiny_http::Response::new(
                tiny_http::StatusCode(200),
                vec![header],
                reader,
                None,
                None,
            );
            let _ = req.respond(response);
        } else {
            // Drain the whole generation, then answer in one shot.
            let mut text = String::new();
            let mut tokens = 0u32;
            let mut error: Option<String> = None;
            while let Ok(ev) = gen.rx.recv() {
                match ev {
                    GenEvent::Token(t) => text.push_str(&t),
                    GenEvent::Done { tokens: n, .. } => {
                        tokens = n;
                        break;
                    }
                    GenEvent::Error(e) => {
                        error = Some(e);
                        break;
                    }
                    _ => {}
                }
            }
            if let Some(e) = error {
                let _ = req.respond(json_response(500, err_json(&e)));
                return;
            }
            let body = json!({
                "id": format!("chatcmpl-{}", now_secs()),
                "object": "chat.completion",
                "created": now_secs(),
                "model": model_label,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": text },
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": tokens,
                    "total_tokens": tokens,
                },
            });
            let _ = req.respond(json_response(200, body.to_string()));
        }
        return;
    }

    // ---- fallback ----
    let _ = req.respond(json_response(404, err_json("not found")));
}

fn err_json(msg: &str) -> String {
    json!({ "error": { "message": msg, "type": "luxon_error" } }).to_string()
}

/// Split an OpenAI `messages` array into a system prompt + role/text history.
fn split_messages(v: &Value) -> (String, Vec<Message>) {
    let mut system = String::new();
    let mut history: Vec<Message> = Vec::new();
    if let Some(arr) = v.get("messages").and_then(|m| m.as_array()) {
        for m in arr {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            let content = m
                .get("content")
                .and_then(|c| c.as_str())
                .map(|s| s.to_owned())
                .unwrap_or_default();
            match role {
                "system" => {
                    if system.is_empty() {
                        system = content;
                    } else {
                        system.push('\n');
                        system.push_str(&content);
                    }
                }
                "assistant" => history.push(Message::new(Role::Assistant, content)),
                _ => history.push(Message::new(Role::User, content)),
            }
        }
    }
    (system, history)
}

fn params_from(v: &Value) -> Parameters {
    let mut p = Parameters::default();
    if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) {
        p.temperature = t as f32;
    }
    if let Some(t) = v.get("top_p").and_then(|x| x.as_f64()) {
        p.top_p = t as f32;
    }
    if let Some(n) = v.get("max_tokens").and_then(|x| x.as_u64()) {
        p.max_tokens = n as u32;
    }
    p
}

/// A `Read` adapter that turns a generation's event channel into an SSE byte
/// stream, so tiny_http streams tokens to the client as they are produced.
struct SseReader {
    rx: Receiver<GenEvent>,
    model: String,
    buf: Vec<u8>,
    pos: usize,
    done: bool,
}

impl SseReader {
    fn new(rx: Receiver<GenEvent>, model: String) -> Self {
        Self {
            rx,
            model,
            buf: Vec::new(),
            pos: 0,
            done: false,
        }
    }

    fn chunk(&self, delta: Value) -> Vec<u8> {
        let payload = json!({
            "id": format!("chatcmpl-{}", now_secs()),
            "object": "chat.completion.chunk",
            "created": now_secs(),
            "model": self.model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": Value::Null }],
        });
        format!("data: {payload}\n\n").into_bytes()
    }
}

impl Read for SseReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        loop {
            if self.pos < self.buf.len() {
                let n = (self.buf.len() - self.pos).min(out.len());
                out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
                self.pos += n;
                return Ok(n);
            }
            if self.done {
                return Ok(0);
            }
            match self.rx.recv() {
                Ok(GenEvent::Token(t)) => {
                    self.buf = self.chunk(json!({ "content": t }));
                    self.pos = 0;
                }
                Ok(GenEvent::Done { .. }) => {
                    self.buf = b"data: [DONE]\n\n".to_vec();
                    self.pos = 0;
                    self.done = true;
                }
                Ok(GenEvent::Error(e)) => {
                    self.buf = format!("data: {}\n\n", err_json(&e)).into_bytes();
                    self.pos = 0;
                    self.done = true;
                }
                Ok(GenEvent::Thinking(t)) => {
                    self.buf = self.chunk(json!({ "reasoning_content": t }));
                    self.pos = 0;
                }
                Ok(_) => continue,
                Err(_) => {
                    self.done = true;
                    return Ok(0);
                }
            }
        }
    }
}
