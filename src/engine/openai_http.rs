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
    api_key: String,
    model: String,
    label: String,
}

impl OpenAiHttp {
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
        label: impl Into<String>,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: api_key.into(),
            model: model.into(),
            label: label.into(),
        }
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
        msgs.push(json!({ "role": role, "content": m.text }));
    }
    msgs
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
    let mut req = ureq::post(url).header("Content-Type", "application/json");
    if !api_key.is_empty() {
        req = req.header("Authorization", &format!("Bearer {api_key}"));
    }
    let resp = match req.send_json(body) {
        Ok(r) => r,
        Err(ureq::Error::StatusCode(code)) => {
            let _ = tx.send(GenEvent::Error(format!("HTTP {code} from server")));
            return;
        }
        Err(e) => {
            let _ = tx.send(GenEvent::Error(format!("request failed: {e}")));
            return;
        }
    };

    let reader = BufReader::new(resp.into_body().into_reader());
    let start = std::time::Instant::now();
    let mut count: u32 = 0;
    let mut usage_tokens: Option<u32> = None;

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
        if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
            if !c.is_empty() {
                count += 1;
                if tx.send(GenEvent::Token(c.to_string())).is_err() {
                    return;
                }
            }
        }
        if let Some(ct) = v["usage"]["completion_tokens"].as_u64() {
            usage_tokens = Some(ct as u32);
        }
    }

    let secs = start.elapsed().as_secs_f32().max(0.001);
    let tokens = usage_tokens.unwrap_or(count);
    let _ = tx.send(GenEvent::Done {
        tokens,
        tok_per_sec: tokens as f32 / secs,
    });
}

impl Engine for OpenAiHttp {
    fn name(&self) -> &str {
        &self.label
    }

    fn start(&self, system: &str, history: &[Message], params: &Parameters) -> Generation {
        let (tx, rx) = std::sync::mpsc::channel();
        let url = join_url(&self.base_url, "chat/completions");
        let api_key = self.api_key.clone();
        let body = build_body(&self.model, build_messages(system, history), params);
        std::thread::spawn(move || {
            stream_chat(&url, &api_key, &body, &tx);
        });
        Generation { rx }
    }
}
