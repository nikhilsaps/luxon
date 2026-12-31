//! Native Anthropic Messages API client (`POST {base}/messages`, SSE). Used for
//! the Anthropic provider and any custom provider marked "Anthropic-compatible"
//! (base_url carries the `/v1` suffix, like Jan). Streams `text_delta`s.

use super::{Engine, GenEvent, Generation};
use crate::model::{Message, Parameters, Role};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::sync::mpsc::Sender;

pub struct AnthropicHttp {
    base_url: String,
    keys: Vec<String>,
    model: String,
    label: String,
}

impl AnthropicHttp {
    pub fn new(base_url: String, keys: Vec<String>, model: String, label: String) -> Self {
        Self { base_url, keys, model, label }
    }
}

/// Build the Messages body. System-role history entries fold into `system`;
/// consecutive same-role turns merge (the API wants strict alternation).
pub fn build_body(model: &str, system: &str, history: &[Message], params: &Parameters) -> Value {
    let mut sys = system.trim().to_owned();
    // (role, text, image blocks); consecutive same-role turns are merged.
    let mut msgs: Vec<(String, String, Vec<Value>)> = Vec::new();
    for m in history {
        let content = m.content_text();
        let text = content.trim();
        let images: Vec<Value> = if m.role == Role::User {
            m.images()
                .into_iter()
                .filter_map(|a| {
                    let data = crate::attach::image_b64(a)?;
                    let mt = if a.mime.is_empty() { "image/jpeg" } else { a.mime.as_str() };
                    Some(json!({
                        "type": "image",
                        "source": { "type": "base64", "media_type": mt, "data": data }
                    }))
                })
                .collect()
        } else {
            Vec::new()
        };
        if text.is_empty() && images.is_empty() {
            continue;
        }
        let role = match m.role {
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::System => {
                if !sys.is_empty() {
                    sys.push_str("\n\n");
                }
                sys.push_str(text);
                continue;
            }
        };
        match msgs.last_mut() {
            Some((r, t, imgs)) if r == role => {
                if !text.is_empty() {
                    if !t.is_empty() {
                        t.push_str("\n\n");
                    }
                    t.push_str(text);
                }
                imgs.extend(images);
            }
            _ => msgs.push((role.to_owned(), text.to_owned(), images)),
        }
    }
    // The first turn must be from the user.
    while msgs.first().map(|(r, _, _)| r == "assistant").unwrap_or(false) {
        msgs.remove(0);
    }
    let messages: Vec<Value> = msgs
        .into_iter()
        .map(|(r, t, imgs)| {
            if imgs.is_empty() {
                json!({ "role": r, "content": t })
            } else {
                let mut blocks = imgs;
                if !t.is_empty() {
                    blocks.push(json!({ "type": "text", "text": t }));
                }
                json!({ "role": r, "content": blocks })
            }
        })
        .collect();
    let mut body = json!({
        "model": model,
        "max_tokens": params.max_tokens.max(1),
        "messages": messages,
        "stream": true,
        // Newer Claude models reject temperature + top_p together; send one.
        "temperature": params.temperature.clamp(0.0, 1.0),
    });
    if !sys.is_empty() {
        body["system"] = json!(sys);
    }
    body
}

/// Stream one Messages call into GenEvents.
pub fn stream_messages(url: &str, keys: &[String], body: &Value, tx: &Sender<GenEvent>) {
    let resp = match crate::provider_api::post_json(url, keys, true, body) {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(GenEvent::Error(e));
            return;
        }
    };
    let reader = BufReader::new(resp.into_body().into_reader());
    let start = std::time::Instant::now();
    let mut count: u32 = 0;
    let mut usage: Option<u32> = None;
    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                let _ = tx.send(GenEvent::Error(format!("stream read error: {e}")));
                return;
            }
        };
        let data = match line.trim().strip_prefix("data:") {
            Some(d) => d.trim().to_owned(),
            None => continue,
        };
        let v: Value = match serde_json::from_str(&data) {
            Ok(v) => v,
            Err(_) => continue,
        };
        match v["type"].as_str().unwrap_or("") {
            "content_block_delta" => {
                if let Some(t) = v["delta"]["thinking"].as_str() {
                    if !t.is_empty() && tx.send(GenEvent::Thinking(t.to_owned())).is_err() {
                        return;
                    }
                }
                if let Some(t) = v["delta"]["text"].as_str() {
                    if !t.is_empty() {
                        count += 1;
                        if tx.send(GenEvent::Token(t.to_owned())).is_err() {
                            return;
                        }
                    }
                }
            }
            "message_delta" => {
                if let Some(n) = v["usage"]["output_tokens"].as_u64() {
                    usage = Some(n as u32);
                }
            }
            "error" => {
                let msg = v["error"]["message"].as_str().unwrap_or("stream error");
                let _ = tx.send(GenEvent::Error(format!("Anthropic: {msg}")));
                return;
            }
            "message_stop" => break,
            _ => {}
        }
    }
    let secs = start.elapsed().as_secs_f32().max(0.001);
    let tokens = usage.unwrap_or(count);
    let _ = tx.send(GenEvent::Done { tokens, tok_per_sec: tokens as f32 / secs });
}

impl Engine for AnthropicHttp {
    fn name(&self) -> &str {
        &self.label
    }

    fn start(&self, system: &str, history: &[Message], params: &Parameters) -> Generation {
        let (tx, rx) = std::sync::mpsc::channel();
        let url = format!("{}/messages", self.base_url.trim_end_matches('/'));
        let keys = self.keys.clone();
        let body = build_body(&self.model, system, history, params);
        std::thread::spawn(move || stream_messages(&url, &keys, &body, &tx));
        Generation { rx }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_folds_system_and_merges_turns() {
        let h = vec![
            Message::new(Role::Assistant, "hello, I am first"),
            Message::new(Role::User, "a"),
            Message::new(Role::User, "b"),
            Message::new(Role::System, "extra rule"),
            Message::new(Role::Assistant, "ok"),
        ];
        let b = build_body("claude-x", "be brief", &h, &Parameters::default());
        assert_eq!(b["system"], "be brief\n\nextra rule");
        let m = b["messages"].as_array().unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0]["role"], "user");
        assert_eq!(m[0]["content"], "a\n\nb");
        assert_eq!(m[1]["role"], "assistant");
        assert!(b.get("top_p").is_none());
    }

    /// Fake Anthropic server streams real-shaped SSE; tokens + usage arrive.
    #[test]
    fn streams_text_deltas() {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let addr = server.server_addr().to_ip().unwrap();
        let url = format!("http://{}:{}/v1/messages", addr.ip(), addr.port());
        let h = std::thread::spawn(move || {
            let req = server.recv().unwrap();
            let ok = req.headers().iter().any(|h| {
                h.field.as_str().as_str().eq_ignore_ascii_case("x-api-key") && h.value.as_str() == "sk-ant"
            });
            let sse = concat!(
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n",
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n",
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
            );
            let _ = req.respond(tiny_http::Response::from_string(sse));
            ok
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let body = build_body("claude-x", "", &[Message::new(Role::User, "hi")], &Parameters::default());
        stream_messages(&url, &["sk-ant".to_string()], &body, &tx);
        drop(tx);
        let mut text = String::new();
        let mut tokens = 0;
        while let Ok(ev) = rx.recv() {
            match ev {
                GenEvent::Token(t) => text.push_str(&t),
                GenEvent::Done { tokens: n, .. } => tokens = n,
                GenEvent::Error(e) => panic!("{e}"),
                _ => {}
            }
        }
        assert!(h.join().unwrap(), "x-api-key header sent");
        assert_eq!(text, "Hello");
        assert_eq!(tokens, 2);
    }
}
