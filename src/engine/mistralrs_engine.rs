//! In-process mistral.rs backend. Compiled only with `--features mistralrs`
//! (it pulls ~650 crates incl. candle). Loads a local GGUF through
//! `GgufModelBuilder`, streams tokens via `Model::stream_chat_request`, and
//! maps them onto luxon's `GenEvent` channel exactly like the other engines.
//!
//! A module-level cache keeps the loaded `Model` resident across generations
//! so we do not re-read multi-GB weights on every message.

use crate::engine::{Engine, GenEvent, Generation};
use crate::model::{Message, Parameters, Role};
use std::sync::{Mutex, OnceLock};

use mistralrs::{
    ChatCompletionChunkResponse, ChunkChoice, Delta, GgufModelBuilder, Model, RequestBuilder,
    Response, TextMessageRole,
};

static MODEL_CACHE: OnceLock<Mutex<Option<(String, std::sync::Arc<Model>)>>> = OnceLock::new();

fn cache() -> &'static Mutex<Option<(String, std::sync::Arc<Model>)>> {
    MODEL_CACHE.get_or_init(|| Mutex::new(None))
}

pub struct MistralRsEngine {
    model_path: String,
    label: String,
    _ctx_size: u32,
}

impl MistralRsEngine {
    pub fn new(model_path: String, label: String, ctx_size: u32) -> Self {
        Self { model_path, label, _ctx_size: ctx_size }
    }
}

/// Load (or reuse a cached) Model for `path`.
fn load_model(
    rt: &tokio::runtime::Runtime,
    path: &str,
) -> Result<std::sync::Arc<Model>, String> {
    if let Some((p, m)) = cache().lock().unwrap().as_ref() {
        if p == path {
            return Ok(m.clone());
        }
    }
    let p = std::path::Path::new(path);
    let dir = p
        .parent()
        .ok_or("model path has no parent directory")?
        .to_string_lossy()
        .to_string();
    let file = p
        .file_name()
        .ok_or("model path has no file name")?
        .to_string_lossy()
        .to_string();
    let model = rt
        .block_on(async { GgufModelBuilder::new(dir, vec![file]).build().await })
        .map_err(|e| format!("mistral.rs failed to load GGUF: {e}"))?;
    let arc = std::sync::Arc::new(model);
    *cache().lock().unwrap() = Some((path.to_string(), arc.clone()));
    Ok(arc)
}

impl Engine for MistralRsEngine {
    fn name(&self) -> &str {
        &self.label
    }

    fn start(&self, system: &str, history: &[Message], params: &Parameters) -> Generation {
        let (tx, rx) = std::sync::mpsc::channel();
        let path = self.model_path.clone();
        let system = system.to_string();
        let msgs: Vec<(Role, String)> =
            history.iter().map(|m| (m.role, m.content_text())).collect();
        let params = params.clone();

        std::thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(GenEvent::Error(format!("tokio runtime: {e}")));
                    return;
                }
            };

            let _ = tx.send(GenEvent::Status("loading model (mistral.rs)...".into()));
            let model = match load_model(&rt, &path) {
                Ok(m) => m,
                Err(e) => {
                    let _ = tx.send(GenEvent::Error(e));
                    return;
                }
            };
            let _ = tx.send(GenEvent::Status("generating...".into()));

            let mut req = RequestBuilder::new()
                .set_sampler_temperature(params.temperature as f64)
                .set_sampler_topp(params.top_p as f64)
                .set_sampler_topk(params.top_k as usize)
                .set_sampler_max_len(params.max_tokens as usize);
            if !system.trim().is_empty() {
                req = req.add_message(TextMessageRole::System, system);
            }
            for (role, text) in msgs {
                let r = match role {
                    Role::User => TextMessageRole::User,
                    Role::Assistant => TextMessageRole::Assistant,
                    Role::System => TextMessageRole::System,
                };
                req = req.add_message(r, text);
            }

            let start = std::time::Instant::now();
            let mut n = 0u32;
            let res = rt.block_on(async {
                let mut stream = model
                    .stream_chat_request(req)
                    .await
                    .map_err(|e| format!("mistral.rs request failed: {e}"))?;
                while let Some(chunk) = stream.next().await {
                    match chunk {
                        Response::Chunk(ChatCompletionChunkResponse { choices, .. }) => {
                            if let Some(ChunkChoice {
                                delta: Delta { content: Some(c), .. },
                                ..
                            }) = choices.first()
                            {
                                n += 1;
                                if tx.send(GenEvent::Token(c.clone())).is_err() {
                                    return Ok(());
                                }
                            }
                        }
                        Response::InternalError(e) | Response::ValidationError(e) => {
                            return Err(format!("{e}"));
                        }
                        Response::ModelError(e, _) => return Err(e),
                        _ => {}
                    }
                }
                Ok::<(), String>(())
            });
            if let Err(e) = res {
                let _ = tx.send(GenEvent::Error(e));
                return;
            }
            let secs = start.elapsed().as_secs_f32().max(0.001);
            let _ = tx.send(GenEvent::Done { tokens: n, tok_per_sec: n as f32 / secs });
        });

        Generation { rx }
    }
}

#[cfg(test)]
mod smoke {
    use super::*;
    use crate::engine::{Engine, GenEvent};
    use crate::model::{Message, Parameters, Role};

    /// Runtime smoke test for the in-process mistral.rs engine. Ignored by
    /// default (needs a real GGUF). Run on the box with:
    ///   set LUXON_GGUF=<path> & cargo test --features mistralrs smoke -- --ignored --nocapture
    #[test]
    #[ignore]
    fn mistralrs_generates() {
        let path = std::env::var("LUXON_GGUF").expect("set LUXON_GGUF to a .gguf path");
        let eng = MistralRsEngine::new(path, "smoke".to_owned(), 2048);
        let params = Parameters {
            max_tokens: 24,
            ..Default::default()
        };
        let history = [Message::new(Role::User, "Say hello in exactly one word.")];
        let gen = eng.start("You are terse.", &history, &params);
        let mut out = String::new();
        let mut done = false;
        loop {
            match gen.rx.recv() {
                Ok(GenEvent::Status(s)) => eprintln!("[status] {s}"),
                Ok(GenEvent::Token(t)) => {
                    eprint!("{t}");
                    out.push_str(&t);
                }
                Ok(GenEvent::Done { tokens, tok_per_sec }) => {
                    eprintln!("\n[done] {tokens} tok, {tok_per_sec:.2} tok/s");
                    done = true;
                    break;
                }
                Ok(GenEvent::Error(e)) => panic!("engine error: {e}"),
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert!(done, "no Done event received");
        assert!(!out.trim().is_empty(), "engine produced no tokens");
    }
}
