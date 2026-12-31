//! Inference backends. The GUI only ever talks to the `Engine` trait and
//! drains a channel of `GenEvent`s, so swapping MockEngine for a real HTTP /
//! llama.cpp subprocess / mistral.rs backend changes nothing above.

pub mod anthropic_http;
pub mod llamacpp;
pub mod openai_http;

use crate::model::{LocalEngine, Message, Parameters};
use std::sync::mpsc::Receiver;

/// A single event in a streaming generation.
pub enum GenEvent {
    /// Transient status shown in the pending bubble before the first token
    /// (e.g. "loading model..."). Replaced once real tokens arrive.
    Status(String),
    /// A chunk of generated text to append to the assistant message.
    Token(String),
    /// A chunk of the model's reasoning ("thinking"), shown collapsed.
    Thinking(String),
    /// Prompt size the server reported (exact context used before the reply).
    Usage { prompt_tokens: u32 },
    /// Generation finished cleanly, with final counters.
    Done { tokens: u32, tok_per_sec: f32 },
    /// Generation failed; carries a human-readable message.
    Error(String),
}

/// A running generation: the UI drains `rx` each frame.
pub struct Generation {
    pub rx: Receiver<GenEvent>,
}

pub trait Engine: Send {
    fn name(&self) -> &str;

    /// Kick off a streaming generation. Returns immediately; work happens on a
    /// background thread that pushes `GenEvent`s into the returned channel.
    fn start(&self, system: &str, history: &[Message], params: &Parameters) -> Generation;
}

/// A stand-in engine so the whole app is usable before real inference lands.
/// Streams a canned reply word-by-word so the UI path is exercised for real.
pub struct MockEngine;

impl MockEngine {
    pub fn new() -> Self {
        Self
    }
}

impl Default for MockEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine for MockEngine {
    fn name(&self) -> &str {
        "mock"
    }

    fn start(&self, system: &str, history: &[Message], params: &Parameters) -> Generation {
        use crate::model::Role;
        let (tx, rx) = std::sync::mpsc::channel();
        let last_user = history
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map(|m| m.text.clone())
            .unwrap_or_default();
        let sys_chars = system.chars().count();
        let temp = params.temperature;
        std::thread::spawn(move || {
            let reply = format!(
                "(mock | temp {temp:.2} | system {sys_chars} chars) You said: \"{last_user}\". \
                 This is a streamed placeholder reply from luxon's mock engine, \
                 proving the streaming UI path works end to end."
            );
            let start = std::time::Instant::now();
            let mut n = 0u32;
            for word in reply.split_inclusive(' ') {
                if tx.send(GenEvent::Token(word.to_string())).is_err() {
                    return;
                }
                n += 1;
                std::thread::sleep(std::time::Duration::from_millis(18));
            }
            let secs = start.elapsed().as_secs_f32().max(0.001);
            let _ = tx.send(GenEvent::Done {
                tokens: n,
                tok_per_sec: n as f32 / secs,
            });
        });
        Generation { rx }
    }
}

/// A trivial engine that emits a single status/error and finishes. Used when a
/// requested backend is unavailable in this build, so the UI shows a clear
/// message instead of silently falling back.
pub struct NoticeEngine {
    msg: String,
    is_error: bool,
}

impl NoticeEngine {
    pub fn error(msg: impl Into<String>) -> Self {
        Self { msg: msg.into(), is_error: true }
    }
}

impl Engine for NoticeEngine {
    fn name(&self) -> &str {
        "notice"
    }
    fn start(&self, _system: &str, _history: &[Message], _params: &Parameters) -> Generation {
        let (tx, rx) = std::sync::mpsc::channel();
        let msg = self.msg.clone();
        let is_error = self.is_error;
        std::thread::spawn(move || {
            if is_error {
                let _ = tx.send(GenEvent::Error(msg));
            } else {
                let _ = tx.send(GenEvent::Token(msg));
                let _ = tx.send(GenEvent::Done { tokens: 0, tok_per_sec: 0.0 });
            }
        });
        Generation { rx }
    }
}

#[cfg(feature = "mistralrs")]
pub mod mistralrs_engine;

// ---------------------------------------------------------------------------
// EngineConfig: a cloneable snapshot of everything needed to build an Engine.
// Both the GUI (current_engine) and the local HTTP server construct engines
// from this, so they stay in perfect lockstep.
// ---------------------------------------------------------------------------

use crate::providers::Provider;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub struct EngineConfig {
    pub provider: String,
    pub model: String,
    pub llama_bin: PathBuf,
    pub gpu_layers: i32,
    pub ctx_size: u32,
    /// KV cache type for llama.cpp ("f16", "q8_0", "q4_0").
    pub kv_cache: String,
    pub threads: i32,
    pub log_dir: PathBuf,
    pub providers: Vec<Provider>,
    /// OpenAI-format tool definitions (empty = tool calling off).
    pub tools: Vec<serde_json::Value>,
    /// Executor that runs tool calls (MCP + RAG internal tools).
    pub tool_exec: Option<std::sync::Arc<dyn crate::mcp::ToolExec>>,
    /// Backend for local GGUF models (ignored for cloud providers).
    pub local_engine: LocalEngine,
}

impl EngineConfig {
    pub fn label(&self) -> String {
        if self.provider.is_empty() || self.model.is_empty() {
            return "mock".to_owned();
        }
        if self.provider == "local" {
            return format!("local:{}", local_label(&self.model));
        }
        format!("{}:{}", self.provider, self.model)
    }

    pub fn build(&self, llama: Arc<Mutex<llamacpp::LlamaManager>>) -> Box<dyn Engine> {
        if self.provider.is_empty() || self.model.is_empty() {
            return Box::new(MockEngine::new());
        }
        if self.provider == "local" {
            match self.local_engine {
                LocalEngine::LlamaCpp => {
                    let eng = llamacpp::LlamaEngine::new(
                        llama,
                        self.llama_bin.clone(),
                        self.model.clone(),
                        local_label(&self.model),
                        self.gpu_layers,
                        self.ctx_size,
                        self.threads,
                        self.log_dir.clone(),
                    )
                    .with_kv(self.kv_cache.clone());
                    return match (&self.tool_exec, self.tools.is_empty()) {
                        (Some(exec), false) => Box::new(eng.with_tools(self.tools.clone(), exec.clone())),
                        _ => Box::new(eng),
                    };
                }
                LocalEngine::MistralRs => {
                    #[cfg(feature = "mistralrs")]
                    {
                        return Box::new(mistralrs_engine::MistralRsEngine::new(
                            self.model.clone(),
                            local_label(&self.model),
                            self.ctx_size,
                        ));
                    }
                    #[cfg(not(feature = "mistralrs"))]
                    {
                        return Box::new(NoticeEngine::error(
                            "mistral.rs engine is not compiled into this build. \
                             Rebuild luxon with `--features mistralrs` to use it, \
                             or pick the llama.cpp engine for this model.",
                        ));
                    }
                }
            }
        }
        if let Some(p) = self.providers.iter().find(|p| p.id == self.provider) {
            if !p.active {
                return Box::new(NoticeEngine::error(format!(
                    "{} is turned off. Turn it on in Settings > Model Providers > {}.",
                    p.name, p.name
                )));
            }
            let keys = p.keys();
            if keys.is_empty() && !p.is_local() {
                return Box::new(NoticeEngine::error(format!(
                    "No API key for {}. Paste one in Settings > Model Providers > {}.",
                    p.name, p.name
                )));
            }
            let label = format!("{}:{}", p.id, self.model);
            if p.is_anthropic() {
                return Box::new(anthropic_http::AnthropicHttp::new(
                    p.base_url.clone(),
                    keys,
                    self.model.clone(),
                    label,
                ));
            }
            let eng = openai_http::OpenAiHttp::new(p.base_url.clone(), keys, self.model.clone(), label);
            let eng = match (&self.tool_exec, self.tools.is_empty()) {
                (Some(exec), false) => eng.with_tools(self.tools.clone(), exec.clone()),
                _ => eng,
            };
            return Box::new(eng);
        }
        Box::new(MockEngine::new())
    }
}

/// Short display label for a local model path (parent folder or file stem).
pub fn local_label(path: &str) -> String {
    let p = std::path::Path::new(path);
    p.parent()
        .and_then(|par| par.file_name())
        .and_then(|x| x.to_str())
        .filter(|s| *s != "models")
        .map(|s| s.to_string())
        .or_else(|| p.file_stem().and_then(|x| x.to_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| path.to_string())
}
