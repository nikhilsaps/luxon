//! Inference backends. The GUI only ever talks to the `Engine` trait and
//! drains a channel of `GenEvent`s, so swapping MockEngine for a real HTTP /
//! llama.cpp subprocess / mistral.rs backend changes nothing above.

pub mod llamacpp;
pub mod openai_http;

use crate::model::{Message, Parameters};
use std::sync::mpsc::Receiver;

/// A single event in a streaming generation.
pub enum GenEvent {
    /// Transient status shown in the pending bubble before the first token
    /// (e.g. "loading model..."). Replaced once real tokens arrive.
    Status(String),
    /// A chunk of generated text to append to the assistant message.
    Token(String),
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
