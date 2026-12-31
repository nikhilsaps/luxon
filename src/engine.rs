//! Inference backends for luxon.
//!
//! M0 ships a mock responder. M1 adds a mistral.rs-backed engine behind a
//! feature flag, sharing this same trait so the GUI never has to change.

pub trait Engine {
    /// Human-readable backend name, shown in the UI.
    fn name(&self) -> &str;

    /// Send a prompt, get a reply. Synchronous for M0; M1 moves to streaming.
    fn send(&mut self, prompt: &str) -> String;
}

/// A stand-in engine that echoes, so the app is usable before real inference.
pub struct MockEngine {
    turns: usize,
}

impl MockEngine {
    pub fn new() -> Self {
        Self { turns: 0 }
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

    fn send(&mut self, prompt: &str) -> String {
        self.turns += 1;
        format!(
            "(mock #{}) you said {} chars: \"{}\"",
            self.turns,
            prompt.chars().count(),
            prompt
        )
    }
}
