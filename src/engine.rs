//! Inference backends. The GUI only ever talks to the `Engine` trait, so
//! swapping MockEngine for a real mistral.rs backend (M2) changes nothing above.

use crate::model::{Message, Parameters, Role};

pub trait Engine {
    fn name(&self) -> &str;

    /// Generate a reply given the system prompt, prior messages, and sampling
    /// parameters. Synchronous for now; M2 switches to token streaming.
    fn generate(&mut self, system: &str, history: &[Message], params: &Parameters) -> String;
}

/// A stand-in engine so the whole app is usable before real inference lands.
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

    fn generate(&mut self, system: &str, history: &[Message], params: &Parameters) -> String {
        self.turns += 1;
        let last_user = history
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map(|m| m.text.as_str())
            .unwrap_or("");
        format!(
            "(mock #{} | temp {:.2}, top_p {:.2}, top_k {}) \
             system is {} chars. You said: \"{}\"",
            self.turns,
            params.temperature,
            params.top_p,
            params.top_k,
            system.chars().count(),
            last_user
        )
    }
}
