//! Remote model providers, mirroring Jan's `predefinedProviders` catalog.
//! Each provider is an OpenAI-compatible endpoint (base_url already carries the
//! `/v1` suffix the provider expects). Persisted to data/providers.json so user
//! edits (api keys, extra models, toggles) survive restarts.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct Provider {
    /// Stable id, e.g. "openai", "openrouter".
    pub id: String,
    /// Human label shown in the UI.
    pub name: String,
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    /// Whether this provider is enabled (its models show in the picker).
    #[serde(default)]
    pub active: bool,
    /// Where the user gets an API key / browses models.
    #[serde(default)]
    pub explore_url: String,
    /// Model ids offered by this provider.
    #[serde(default)]
    pub models: Vec<String>,
}

impl Provider {
    fn new(
        id: &str,
        name: &str,
        base_url: &str,
        explore_url: &str,
        models: &[&str],
    ) -> Self {
        Self {
            id: id.to_owned(),
            name: name.to_owned(),
            base_url: base_url.to_owned(),
            api_key: String::new(),
            active: false,
            explore_url: explore_url.to_owned(),
            models: models.iter().map(|s| s.to_string()).collect(),
        }
    }
}

/// Jan's predefined provider catalog (base URLs verified against Jan source).
pub fn predefined() -> Vec<Provider> {
    vec![
        Provider::new(
            "openai",
            "OpenAI",
            "https://api.openai.com/v1",
            "https://platform.openai.com/api-keys",
            &["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "o3-mini"],
        ),
        Provider::new(
            "anthropic",
            "Anthropic",
            "https://api.anthropic.com/v1",
            "https://console.anthropic.com/settings/keys",
            &[
                "claude-3-5-sonnet-latest",
                "claude-3-5-haiku-latest",
                "claude-3-opus-latest",
            ],
        ),
        Provider::new(
            "openrouter",
            "OpenRouter",
            "https://openrouter.ai/api/v1",
            "https://openrouter.ai/keys",
            &[
                "openai/gpt-4o",
                "anthropic/claude-3.5-sonnet",
                "meta-llama/llama-3.3-70b-instruct",
                "google/gemini-2.0-flash-001",
            ],
        ),
        Provider::new(
            "mistral",
            "Mistral",
            "https://api.mistral.ai/v1",
            "https://console.mistral.ai/api-keys",
            &["mistral-large-latest", "mistral-small-latest", "codestral-latest"],
        ),
        Provider::new(
            "groq",
            "Groq",
            "https://api.groq.com/openai/v1",
            "https://console.groq.com/keys",
            &[
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
                "mixtral-8x7b-32768",
            ],
        ),
        Provider::new(
            "gemini",
            "Google Gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://aistudio.google.com/app/apikey",
            &["gemini-2.0-flash", "gemini-1.5-pro", "gemini-1.5-flash"],
        ),
        Provider::new(
            "xai",
            "xAI",
            "https://api.x.ai/v1",
            "https://console.x.ai",
            &["grok-2-latest", "grok-2-vision-latest"],
        ),
        Provider::new(
            "nvidia",
            "NVIDIA NIM",
            "https://integrate.api.nvidia.com/v1",
            "https://build.nvidia.com",
            &["meta/llama-3.3-70b-instruct", "deepseek-ai/deepseek-r1"],
        ),
        Provider::new(
            "huggingface",
            "Hugging Face",
            "https://router.huggingface.co/v1",
            "https://huggingface.co/settings/tokens",
            &["meta-llama/Llama-3.3-70B-Instruct"],
        ),
        Provider::new(
            "minimax",
            "MiniMax",
            "https://api.minimax.io/v1",
            "https://www.minimax.io/platform",
            &["MiniMax-Text-01"],
        ),
    ]
}

/// Merge saved providers over the predefined catalog: keep predefined order and
/// any new predefined providers, but preserve the user's api_key/active/models.
pub fn merge(saved: Vec<Provider>) -> Vec<Provider> {
    let mut base = predefined();
    for s in saved {
        if let Some(p) = base.iter_mut().find(|p| p.id == s.id) {
            p.api_key = s.api_key;
            p.active = s.active;
            if !s.models.is_empty() {
                p.models = s.models;
            }
            if !s.base_url.is_empty() {
                p.base_url = s.base_url;
            }
        } else {
            base.push(s);
        }
    }
    base
}
