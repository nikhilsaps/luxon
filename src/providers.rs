//! Remote model providers, mirroring Jan's `predefinedProviders` catalog plus
//! user-added custom providers. Most endpoints are OpenAI-compatible (base_url
//! already carries the `/v1` suffix); `api_type == "anthropic"` uses the native
//! Anthropic Messages API. Persisted to data/providers.json so user edits (api
//! keys, extra models, toggles, custom providers) survive restarts.

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct Provider {
    /// Stable id, e.g. "openai", "openrouter", "my-llm-server".
    pub id: String,
    /// Human label shown in the UI.
    pub name: String,
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    /// Fallback keys, tried in order when the primary key is rejected
    /// (HTTP 401/403/429). Mirrors Jan's "Advanced" extra keys.
    #[serde(default)]
    pub extra_keys: Vec<String>,
    /// Whether this provider is enabled (its models show in the picker).
    #[serde(default)]
    pub active: bool,
    /// Where the user gets an API key / browses models.
    #[serde(default)]
    pub explore_url: String,
    /// Model ids offered by this provider.
    #[serde(default)]
    pub models: Vec<String>,
    /// Wire format: "openai" (default, also when empty) or "anthropic".
    #[serde(default)]
    pub api_type: String,
    /// True for providers the user added (can be deleted).
    #[serde(default)]
    pub custom: bool,
}

impl Provider {
    fn new(id: &str, name: &str, base_url: &str, explore_url: &str, models: &[&str]) -> Self {
        Self {
            id: id.to_owned(),
            name: name.to_owned(),
            base_url: base_url.to_owned(),
            api_key: String::new(),
            extra_keys: Vec::new(),
            active: false,
            explore_url: explore_url.to_owned(),
            models: models.iter().map(|s| s.to_string()).collect(),
            api_type: "openai".to_owned(),
            custom: false,
        }
    }

    /// A user-added provider.
    pub fn custom(id: &str, name: &str, base_url: &str, api_type: &str, api_key: &str) -> Self {
        let mut p = Self::new(id, name, base_url, "", &[]);
        p.api_type = api_type.to_owned();
        p.api_key = api_key.trim().to_owned();
        p.custom = true;
        p.active = true;
        p
    }

    pub fn is_anthropic(&self) -> bool {
        self.api_type == "anthropic"
    }

    /// Primary key first, then non-empty fallback keys. May be empty (local
    /// servers like Ollama / LM Studio need no key).
    pub fn keys(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        for k in std::iter::once(&self.api_key).chain(self.extra_keys.iter()) {
            let k = k.trim();
            if !k.is_empty() && !v.iter().any(|x| x == k) {
                v.push(k.to_owned());
            }
        }
        v
    }

    /// True when the base URL points at this machine (no key needed).
    pub fn is_local(&self) -> bool {
        is_local_url(&self.base_url)
    }

    /// Ready to chat: enabled, and has a key unless it is a local server.
    pub fn is_ready(&self) -> bool {
        self.active && (!self.keys().is_empty() || self.is_local())
    }

    pub fn format_label(&self) -> &'static str {
        if self.is_anthropic() {
            "Anthropic-compatible"
        } else {
            "OpenAI-compatible"
        }
    }
}

pub fn is_local_url(url: &str) -> bool {
    let u = url.trim().to_lowercase();
    let rest = u
        .strip_prefix("http://")
        .or_else(|| u.strip_prefix("https://"))
        .unwrap_or(&u);
    rest.starts_with("localhost")
        || rest.starts_with("127.")
        || rest.starts_with("0.0.0.0")
        || rest.starts_with("[::1]")
        || rest.starts_with("192.168.")
        || rest.starts_with("10.")
}

/// Normalize a user-entered base URL: trim, strip trailing slashes.
pub fn normalize_url(url: &str) -> String {
    url.trim().trim_end_matches('/').to_owned()
}

/// Jan's rule: base URL must start with http:// or https:// and have a host.
pub fn valid_url(url: &str) -> bool {
    let u = normalize_url(url);
    let rest = u
        .strip_prefix("http://")
        .or_else(|| u.strip_prefix("https://"));
    matches!(rest, Some(r) if !r.is_empty() && !r.starts_with('/') && !r.contains(' '))
}

/// Turn a display name into a stable, unique id ("My LLM" -> "my-llm").
pub fn slug(name: &str, existing: &[Provider]) -> String {
    let mut s: String = name
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    let s = s.trim_matches('-').to_owned();
    let base = if s.is_empty() { "provider".to_owned() } else { s };
    let mut id = base.clone();
    let mut n = 2;
    while existing.iter().any(|p| p.id == id) || id == "local" {
        id = format!("{base}-{n}");
        n += 1;
    }
    id
}

/// Quick-fill presets for the "Add provider" dialog: (name, base_url,
/// api_type, needs_key, key_url).
pub struct Preset {
    pub name: &'static str,
    pub base_url: &'static str,
    pub api_type: &'static str,
    pub needs_key: bool,
    pub key_url: &'static str,
}

pub fn presets() -> Vec<Preset> {
    vec![
        Preset { name: "Fermion", base_url: "http://127.0.0.1:8000/v1", api_type: "openai", needs_key: false, key_url: "https://pypi.org/project/fermion-research/" },
        Preset { name: "Ollama", base_url: "http://localhost:11434/v1", api_type: "openai", needs_key: false, key_url: "https://ollama.com/download" },
        Preset { name: "LM Studio", base_url: "http://localhost:1234/v1", api_type: "openai", needs_key: false, key_url: "https://lmstudio.ai" },
        Preset { name: "vLLM", base_url: "http://localhost:8000/v1", api_type: "openai", needs_key: false, key_url: "https://docs.vllm.ai" },
        Preset { name: "DeepSeek", base_url: "https://api.deepseek.com/v1", api_type: "openai", needs_key: true, key_url: "https://platform.deepseek.com/api_keys" },
        Preset { name: "Together", base_url: "https://api.together.xyz/v1", api_type: "openai", needs_key: true, key_url: "https://api.together.ai/settings/api-keys" },
        Preset { name: "Fireworks", base_url: "https://api.fireworks.ai/inference/v1", api_type: "openai", needs_key: true, key_url: "https://fireworks.ai/account/api-keys" },
        Preset { name: "Cerebras", base_url: "https://api.cerebras.ai/v1", api_type: "openai", needs_key: true, key_url: "https://cloud.cerebras.ai" },
        Preset { name: "Moonshot", base_url: "https://api.moonshot.ai/v1", api_type: "openai", needs_key: true, key_url: "https://platform.moonshot.ai/console/api-keys" },
    ]
}

/// Jan's predefined provider catalog (base URLs verified against Jan source).
pub fn predefined() -> Vec<Provider> {
    let mut anthropic = Provider::new(
        "anthropic",
        "Anthropic",
        "https://api.anthropic.com/v1",
        "https://console.anthropic.com/settings/keys",
        &["claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-1"],
    );
    anthropic.api_type = "anthropic".to_owned();
    vec![
        Provider::new(
            "openai",
            "OpenAI",
            "https://api.openai.com/v1",
            "https://platform.openai.com/api-keys",
            &["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "o3-mini"],
        ),
        anthropic,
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
            &["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        ),
        Provider::new(
            "gemini",
            "Gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://aistudio.google.com/app/apikey",
            &["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        ),
        Provider::new(
            "xai",
            "xAI",
            "https://api.x.ai/v1",
            "https://console.x.ai",
            &["grok-3", "grok-3-mini"],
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
/// any new predefined providers, but preserve the user's keys/active/models.
/// Custom providers are appended in their saved order.
pub fn merge(saved: Vec<Provider>) -> Vec<Provider> {
    let mut base = predefined();
    for s in saved {
        if let Some(p) = base.iter_mut().find(|p| p.id == s.id) {
            p.api_key = s.api_key;
            p.extra_keys = s.extra_keys;
            p.active = s.active;
            if !s.models.is_empty() {
                p.models = s.models;
            }
            if !s.base_url.is_empty() {
                p.base_url = s.base_url;
            }
            if !s.api_type.is_empty() {
                p.api_type = s.api_type;
            }
        } else {
            let mut s = s;
            s.custom = true;
            if s.api_type.is_empty() {
                s.api_type = "openai".to_owned();
            }
            base.push(s);
        }
    }
    base
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_rules() {
        assert!(valid_url("https://api.example.com/v1/"));
        assert!(valid_url("http://localhost:11434/v1"));
        assert!(!valid_url("api.example.com"));
        assert!(!valid_url("https://"));
        assert_eq!(normalize_url(" https://x.io/v1// "), "https://x.io/v1");
        assert!(is_local_url("http://localhost:1234/v1"));
        assert!(!is_local_url("https://api.openai.com/v1"));
    }

    #[test]
    fn slug_is_unique() {
        let list = predefined();
        assert_eq!(slug("My LLM  Server!", &list), "my-llm-server");
        assert_eq!(slug("OpenAI", &list), "openai-2");
        assert_eq!(slug("   ", &list), "provider");
    }

    #[test]
    fn keys_dedupe_and_order() {
        let mut p = Provider::custom("x", "X", "https://x.io/v1", "openai", " k1 ");
        p.extra_keys = vec!["k2".into(), "".into(), "k1".into()];
        assert_eq!(p.keys(), vec!["k1".to_string(), "k2".to_string()]);
        assert!(p.is_ready());
    }

    #[test]
    fn merge_keeps_custom_and_old_json() {
        // Old providers.json entries have no api_type/custom/extra_keys.
        let old = r#"[{"id":"openai","name":"OpenAI","base_url":"https://api.openai.com/v1","api_key":"sk-1","active":true},
                      {"id":"mine","name":"Mine","base_url":"http://localhost:8080/v1"}]"#;
        let saved: Vec<Provider> = serde_json::from_str(old).unwrap();
        let m = merge(saved);
        let o = m.iter().find(|p| p.id == "openai").unwrap();
        assert_eq!(o.api_key, "sk-1");
        assert_eq!(o.api_type, "openai");
        let a = m.iter().find(|p| p.id == "anthropic").unwrap();
        assert!(a.is_anthropic());
        let c = m.iter().find(|p| p.id == "mine").unwrap();
        assert!(c.custom && c.api_type == "openai" && c.is_local());
    }
}
