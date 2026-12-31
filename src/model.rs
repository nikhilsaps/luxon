//! Core data types for luxon, shaped to mirror Jan's on-disk model so the two
//! are conceptually interchangeable (threads, assistants, parameters).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Which in-process/subprocess backend runs a *local* GGUF model. Cloud
/// providers always use the HTTP engine; this only applies to provider="local".
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
#[serde(rename_all = "lowercase")]
pub enum LocalEngine {
    /// Managed llama-server.exe subprocess (prebuilt CUDA binary). Default.
    #[default]
    LlamaCpp,
    /// mistral.rs, compiled in-process (needs the `mistralrs` build feature).
    MistralRs,
}

impl LocalEngine {
    pub fn label(&self) -> &'static str {
        match self {
            LocalEngine::LlamaCpp => "llama.cpp",
            LocalEngine::MistralRs => "mistral.rs",
        }
    }
    pub const ALL: [LocalEngine; 2] = [LocalEngine::LlamaCpp, LocalEngine::MistralRs];
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Message {
    pub id: String,
    pub role: Role,
    pub text: String,
    pub created_at: i64,
    #[serde(default)]
    pub tokens: Option<u32>,
    #[serde(default)]
    pub tokens_per_sec: Option<f32>,
    /// Images / files attached to this (user) message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
    /// The model's reasoning for this reply (never sent back to the model).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub thinking: String,
    /// How long the model thought, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think_secs: Option<f32>,
    /// Prompt tokens the server counted for this reply (context used).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u32>,
    /// Folded into a summary: kept on disk and shown dimmed, not sent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub compacted: bool,
    /// This (system) message is a summary of compacted messages.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub summary: bool,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum AttachKind {
    /// Sent to vision models as an image part.
    Image,
    /// Text pulled out of the file, inlined into the prompt.
    File,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Attachment {
    pub kind: AttachKind,
    /// File name shown on the chip.
    pub name: String,
    /// Images: luxon's downscaled JPEG copy. Files: the original path.
    pub path: String,
    #[serde(default)]
    pub mime: String,
    /// Files only: extracted text (capped).
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub bytes: u64,
}

impl Message {
    /// What the model reads: typed text plus attached files inlined.
    pub fn content_text(&self) -> String {
        let mut s = self.text.clone();
        for a in &self.attachments {
            if a.kind == AttachKind::File && !a.text.is_empty() {
                if !s.is_empty() {
                    s.push_str("\n\n");
                }
                s.push_str(&format!("[Attached file: {}]\n```\n{}\n```", a.name, a.text));
            }
        }
        s
    }

    /// Image attachments, in order.
    pub fn images(&self) -> Vec<&Attachment> {
        self.attachments.iter().filter(|a| a.kind == AttachKind::Image).collect()
    }

    pub fn new(role: Role, text: impl Into<String>) -> Self {
        Self {
            id: uuid::Uuid::new_v4().simple().to_string(),
            role,
            text: text.into(),
            created_at: now_ms(),
            tokens: None,
            tokens_per_sec: None,
            attachments: Vec::new(),
            thinking: String::new(),
            think_secs: None,
            prompt_tokens: None,
            compacted: false,
            summary: false,
        }
    }
}

/// Sampling parameters, same knobs Jan exposes per assistant.
#[derive(Serialize, Deserialize, Clone)]
pub struct Parameters {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub repeat_penalty: f32,
    pub max_tokens: u32,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            repeat_penalty: 1.12,
            // Reasoning models spend tokens thinking before they answer.
            max_tokens: 4096,
        }
    }
}

/// A named persona with a system prompt + default sampling parameters.
#[derive(Serialize, Deserialize, Clone)]
pub struct Assistant {
    pub id: String,
    pub name: String,
    pub description: String,
    pub instructions: String,
    pub parameters: Parameters,
}

impl Default for Assistant {
    fn default() -> Self {
        Self {
            id: "luxon".to_owned(),
            name: "luxon".to_owned(),
            description: "A helpful local assistant.".to_owned(),
            instructions:
                "You are luxon, a concise, helpful local assistant. Answer directly.\nCurrent date: {{current_date}}"
                    .to_owned(),
            parameters: Parameters::default(),
        }
    }
}

/// A conversation. Messages live beside it in messages.jsonl.
#[derive(Serialize, Deserialize, Clone)]
pub struct Thread {
    pub id: String,
    pub title: String,
    pub model_id: String,
    /// Id of the assistant (persona) bound to this conversation.
    #[serde(default = "default_assistant_id")]
    pub assistant_id: String,
    pub created: i64,
    pub updated: i64,
}

pub fn default_assistant_id() -> String {
    "luxon".to_owned()
}

impl Thread {
    pub fn new(title: impl Into<String>, model_id: impl Into<String>) -> Self {
        let now = now_ms();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            title: title.into(),
            model_id: model_id.into(),
            assistant_id: default_assistant_id(),
            created: now,
            updated: now,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    System,
    Dark,
    Light,
}

/// App-wide settings (mirrors Jan's settings.json + engine knobs).
#[derive(Serialize, Deserialize, Clone)]
pub struct Settings {
    pub theme: ThemeMode,
    pub default_model: String,
    /// Provider id of the currently selected chat model ("" = mock engine).
    #[serde(default)]
    pub selected_provider: String,
    /// Model id within that provider.
    #[serde(default)]
    pub selected_model: String,
    pub ctx_size: u32,
    pub gpu_layers: i32,
    pub threads: i32,
    /// Path to llama-server.exe ("" = managed copy under data/runtime).
    #[serde(default)]
    pub llama_bin: String,
    /// Folder scanned for local GGUF models ("" = data/models).
    #[serde(default)]
    pub models_dir: String,
    /// UI zoom / font scale (1.0 = default).
    #[serde(default = "default_font_scale")]
    pub font_scale: f32,
    /// Provider id used for RAG embeddings ("" = none; disables retrieval).
    #[serde(default)]
    pub embed_provider: String,
    /// Embedding model id within that provider.
    #[serde(default)]
    pub embed_model: String,
    /// Default backend for local GGUF models.
    #[serde(default)]
    pub default_local_engine: LocalEngine,
    /// Per-model engine overrides, keyed by model path. Absent = use default.
    #[serde(default)]
    pub model_engines: BTreeMap<String, LocalEngine>,
    /// HuggingFace access token (gated repos), like Jan's General > HF token.
    #[serde(default)]
    pub hf_token: String,
    /// Extension id -> enabled. Missing = the extension's default.
    #[serde(default)]
    pub extensions: BTreeMap<String, bool>,
    /// llama.cpp KV cache type: "f16" (default), "q8_0", "q4_0".
    #[serde(default = "default_kv")]
    pub kv_cache: String,
    /// Summarize older messages automatically when the chat nears the limit.
    #[serde(default = "yes")]
    pub auto_compact: bool,
    /// Stop llama-server after this many idle minutes (0 = never).
    #[serde(default = "default_unload")]
    pub unload_after_min: u32,
    /// Global quick-ask hotkey (Alt+Space).
    #[serde(default = "yes")]
    pub quick_hotkey: bool,
    /// Tray icon.
    #[serde(default = "yes")]
    pub tray_icon: bool,
    /// Closing the window hides it to the tray instead of quitting.
    #[serde(default)]
    pub close_to_tray: bool,
    /// Check GitHub for a newer luxon on startup.
    #[serde(default = "yes")]
    pub check_updates: bool,
    /// Command that starts a Fermion server (Start button on its provider page).
    #[serde(default)]
    pub fermion_cmd: String,
}

fn default_kv() -> String {
    "f16".to_owned()
}
fn yes() -> bool {
    true
}
fn default_unload() -> u32 {
    15
}

pub fn default_font_scale() -> f32 {
    1.0
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            theme: ThemeMode::Dark,
            default_model: "mock".to_owned(),
            selected_provider: String::new(),
            selected_model: String::new(),
            ctx_size: 8192,
            gpu_layers: -1,
            threads: -1,
            llama_bin: String::new(),
            models_dir: String::new(),
            font_scale: 1.0,
            embed_provider: String::new(),
            embed_model: String::new(),
            default_local_engine: LocalEngine::default(),
            model_engines: BTreeMap::new(),
            hf_token: String::new(),
            extensions: BTreeMap::new(),
            kv_cache: default_kv(),
            auto_compact: true,
            unload_after_min: default_unload(),
            quick_hotkey: true,
            tray_icon: true,
            close_to_tray: false,
            check_updates: true,
            fermion_cmd: String::new(),
        }
    }
}
