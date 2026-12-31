//! On-disk persistence. Mirrors Jan's layout under %APPDATA%\luxon\data:
//!   settings.json
//!   assistants/<id>/assistant.json
//!   threads/<uuid>/thread.json + messages.jsonl

use crate::model::{Assistant, Message, Settings, Thread};
use std::fs;
use std::path::PathBuf;

pub fn data_root() -> PathBuf {
    let base = dirs::data_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join("luxon").join("data")
}

fn ensure(dir: &PathBuf) {
    let _ = fs::create_dir_all(dir);
}

// ---- settings ----

pub fn load_settings() -> Settings {
    let p = data_root().join("settings.json");
    fs::read_to_string(&p)
        .ok()
        // Notepad / PowerShell 5 like to add a UTF-8 BOM; serde rejects it.
        .and_then(|s| serde_json::from_str::<Settings>(s.trim_start_matches('\u{feff}')).ok())
        .map(|mut s| {
            s.hf_token = crate::sys::unprotect(&s.hf_token);
            s
        })
        .unwrap_or_default()
}

pub fn save_settings(s: &Settings) {
    let root = data_root();
    ensure(&root);
    // Secrets at rest are DPAPI-encrypted for this Windows user.
    let mut s = s.clone();
    s.hf_token = crate::sys::protect(&s.hf_token);
    if let Ok(j) = serde_json::to_string_pretty(&s) {
        let _ = fs::write(root.join("settings.json"), j);
    }
}

// ---- assistant (single default for now) ----

pub fn load_assistant() -> Assistant {
    let p = data_root().join("assistants").join("luxon").join("assistant.json");
    fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

/// Load every assistant under assistants/<id>/assistant.json, sorted by name.
/// Falls back to a single default assistant when none exist on disk.
pub fn load_assistants() -> Vec<Assistant> {
    let dir = data_root().join("assistants");
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(&dir) {
        for e in entries.flatten() {
            let f = e.path().join("assistant.json");
            if let Some(a) = fs::read_to_string(&f)
                .ok()
                .and_then(|s| serde_json::from_str::<Assistant>(&s).ok())
            {
                out.push(a);
            }
        }
    }
    if out.is_empty() {
        out.push(Assistant::default());
    }
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    out
}

/// Remove an assistant's folder. No-op for the built-in "luxon" default.
pub fn delete_assistant(id: &str) {
    if id == "luxon" {
        return;
    }
    let dir = data_root().join("assistants").join(id);
    let _ = fs::remove_dir_all(dir);
}

pub fn save_assistant(a: &Assistant) {
    let dir = data_root().join("assistants").join(&a.id);
    ensure(&dir);
    if let Ok(j) = serde_json::to_string_pretty(a) {
        let _ = fs::write(dir.join("assistant.json"), j);
    }
}

// ---- threads ----

fn threads_dir() -> PathBuf {
    data_root().join("threads")
}

pub fn list_threads() -> Vec<Thread> {
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(threads_dir()) {
        for e in entries.flatten() {
            let p = e.path().join("thread.json");
            if let Ok(s) = fs::read_to_string(&p) {
                if let Ok(t) = serde_json::from_str::<Thread>(&s) {
                    out.push(t);
                }
            }
        }
    }
    out.sort_by(|a, b| b.updated.cmp(&a.updated));
    out
}

pub fn save_thread(t: &Thread) {
    let dir = threads_dir().join(&t.id);
    ensure(&dir);
    if let Ok(j) = serde_json::to_string_pretty(t) {
        let _ = fs::write(dir.join("thread.json"), j);
    }
}

pub fn rag_index_path(thread_id: &str) -> PathBuf {
    threads_dir().join(thread_id).join("rag_index.json")
}

pub fn load_rag_index(thread_id: &str) -> crate::rag::ThreadIndex {
    fs::read_to_string(rag_index_path(thread_id))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_rag_index(thread_id: &str, index: &crate::rag::ThreadIndex) {
    let dir = threads_dir().join(thread_id);
    ensure(&dir);
    if let Ok(j) = serde_json::to_string(index) {
        let _ = fs::write(rag_index_path(thread_id), j);
    }
}

pub fn delete_thread(id: &str) {
    let dir = threads_dir().join(id);
    let _ = fs::remove_dir_all(dir);
}

pub fn load_messages(thread_id: &str) -> Vec<Message> {
    let p = threads_dir().join(thread_id).join("messages.jsonl");
    let mut out = Vec::new();
    if let Ok(content) = fs::read_to_string(&p) {
        for line in content.lines() {
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(m) = serde_json::from_str::<Message>(line) {
                out.push(m);
            }
        }
    }
    out
}

pub fn save_messages(thread_id: &str, msgs: &[Message]) {
    let dir = threads_dir().join(thread_id);
    ensure(&dir);
    let mut buf = String::new();
    for m in msgs {
        if let Ok(j) = serde_json::to_string(m) {
            buf.push_str(&j);
            buf.push('\n');
        }
    }
    let _ = fs::write(dir.join("messages.jsonl"), buf);
}

// ---- providers ----

use crate::providers::Provider;

pub fn load_providers() -> Vec<Provider> {
    let p = data_root().join("providers.json");
    let saved: Vec<Provider> = fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<Provider>>(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default();
    let had_plain = saved.iter().any(|p| {
        (!p.api_key.is_empty() && !crate::sys::is_protected(&p.api_key))
            || p.extra_keys.iter().any(|k| !k.is_empty() && !crate::sys::is_protected(k))
    });
    let saved: Vec<Provider> = saved
        .into_iter()
        .map(|mut p| {
            p.api_key = crate::sys::unprotect(&p.api_key);
            p.extra_keys = p.extra_keys.iter().map(|k| crate::sys::unprotect(k)).collect();
            p
        })
        .collect();
    let merged = crate::providers::merge(saved);
    // Migrate keys saved in plain text by older builds.
    if had_plain {
        save_providers(&merged);
    }
    merged
}

/// API keys are encrypted with Windows DPAPI (tied to this Windows user)
/// before they touch disk; the in-memory copy stays plain.
pub fn save_providers(list: &[Provider]) {
    let root = data_root();
    ensure(&root);
    let list: Vec<Provider> = list
        .iter()
        .cloned()
        .map(|mut p| {
            p.api_key = crate::sys::protect(&p.api_key);
            p.extra_keys = p.extra_keys.iter().map(|k| crate::sys::protect(k)).collect();
            p
        })
        .collect();
    if let Ok(j) = serde_json::to_string_pretty(&list) {
        let _ = fs::write(root.join("providers.json"), j);
    }
}

// ---- local models + runtime paths ----

use std::path::Path;

/// A discovered local GGUF model.
#[derive(Clone)]
pub struct LocalModel {
    /// Display name (folder or file stem).
    pub name: String,
    /// Absolute path to the .gguf file.
    pub path: String,
    pub size_bytes: u64,
    /// A vision projector (mmproj*.gguf) sits next to it: can read images.
    pub vision: bool,
}

/// The vision projector for a model: an `*mmproj*.gguf` in the same folder.
/// llama-server needs it (`--mmproj`) to accept images.
pub fn find_mmproj(model_path: &str) -> Option<PathBuf> {
    let dir = Path::new(model_path).parent()?;
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
            n.contains("mmproj") && n.ends_with(".gguf")
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

pub fn runtime_dir() -> PathBuf {
    data_root().join("runtime")
}

pub fn log_dir() -> PathBuf {
    data_root().join("logs")
}

/// Resolve the llama-server binary path (explicit setting or managed copy).
pub fn llama_bin(explicit: &str) -> PathBuf {
    if !explicit.trim().is_empty() {
        return PathBuf::from(explicit);
    }
    let exe = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    runtime_dir().join(exe)
}

/// Resolve the models folder (explicit setting or data/models).
pub fn models_dir(explicit: &str) -> PathBuf {
    if !explicit.trim().is_empty() {
        return PathBuf::from(explicit);
    }
    data_root().join("models")
}

/// Scan a folder (recursively, one level of subfolders) for GGUF models.
/// Delete a GGUF model file from disk by its full path.
pub fn delete_model(path: &str) -> std::io::Result<()> {
    fs::remove_file(path)
}

pub fn scan_models(dir: &Path) -> Vec<LocalModel> {
    let mut out = Vec::new();
    collect_gguf(dir, &mut out, 0);
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    out
}

fn collect_gguf(dir: &Path, out: &mut Vec<LocalModel>, depth: u32) {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            if depth < 3 {
                collect_gguf(&p, out, depth + 1);
            }
        } else if p.extension().and_then(|x| x.to_str()) == Some("gguf") {
            // Skip obvious projector/mmproj shards for the picker.
            let fname = p.file_name().and_then(|x| x.to_str()).unwrap_or("");
            if fname.contains("mmproj") {
                continue;
            }
            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
            // Jan layout = one model per folder (folder name is the model);
            // Hub downloads land in "owner__repo" folders with several quants,
            // so those use the file name.
            let name = p
                .parent()
                .and_then(|par| par.file_name())
                .and_then(|x| x.to_str())
                .map(|s| s.to_string())
                .filter(|s| s != "models" && !s.contains("__"))
                .or_else(|| p.file_stem().and_then(|x| x.to_str()).map(|s| s.to_string()))
                .unwrap_or_else(|| fname.to_string());
            out.push(LocalModel {
                name,
                path: p.to_string_lossy().to_string(),
                size_bytes: size,
                vision: find_mmproj(&p.to_string_lossy()).is_some(),
            });
        }
    }
}

// ---- MCP config (Jan-compatible mcp_config.json) ----

use crate::mcp::McpConfig;

pub fn mcp_config_path() -> PathBuf {
    data_root().join("mcp_config.json")
}

pub fn load_mcp_config() -> McpConfig {
    fs::read_to_string(mcp_config_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_mcp_config(cfg: &McpConfig) {
    let root = data_root();
    ensure(&root);
    if let Ok(j) = serde_json::to_string_pretty(cfg) {
        let _ = fs::write(mcp_config_path(), j);
    }
}
