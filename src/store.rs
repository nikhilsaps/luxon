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
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_settings(s: &Settings) {
    let root = data_root();
    ensure(&root);
    if let Ok(j) = serde_json::to_string_pretty(s) {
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
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    crate::providers::merge(saved)
}

pub fn save_providers(list: &[Provider]) {
    let root = data_root();
    ensure(&root);
    if let Ok(j) = serde_json::to_string_pretty(list) {
        let _ = fs::write(root.join("providers.json"), j);
    }
}
