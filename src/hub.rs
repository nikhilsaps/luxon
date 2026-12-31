//! HuggingFace model hub: search GGUF repos, list their .gguf files, and
//! download a chosen quant into the models folder with live progress. Pure
//! ureq; mirrors Jan's Hub screen. Networking lives here; the app layer owns
//! the download jobs + progress UI.

use serde::Deserialize;
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub struct HubModel {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
}

#[derive(Clone)]
pub struct HubFile {
    pub filename: String,
    pub size: u64,
}

#[derive(Deserialize)]
struct RawModel {
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
}

#[derive(Deserialize)]
struct RawSibling {
    rfilename: String,
    #[serde(default)]
    size: u64,
}

#[derive(Deserialize)]
struct RawDetail {
    #[serde(default)]
    siblings: Vec<RawSibling>,
}

/// Search HuggingFace for GGUF models, most-downloaded first.
pub fn search_models(query: &str) -> Result<Vec<HubModel>, String> {
    let q = urlencode(query);
    let url = format!(
        "https://huggingface.co/api/models?filter=gguf&search={q}&sort=downloads&direction=-1&limit=40"
    );
    let mut resp = ureq::get(&url)
        .call()
        .map_err(|e| format!("search failed: {e}"))?;
    let raw: Vec<RawModel> = resp
        .body_mut()
        .read_json()
        .map_err(|e| format!("bad search response: {e}"))?;
    Ok(raw
        .into_iter()
        .map(|m| HubModel {
            id: m.id,
            downloads: m.downloads,
            likes: m.likes,
        })
        .collect())
}

/// List the .gguf files in a repo (with sizes).
pub fn list_ggufs(model_id: &str) -> Result<Vec<HubFile>, String> {
    let url = format!("https://huggingface.co/api/models/{model_id}?blobs=true");
    let mut resp = ureq::get(&url)
        .call()
        .map_err(|e| format!("detail failed: {e}"))?;
    let detail: RawDetail = resp
        .body_mut()
        .read_json()
        .map_err(|e| format!("bad detail response: {e}"))?;
    let mut files: Vec<HubFile> = detail
        .siblings
        .into_iter()
        .filter(|s| s.rfilename.to_lowercase().ends_with(".gguf"))
        .map(|s| HubFile {
            filename: s.rfilename,
            size: s.size,
        })
        .collect();
    files.sort_by(|a, b| a.filename.cmp(&b.filename));
    Ok(files)
}

pub fn download_url(model_id: &str, filename: &str) -> String {
    format!("https://huggingface.co/{model_id}/resolve/main/{filename}?download=true")
}

/// A live download job, observed by the UI each frame.
pub struct DownloadJob {
    pub model_id: String,
    pub filename: String,
    pub received: Arc<AtomicU64>,
    pub total: Arc<AtomicU64>,
    pub done: Arc<AtomicBool>,
    pub error: Arc<Mutex<Option<String>>>,
}

impl DownloadJob {
    pub fn fraction(&self) -> f32 {
        let total = self.total.load(Ordering::Relaxed);
        if total == 0 {
            return 0.0;
        }
        (self.received.load(Ordering::Relaxed) as f64 / total as f64) as f32
    }
}

/// Start downloading `filename` from `model_id` into `models_dir/<repo>/`.
/// Returns a job handle immediately; work happens on a background thread.
pub fn start_download(model_id: &str, filename: &str, models_dir: &PathBuf) -> DownloadJob {
    let received = Arc::new(AtomicU64::new(0));
    let total = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let error = Arc::new(Mutex::new(None));

    let job = DownloadJob {
        model_id: model_id.to_string(),
        filename: filename.to_string(),
        received: received.clone(),
        total: total.clone(),
        done: done.clone(),
        error: error.clone(),
    };

    let url = download_url(model_id, filename);
    let repo_folder = model_id.replace('/', "__");
    let dir = models_dir.join(&repo_folder);
    let fname = filename.to_string();

    std::thread::spawn(move || {
        let finish = |e: Option<String>| {
            if let Some(msg) = e {
                if let Ok(mut g) = error.lock() {
                    *g = Some(msg);
                }
            }
            done.store(true, Ordering::Relaxed);
        };

        if let Err(e) = std::fs::create_dir_all(&dir) {
            return finish(Some(format!("mkdir failed: {e}")));
        }
        let resp = match ureq::get(&url).call() {
            Ok(r) => r,
            Err(e) => return finish(Some(format!("download request failed: {e}"))),
        };
        if let Some(len) = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
        {
            total.store(len, Ordering::Relaxed);
        }

        let tmp = dir.join(format!("{fname}.part"));
        let final_path = dir.join(&fname);
        let mut file = match std::fs::File::create(&tmp) {
            Ok(f) => f,
            Err(e) => return finish(Some(format!("create file failed: {e}"))),
        };

        let mut reader = resp.into_body().into_reader();
        let mut buf = vec![0u8; 1 << 20]; // 1 MiB
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    use std::io::Write;
                    if let Err(e) = file.write_all(&buf[..n]) {
                        return finish(Some(format!("write failed: {e}")));
                    }
                    received.fetch_add(n as u64, Ordering::Relaxed);
                }
                Err(e) => return finish(Some(format!("read failed: {e}"))),
            }
        }
        drop(file);
        if let Err(e) = std::fs::rename(&tmp, &final_path) {
            return finish(Some(format!("finalize failed: {e}")));
        }
        finish(None);
    });

    job
}

fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}
