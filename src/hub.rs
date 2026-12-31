//! HuggingFace model hub: search GGUF repos, list their .gguf files, and
//! download a chosen quant into the models folder with live progress. Pure
//! ureq; mirrors Jan's Hub screen. Networking lives here; the app layer owns
//! the download jobs + progress UI.

use serde::Deserialize;
use std::io::Read;
use std::path::{Path, PathBuf};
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

/// Folder a repo's files land in: `models_dir/<owner>__<repo>/`.
pub fn dest_dir(models_dir: &Path, model_id: &str) -> PathBuf {
    models_dir.join(model_id.replace('/', "__"))
}

/// Final on-disk path for a repo file (subfolders in the repo are flattened).
pub fn local_path(models_dir: &Path, model_id: &str, filename: &str) -> PathBuf {
    let base = filename.rsplit('/').next().unwrap_or(filename);
    dest_dir(models_dir, model_id).join(base)
}

/// True for vision projector files (llama.cpp `--mmproj`).
pub fn is_mmproj(filename: &str) -> bool {
    filename.to_lowercase().contains("mmproj")
}

/// Pick the projector to pair with a model: F16 first, then Q8, else smallest.
pub fn pick_mmproj(files: &[HubFile]) -> Option<&HubFile> {
    let mm: Vec<&HubFile> = files.iter().filter(|f| is_mmproj(&f.filename)).collect();
    let by = |needle: &str| {
        mm.iter()
            .find(|f| {
                let n = f.filename.to_lowercase();
                // "bf16" contains "f16"; llama.cpp handles plain F16 best.
                n.contains(needle) && !(needle == "f16" && n.contains("bf16"))
            })
            .copied()
    };
    by("f16")
        .or_else(|| by("q8"))
        .or_else(|| mm.iter().min_by_key(|f| f.size).copied())
}

/// A live download job, observed by the UI each frame. The worker thread
/// keeps going when the user leaves the Hub; only Cancel or quitting stops it.
/// A cancelled / interrupted job leaves `<file>.part`, which resumes (HTTP
/// Range) the next time the same file is downloaded.
pub struct DownloadJob {
    pub model_id: String,
    pub filename: String,
    pub received: Arc<AtomicU64>,
    pub total: Arc<AtomicU64>,
    /// Bytes already on disk when this attempt started (for speed).
    pub resumed_from: Arc<AtomicU64>,
    pub done: Arc<AtomicBool>,
    pub cancel: Arc<AtomicBool>,
    pub error: Arc<Mutex<Option<String>>>,
    pub started: std::time::Instant,
    /// UI bookkeeping: the finish toast has been shown.
    pub notified: bool,
}

impl DownloadJob {
    pub fn fraction(&self) -> f32 {
        let total = self.total.load(Ordering::Relaxed);
        if total == 0 {
            return 0.0;
        }
        (self.received.load(Ordering::Relaxed) as f64 / total as f64).min(1.0) as f32
    }
    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Relaxed)
    }
    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|g| g.clone())
    }
    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub fn was_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
    /// Average bytes/second for this attempt.
    pub fn speed(&self) -> f64 {
        let got = self
            .received
            .load(Ordering::Relaxed)
            .saturating_sub(self.resumed_from.load(Ordering::Relaxed));
        let secs = self.started.elapsed().as_secs_f64().max(0.5);
        got as f64 / secs
    }
}

/// Start downloading `filename` from `model_id` into `models_dir/<repo>/`.
/// Returns immediately; work happens on a background thread. Resumes a
/// leftover `.part`, retries network drops (5x with backoff), and reports
/// gated repos / 404s in plain words. `token` = HuggingFace access token.
pub fn start_download(
    model_id: &str,
    filename: &str,
    models_dir: &Path,
    token: Option<String>,
) -> DownloadJob {
    let job = DownloadJob {
        model_id: model_id.to_string(),
        filename: filename.to_string(),
        received: Arc::new(AtomicU64::new(0)),
        total: Arc::new(AtomicU64::new(0)),
        resumed_from: Arc::new(AtomicU64::new(0)),
        done: Arc::new(AtomicBool::new(false)),
        cancel: Arc::new(AtomicBool::new(false)),
        error: Arc::new(Mutex::new(None)),
        started: std::time::Instant::now(),
        notified: false,
    };
    let url = download_url(model_id, filename);
    let final_path = local_path(models_dir, model_id, filename);
    let (received, total, resumed, done, cancel, error) = (
        job.received.clone(),
        job.total.clone(),
        job.resumed_from.clone(),
        job.done.clone(),
        job.cancel.clone(),
        job.error.clone(),
    );
    std::thread::spawn(move || {
        let res = run_download(&url, &final_path, token.as_deref(), &received, &total, &resumed, &cancel);
        if let Err(msg) = res {
            if let Ok(mut g) = error.lock() {
                *g = Some(msg);
            }
        }
        done.store(true, Ordering::Relaxed);
    });
    job
}

fn run_download(
    url: &str,
    final_path: &Path,
    token: Option<&str>,
    received: &AtomicU64,
    total: &AtomicU64,
    resumed: &AtomicU64,
    cancel: &AtomicBool,
) -> Result<(), String> {
    use std::io::Write;
    use std::time::Duration;
    let dir = final_path.parent().ok_or("bad destination")?;
    std::fs::create_dir_all(dir).map_err(|e| format!("can't create {}: {e}", dir.display()))?;
    let fname = final_path.file_name().and_then(|x| x.to_str()).unwrap_or("model.gguf");
    let tmp = dir.join(format!("{fname}.part"));

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build()
        .into();

    const MAX_RETRIES: u32 = 5;
    let mut failures = 0u32;
    let mut first = true;
    let retry = |why: String, failures: &mut u32| -> Result<(), String> {
        *failures += 1;
        if *failures > MAX_RETRIES {
            return Err(format!("{why} (gave up after {MAX_RETRIES} retries; click Download again to resume)"));
        }
        std::thread::sleep(Duration::from_secs(2 * *failures as u64));
        Ok(())
    };

    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let offset = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        received.store(offset, Ordering::Relaxed);
        if first {
            resumed.store(offset, Ordering::Relaxed);
            first = false;
        }
        let mut req = agent.get(url);
        if offset > 0 {
            req = req.header("Range", &format!("bytes={offset}-"));
        }
        if let Some(t) = token.filter(|t| !t.trim().is_empty()) {
            req = req.header("Authorization", &format!("Bearer {}", t.trim()));
        }
        let resp = match req.call() {
            Ok(r) => r,
            Err(e) => {
                retry(format!("network error: {e}"), &mut failures)?;
                continue;
            }
        };
        let status = resp.status().as_u16();
        let header = |k: &str| {
            resp.headers()
                .get(k)
                .and_then(|v| v.to_str().ok())
                .map(|s| s.to_string())
        };
        let len = header("content-length").and_then(|s| s.parse::<u64>().ok());
        let append = match status {
            200 => {
                if let Some(l) = len {
                    total.store(l, Ordering::Relaxed);
                }
                received.store(0, Ordering::Relaxed);
                false
            }
            206 => {
                let full = header("content-range")
                    .and_then(|r| r.rsplit('/').next().and_then(|t| t.trim().parse::<u64>().ok()))
                    .or(len.map(|l| l + offset));
                if let Some(f) = full {
                    total.store(f, Ordering::Relaxed);
                }
                true
            }
            416 if offset > 0 => {
                // Range past the end: the .part is already complete.
                std::fs::rename(&tmp, final_path).map_err(|e| format!("finalize failed: {e}"))?;
                return Ok(());
            }
            401 | 403 => {
                return Err("HuggingFace refused the download (gated or private repo). Accept the \
                     model's license on huggingface.co, then paste your HF token in \
                     Settings > General."
                    .into())
            }
            404 => return Err("file not found on HuggingFace (404)".into()),
            429 | 500..=599 => {
                retry(format!("HuggingFace returned HTTP {status}"), &mut failures)?;
                continue;
            }
            other => return Err(format!("unexpected HTTP {other} from HuggingFace")),
        };

        let mut file = if append {
            std::fs::OpenOptions::new()
                .append(true)
                .open(&tmp)
                .map_err(|e| format!("open {} failed: {e}", tmp.display()))?
        } else {
            std::fs::File::create(&tmp).map_err(|e| format!("create file failed: {e}"))?
        };

        let mut reader = resp.into_body().into_reader();
        let mut buf = vec![0u8; 1 << 20];
        let mut broke: Option<String> = None;
        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = file.flush();
                return Err("cancelled".into());
            }
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    file.write_all(&buf[..n])
                        .map_err(|e| format!("write failed (disk full?): {e}"))?;
                    received.fetch_add(n as u64, Ordering::Relaxed);
                    failures = 0;
                }
                Err(e) => {
                    broke = Some(format!("connection dropped: {e}"));
                    break;
                }
            }
        }
        let _ = file.flush();
        drop(file);
        let want = total.load(Ordering::Relaxed);
        let have = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        if broke.is_none() && (want == 0 || have >= want) {
            std::fs::rename(&tmp, final_path).map_err(|e| format!("finalize failed: {e}"))?;
            return Ok(());
        }
        let why = broke.unwrap_or_else(|| format!("stream ended early ({have} of {want} bytes)"));
        retry(why, &mut failures)?;
    }
}

/// Leftover `.part` files under the models folder: (model_id, filename, bytes).
/// Lets the Hub offer "Resume" for downloads interrupted by quitting.
pub fn partial_downloads(models_dir: &Path) -> Vec<(String, String, u64)> {
    let mut out = Vec::new();
    let Ok(dirs) = std::fs::read_dir(models_dir) else { return out };
    for d in dirs.flatten() {
        let folder = d.file_name().to_string_lossy().to_string();
        let Some((owner, repo)) = folder.split_once("__") else { continue };
        let Ok(files) = std::fs::read_dir(d.path()) else { continue };
        for f in files.flatten() {
            let name = f.file_name().to_string_lossy().to_string();
            if let Some(base) = name.strip_suffix(".part") {
                let size = f.metadata().map(|m| m.len()).unwrap_or(0);
                out.push((format!("{owner}/{repo}"), base.to_string(), size));
            }
        }
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    fn f(name: &str, size: u64) -> HubFile {
        HubFile { filename: name.into(), size }
    }

    #[test]
    fn mmproj_pick_prefers_f16() {
        let files = vec![
            f("model-Q4_K_M.gguf", 10),
            f("mmproj-BF16.gguf", 5),
            f("mmproj-F16.gguf", 5),
            f("mmproj-F32.gguf", 9),
        ];
        assert_eq!(pick_mmproj(&files).unwrap().filename, "mmproj-F16.gguf");
        assert!(pick_mmproj(&[f("a.gguf", 1)]).is_none());
    }

    #[test]
    fn local_path_flattens_repo_subfolders() {
        let p = local_path(Path::new("C:/m"), "org/repo", "sub/x.gguf");
        assert!(p.ends_with("org__repo/x.gguf") || p.ends_with("org__repo\\x.gguf"));
    }

    /// Real download through luxon's own downloader into the luxon models dir.
    /// LX_REPO=org/repo LX_FILES=a.gguf,b.gguf cargo test download_real -- --ignored --nocapture
    #[test]
    #[ignore]
    fn download_real() {
        let repo = std::env::var("LX_REPO").expect("LX_REPO");
        let files = std::env::var("LX_FILES").expect("LX_FILES");
        let dir = crate::store::models_dir("");
        for file in files.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let job = start_download(&repo, file, &dir, std::env::var("HF_TOKEN").ok());
            let mut last = std::time::Instant::now();
            while !job.is_done() {
                std::thread::sleep(std::time::Duration::from_millis(500));
                if last.elapsed().as_secs() >= 10 {
                    last = std::time::Instant::now();
                    println!(
                        "{file}: {:.1}% {:.1} MB/s",
                        job.fraction() * 100.0,
                        job.speed() / 1_048_576.0
                    );
                }
            }
            assert!(job.error().is_none(), "{file}: {:?}", job.error());
            let p = local_path(&dir, &repo, file);
            println!("DONE {} ({} bytes)", p.display(), std::fs::metadata(&p).unwrap().len());
        }
    }
}
