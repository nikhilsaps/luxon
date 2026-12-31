//! First-run helpers that talk to GitHub:
//! - download + unpack the official llama.cpp Windows build (CUDA when an
//!   NVIDIA GPU is present, else CPU), so luxon works out of the box;
//! - check whether a newer luxon release exists.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Variant {
    Cuda,
    Vulkan,
    Cpu,
}

impl Variant {
    pub fn label(&self) -> &'static str {
        match self {
            Variant::Cuda => "NVIDIA CUDA 12.4",
            Variant::Vulkan => "Vulkan (AMD / Intel GPUs)",
            Variant::Cpu => "CPU only",
        }
    }
    pub const ALL: [Variant; 3] = [Variant::Cuda, Variant::Vulkan, Variant::Cpu];
    fn asset(&self, tag: &str) -> String {
        match self {
            Variant::Cuda => format!("llama-{tag}-bin-win-cuda-12.4-x64.zip"),
            Variant::Vulkan => format!("llama-{tag}-bin-win-vulkan-x64.zip"),
            Variant::Cpu => format!("llama-{tag}-bin-win-cpu-x64.zip"),
        }
    }
    pub fn dir_name(&self) -> &'static str {
        match self {
            Variant::Cuda => "runtime-cuda",
            Variant::Vulkan => "runtime-vulkan",
            Variant::Cpu => "runtime",
        }
    }
}

/// Best default for this machine.
pub fn detect() -> Variant {
    if crate::sys::nvidia_gpu().is_some() {
        Variant::Cuda
    } else {
        Variant::Cpu
    }
}

/// Shared progress for the UI.
#[derive(Default)]
pub struct Job {
    pub done_bytes: AtomicU64,
    pub total_bytes: AtomicU64,
    pub finished: AtomicBool,
    pub cancel: AtomicBool,
    pub stage: Mutex<String>,
    /// Ok(path to llama-server.exe) | Err(message)
    pub result: Mutex<Option<Result<PathBuf, String>>>,
}

impl Job {
    pub fn fraction(&self) -> Option<f32> {
        let t = self.total_bytes.load(Ordering::Relaxed);
        (t > 0).then(|| self.done_bytes.load(Ordering::Relaxed) as f32 / t as f32)
    }
    fn set_stage(&self, s: impl Into<String>) {
        if let Ok(mut g) = self.stage.lock() {
            *g = s.into();
        }
    }
}

fn gh_get(url: &str) -> Result<serde_json::Value, String> {
    let resp = ureq::get(url)
        .header("User-Agent", "luxon")
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format!("GitHub request failed: {e}"))?;
    resp.into_body().read_json().map_err(|e| format!("bad GitHub reply: {e}"))
}

/// Newest llama.cpp build tag ("b13870") plus download URLs for a variant:
/// (tag, main zip url, size, optional cudart zip url + size).
fn find_release(v: Variant) -> Result<(String, String, u64, Option<(String, u64)>), String> {
    // "latest" is sometimes a non-build tag; scan recent releases for bNNNN.
    let list = gh_get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10")?;
    for rel in list.as_array().cloned().unwrap_or_default() {
        let tag = rel["tag_name"].as_str().unwrap_or("").to_owned();
        if !tag.starts_with('b') {
            continue;
        }
        let assets = rel["assets"].as_array().cloned().unwrap_or_default();
        let find = |name: &str| {
            assets
                .iter()
                .find(|a| a["name"].as_str() == Some(name))
                .map(|a| (a["browser_download_url"].as_str().unwrap_or("").to_owned(), a["size"].as_u64().unwrap_or(0)))
        };
        if let Some((url, size)) = find(&v.asset(&tag)) {
            let cudart = if v == Variant::Cuda { find("cudart-llama-bin-win-cuda-12.4-x64.zip") } else { None };
            if v == Variant::Cuda && cudart.is_none() {
                continue;
            }
            return Ok((tag, url, size, cudart));
        }
    }
    Err("no matching llama.cpp build found in the recent releases".into())
}

fn download(url: &str, dest: &Path, job: &Job) -> Result<(), String> {
    let resp = ureq::get(url).header("User-Agent", "luxon").call().map_err(|e| format!("download failed: {e}"))?;
    let mut r = resp.into_body().into_reader();
    let mut f = std::fs::File::create(dest).map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        if job.cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let n = r.read(&mut buf).map_err(|e| format!("download interrupted: {e}"))?;
        if n == 0 {
            break;
        }
        f.write_all(&buf[..n]).map_err(|e| format!("write failed: {e}"))?;
        job.done_bytes.fetch_add(n as u64, Ordering::Relaxed);
    }
    Ok(())
}

/// Unzip with Windows' built-in bsdtar (ships with Windows 10 1803+).
fn unzip(zip: &Path, into: &Path) -> Result<(), String> {
    std::fs::create_dir_all(into).map_err(|e| e.to_string())?;
    let mut cmd = std::process::Command::new("tar");
    cmd.arg("-xf").arg(zip).arg("-C").arg(into);
    crate::sys::no_window(&mut cmd);
    let out = cmd.output().map_err(|e| format!("cannot run tar: {e}"))?;
    if !out.status.success() {
        return Err(format!("unzip failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(())
}

/// llama-server.exe somewhere under `dir` (zips sometimes nest a folder).
pub fn find_server(dir: &Path) -> Option<PathBuf> {
    let direct = dir.join("llama-server.exe");
    if direct.exists() {
        return Some(direct);
    }
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let p = e.path().join("llama-server.exe");
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// Start the download on a background thread.
pub fn start_install(v: Variant, data_root: PathBuf) -> Arc<Job> {
    let job = Arc::new(Job::default());
    let j = job.clone();
    std::thread::spawn(move || {
        let res = (|| -> Result<PathBuf, String> {
            j.set_stage("finding the latest llama.cpp build...");
            let (tag, url, size, cudart) = find_release(v)?;
            let total = size + cudart.as_ref().map(|c| c.1).unwrap_or(0);
            j.total_bytes.store(total, Ordering::Relaxed);
            let dir = data_root.join(v.dir_name());
            let tmp = data_root.join("runtime-download");
            let _ = std::fs::create_dir_all(&tmp);
            j.set_stage(format!("downloading llama.cpp {tag} ({})...", v.label()));
            let zip = tmp.join("llama.zip");
            download(&url, &zip, &j)?;
            let cud_zip = tmp.join("cudart.zip");
            if let Some((cu, _)) = &cudart {
                j.set_stage("downloading CUDA runtime...");
                download(cu, &cud_zip, &j)?;
            }
            j.set_stage("unpacking...");
            unzip(&zip, &dir)?;
            if cudart.is_some() {
                unzip(&cud_zip, &dir)?;
            }
            let _ = std::fs::remove_dir_all(&tmp);
            find_server(&dir).ok_or_else(|| "llama-server.exe not in the downloaded zip".to_string())
        })();
        if let Ok(mut g) = j.result.lock() {
            *g = Some(res);
        }
        j.finished.store(true, Ordering::Relaxed);
    });
    job
}

// ---- update check ----

/// Compare dotted versions ("0.2.0" > "0.1.10").
pub fn newer(remote: &str, local: &str) -> bool {
    let parse = |s: &str| -> Vec<u64> {
        s.trim_start_matches('v').split(['.', '-']).map(|x| x.parse().unwrap_or(0)).take(3).collect()
    };
    parse(remote) > parse(local)
}

/// Latest luxon release: Some((tag, url)) if it is newer than this build.
pub fn check_update() -> Option<(String, String)> {
    let v = gh_get("https://api.github.com/repos/nikhilsaps/luxon/releases/latest").ok()?;
    let tag = v["tag_name"].as_str()?.to_owned();
    let url = v["html_url"].as_str().unwrap_or("https://github.com/nikhilsaps/luxon/releases").to_owned();
    newer(&tag, env!("CARGO_PKG_VERSION")).then_some((tag, url))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_compare() {
        assert!(newer("v0.2.0", "0.1.0"));
        assert!(newer("v0.1.10", "0.1.9"));
        assert!(!newer("v0.1.0", "0.1.0"));
        assert!(!newer("v0.0.9", "0.1.0"));
    }

    #[test]
    fn asset_names() {
        assert_eq!(Variant::Cuda.asset("b1"), "llama-b1-bin-win-cuda-12.4-x64.zip");
        assert_eq!(Variant::Cpu.asset("b1"), "llama-b1-bin-win-cpu-x64.zip");
    }

    /// Real GitHub lookup (network): finds the CUDA + cudart assets.
    #[test]
    #[ignore]
    fn find_release_real() {
        let (tag, url, size, cud) = find_release(Variant::Cuda).expect("release");
        eprintln!("{tag} {url} {size} {cud:?}");
        assert!(url.ends_with(".zip") && cud.is_some());
        eprintln!("update: {:?}", check_update());
    }
}
