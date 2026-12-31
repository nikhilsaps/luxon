//! Managed llama.cpp subprocess engine. luxon spawns the official
//! `llama-server.exe` (standard CLI, OpenAI-compatible `/v1`), waits for its
//! `/health` endpoint, then streams through the shared OpenAI client. This
//! mirrors Jan, whose engine is also llama.cpp, but without any C++ build: we
//! just manage a prebuilt binary as a child process.

use super::openai_http::{build_body, build_messages, stream_chat};
use super::{Engine, GenEvent, Generation};
use crate::model::{Message, Parameters};
use std::path::{Path, PathBuf};
use std::process::Child;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Keeps at most one llama-server child alive, reusing it across turns while
/// the selected model is unchanged.
#[derive(Default)]
pub struct LlamaManager {
    child: Option<Child>,
    model_path: Option<String>,
    port: u16,
    log_path: Option<PathBuf>,
}

impl LlamaManager {
    pub fn shared() -> Arc<Mutex<LlamaManager>> {
        Arc::new(Mutex::new(LlamaManager::default()))
    }

    pub fn is_running(&mut self) -> bool {
        if let Some(c) = &mut self.child {
            matches!(c.try_wait(), Ok(None))
        } else {
            false
        }
    }

    pub fn running_model(&self) -> Option<&str> {
        self.model_path.as_deref()
    }

    pub fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        self.model_path = None;
    }

    /// Ensure a server is running for `model_path`; return its base_url
    /// (`http://127.0.0.1:<port>/v1`). Reuses an existing server if the model
    /// matches and it is still alive.
    pub fn ensure(
        &mut self,
        bin: &Path,
        model_path: &str,
        ngl: i32,
        ctx: u32,
        threads: i32,
        log_dir: &Path,
    ) -> Result<String, String> {
        if self.is_running() && self.model_path.as_deref() == Some(model_path) {
            return Ok(self.base_url());
        }
        // Different model (or dead): restart.
        self.stop();

        if !bin.exists() {
            return Err(format!(
                "llama-server not found at {}. Download the runtime in Settings > Models.",
                bin.display()
            ));
        }
        if !Path::new(model_path).exists() {
            return Err(format!("model file not found: {model_path}"));
        }

        let port = pick_port();
        let _ = std::fs::create_dir_all(log_dir);
        let log_path = log_dir.join("llama-server.log");
        let log = std::fs::File::create(&log_path)
            .map_err(|e| format!("cannot open log: {e}"))?;
        let log_err = log.try_clone().map_err(|e| format!("log clone: {e}"))?;

        let mut cmd = std::process::Command::new(bin);
        cmd.arg("-m")
            .arg(model_path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("-c")
            .arg(ctx.to_string())
            .arg("-ngl")
            .arg(if ngl < 0 { "999".to_string() } else { ngl.to_string() })
            .arg("--jinja");
        if threads > 0 {
            cmd.arg("-t").arg(threads.to_string());
        }
        cmd.stdout(std::process::Stdio::from(log))
            .stderr(std::process::Stdio::from(log_err));
        no_window(&mut cmd);

        let child = cmd.spawn().map_err(|e| format!("spawn failed: {e}"))?;
        self.child = Some(child);
        self.model_path = Some(model_path.to_string());
        self.port = port;
        self.log_path = Some(log_path);

        self.wait_healthy(Duration::from_secs(180))?;
        Ok(self.base_url())
    }

    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }

    fn wait_healthy(&mut self, timeout: Duration) -> Result<(), String> {
        let health = format!("http://127.0.0.1:{}/health", self.port);
        let start = Instant::now();
        loop {
            // If the child died, surface the tail of its log.
            if !self.is_running() {
                return Err(format!(
                    "llama-server exited during startup. See log: {}",
                    self.log_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_default()
                ));
            }
            match ureq::get(&health).call() {
                // Any 2xx from /health means the model is loaded and ready.
                Ok(_) => return Ok(()),
                // 503 = model still loading; anything else = not up yet.
                Err(ureq::Error::StatusCode(_)) => {}
                Err(_) => {}
            }
            if start.elapsed() > timeout {
                return Err("llama-server did not become healthy in time".to_string());
            }
            std::thread::sleep(Duration::from_millis(400));
        }
    }
}

impl Drop for LlamaManager {
    fn drop(&mut self) {
        self.stop();
    }
}

fn pick_port() -> u16 {
    // Bind to an ephemeral port, read it, release it for llama-server to reuse.
    std::net::TcpListener::bind("127.0.0.1:0")
        .ok()
        .and_then(|l| l.local_addr().ok())
        .map(|a| a.port())
        .unwrap_or(18099)
}

#[cfg(windows)]
fn no_window(cmd: &mut std::process::Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn no_window(_cmd: &mut std::process::Command) {}

/// An Engine backed by a managed llama-server subprocess.
pub struct LlamaEngine {
    manager: Arc<Mutex<LlamaManager>>,
    bin: PathBuf,
    model_path: String,
    label: String,
    ngl: i32,
    ctx: u32,
    threads: i32,
    log_dir: PathBuf,
}

impl LlamaEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        manager: Arc<Mutex<LlamaManager>>,
        bin: PathBuf,
        model_path: String,
        label: String,
        ngl: i32,
        ctx: u32,
        threads: i32,
        log_dir: PathBuf,
    ) -> Self {
        Self {
            manager,
            bin,
            model_path,
            label,
            ngl,
            ctx,
            threads,
            log_dir,
        }
    }
}

impl Engine for LlamaEngine {
    fn name(&self) -> &str {
        &self.label
    }

    fn start(&self, system: &str, history: &[Message], params: &Parameters) -> Generation {
        let (tx, rx) = std::sync::mpsc::channel();
        let manager = self.manager.clone();
        let bin = self.bin.clone();
        let model_path = self.model_path.clone();
        let (ngl, ctx, threads) = (self.ngl, self.ctx, self.threads);
        let log_dir = self.log_dir.clone();
        let model_label = self.label.clone();
        let body = build_body(&model_label, build_messages(system, history), params);

        std::thread::spawn(move || {
            let _ = tx.send(GenEvent::Status("loading model into llama.cpp...".into()));
            let base_url = {
                let mut m = match manager.lock() {
                    Ok(m) => m,
                    Err(_) => {
                        let _ = tx.send(GenEvent::Error("engine lock poisoned".into()));
                        return;
                    }
                };
                match m.ensure(&bin, &model_path, ngl, ctx, threads, &log_dir) {
                    Ok(u) => u,
                    Err(e) => {
                        let _ = tx.send(GenEvent::Error(e));
                        return;
                    }
                }
            };
            let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
            stream_chat(&url, "", &body, &tx);
        });

        Generation { rx }
    }
}
