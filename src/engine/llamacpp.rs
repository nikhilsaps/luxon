//! Managed llama.cpp subprocess engine. luxon spawns the official
//! `llama-server.exe` (standard CLI, OpenAI-compatible `/v1`), waits for its
//! `/health` endpoint, then streams through the shared OpenAI client. This
//! mirrors Jan, whose engine is also llama.cpp, but without any C++ build: we
//! just manage a prebuilt binary as a child process.

use super::openai_http::{build_body, build_messages, stream_chat, stream_chat_tools};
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
                "llama-server not found at {}. Unzip a llama.cpp release (see README) and set its path in Settings > Local (llama.cpp).",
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
        // Vision: load the projector that sits next to the model.
        if let Some(mm) = crate::store::find_mmproj(model_path) {
            cmd.arg("--mmproj").arg(mm);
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
    /// OpenAI tool defs + executor (MCP, RAG, extensions). Empty = plain chat.
    tools: Vec<serde_json::Value>,
    tool_exec: Option<Arc<dyn crate::mcp::ToolExec>>,
}

impl LlamaEngine {
    /// Let the local model call tools (llama-server --jinja speaks the
    /// OpenAI tool-call format).
    pub fn with_tools(mut self, tools: Vec<serde_json::Value>, exec: Arc<dyn crate::mcp::ToolExec>) -> Self {
        self.tools = tools;
        self.tool_exec = Some(exec);
        self
    }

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
            tools: Vec::new(),
            tool_exec: None,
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
        let messages = build_messages(system, history);
        let params = params.clone();
        let tools = self.tools.clone();
        let exec = self.tool_exec.clone().filter(|_| !tools.is_empty());
        let body = build_body(&model_label, messages.clone(), &params);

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
            match exec {
                Some(exec) => stream_chat_tools(&url, &[], &model_label, messages, &params, &tools, &exec, &tx),
                None => stream_chat(&url, "", &body, &tx),
            }
        });

        Generation { rx }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Engine, GenEvent};
    use crate::model::{Message, Parameters, Role};

    /// Real vision run through luxon's own path: attach::load -> Message ->
    /// LlamaEngine (spawns llama-server with --mmproj) -> streamed reply.
    /// LX_BIN=llama-server.exe LX_MODEL=model.gguf LX_IMAGE=pic.png
    #[test]
    #[ignore]
    fn vision_real() {
        let bin = std::env::var("LX_BIN").expect("LX_BIN");
        let model = std::env::var("LX_MODEL").expect("LX_MODEL");
        let img = std::env::var("LX_IMAGE").expect("LX_IMAGE");
        assert!(crate::store::find_mmproj(&model).is_some(), "mmproj next to model");
        let a = crate::attach::load(Path::new(&img)).expect("load image");
        let mut m = Message::new(Role::User, "What is in this image? Name the shape, its color, and any text. One short paragraph.");
        m.attachments.push(a);
        let log_dir = std::env::temp_dir().join("luxon-vision-test");
        let eng = LlamaEngine::new(LlamaManager::shared(), PathBuf::from(bin), model, "gemma".into(), -1, 8192, -1, log_dir.clone());
        let mut p = Parameters::default();
        p.max_tokens = 200;
        let gen = eng.start("You are a helpful assistant.", &[m], &p);
        let mut out = String::new();
        loop {
            match gen.rx.recv_timeout(Duration::from_secs(240)) {
                Ok(GenEvent::Token(t)) => out.push_str(&t),
                Ok(GenEvent::Status(s)) => eprintln!("status: {s}"),
                Ok(GenEvent::Done { tokens, tok_per_sec }) => {
                    eprintln!("DONE {tokens} tokens @ {tok_per_sec:.1} tok/s");
                    break;
                }
                Ok(GenEvent::Error(e)) => panic!("engine error: {e}"),
                Err(e) => panic!("timeout/disconnect: {e}"),
            }
        }
        eprintln!("REPLY: {}", out.replace('\n', " | "));
        let log = std::fs::read_to_string(log_dir.join("llama-server.log")).unwrap_or_default();
        let mm_line = log.lines().find(|l| l.to_lowercase().contains("mmproj") || l.contains("clip_")).unwrap_or("");
        eprintln!("LOG: {mm_line}");
        assert!(!out.trim().is_empty());
    }

    /// Local model + built-in Calculator extension through the tool loop.
    /// LX_BIN, LX_MODEL (tool-capable, e.g. Jan-v3.5-4B).
    #[test]
    #[ignore]
    fn tools_real() {
        use crate::extensions as ext;
        let bin = std::env::var("LX_BIN").expect("LX_BIN");
        let model = std::env::var("LX_MODEL").expect("LX_MODEL");
        let enabled: std::collections::BTreeSet<String> = ["calculator".to_string()].into_iter().collect();
        let tools = ext::builtin_tool_defs(&enabled);
        struct Log(ext::ExtRouter);
        impl crate::mcp::ToolExec for Log {
            fn call(&self, name: &str, args: serde_json::Value) -> Result<crate::mcp::ToolResult, String> {
                let r = self.0.call(name, args.clone());
                eprintln!("TOOL {name} {args} -> {:?}", r.as_ref().map(|x| x.text.clone()));
                r
            }
        }
        let exec: Arc<dyn crate::mcp::ToolExec> = Arc::new(Log(ext::ExtRouter { enabled, inner: None }));
        let log_dir = std::env::temp_dir().join("luxon-tools-test");
        let eng = LlamaEngine::new(LlamaManager::shared(), PathBuf::from(bin), model, "local".into(), -1, 8192, -1, log_dir)
            .with_tools(tools, exec);
        let m = Message::new(Role::User, "Use the calculator tool to compute 48613 * 7919 - 12345, then tell me the result the tool gave.");
        let mut p = Parameters::default();
        p.max_tokens = 400;
        p.temperature = 0.0;
        let gen = eng.start("You are a helpful assistant. Use tools when asked.", &[m], &p);
        let mut out = String::new();
        loop {
            match gen.rx.recv_timeout(Duration::from_secs(240)) {
                Ok(GenEvent::Token(t)) => out.push_str(&t),
                Ok(GenEvent::Status(s)) => eprintln!("status: {s}"),
                Ok(GenEvent::Done { tokens, tok_per_sec }) => {
                    eprintln!("DONE {tokens} tokens @ {tok_per_sec:.1} tok/s");
                    break;
                }
                Ok(GenEvent::Error(e)) => panic!("engine error: {e}"),
                Err(e) => panic!("timeout/disconnect: {e}"),
            }
        }
        eprintln!("REPLY: {}", out.replace('\n', " | "));
        let want = (48613i64 * 7919 - 12345).to_string();
        assert!(out.replace(',', "").contains(&want), "expected {want}");
    }
}
