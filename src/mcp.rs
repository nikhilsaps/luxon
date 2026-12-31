//! MCP (Model Context Protocol) client. Spawns configured servers over the
//! stdio transport, speaks newline-delimited JSON-RPC 2.0, and exposes their
//! tools to the chat for tool calling. Config is Jan-compatible
//! (`mcp_config.json`: `mcpServers` + `mcpSettings`).

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Config (Jan-compatible mcp_config.json)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct McpServerConfig {
    /// "stdio" (default), "http", or "sse".
    #[serde(rename = "type", default = "default_transport")]
    pub transport: String,
    #[serde(default)]
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub active: bool,
}

fn default_transport() -> String {
    "stdio".to_string()
}

/// Build an OpenAI-safe tool name (`^[A-Za-z0-9_-]{1,64}$`) from server + tool.
fn wire_name(server: &str, tool: &str) -> String {
    let san = |x: &str| -> String {
        x.chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect()
    };
    let mut w = format!("{}__{}", san(server), san(tool));
    if w.len() > 64 {
        w.truncate(64);
    }
    w
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            transport: default_transport(),
            command: String::new(),
            args: Vec::new(),
            env: BTreeMap::new(),
            url: String::new(),
            active: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct McpSettings {
    #[serde(default = "default_timeout")]
    pub tool_call_timeout_seconds: u64,
}

fn default_timeout() -> u64 {
    30
}

impl Default for McpSettings {
    fn default() -> Self {
        Self { tool_call_timeout_seconds: default_timeout() }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct McpConfig {
    #[serde(rename = "mcpServers", default)]
    pub mcp_servers: BTreeMap<String, McpServerConfig>,
    #[serde(rename = "mcpSettings", default)]
    pub mcp_settings: McpSettings,
}

// ---------------------------------------------------------------------------
// Tool model
// ---------------------------------------------------------------------------

/// A tool discovered on a server. `wire_name` is what we show the model
/// (`server.tool`), kept unique across servers; `name` is the raw MCP name.
#[derive(Clone, Debug)]
pub struct McpTool {
    pub server: String,
    pub name: String,
    pub wire_name: String,
    pub description: String,
    pub input_schema: Value,
}

impl McpTool {
    /// OpenAI function-tool JSON for the `tools` request field.
    pub fn to_openai(&self) -> Value {
        let params = if self.input_schema.is_object() {
            self.input_schema.clone()
        } else {
            json!({ "type": "object", "properties": {} })
        };
        json!({
            "type": "function",
            "function": {
                "name": self.wire_name,
                "description": self.description,
                "parameters": params,
            }
        })
    }
}

/// Result of a tool call, flattened to text (MCP content blocks joined).
#[derive(Clone, Debug)]
pub struct ToolResult {
    pub text: String,
    pub is_error: bool,
}

/// Anything that can execute a tool call by wire name. The chat tool-loop
/// talks only to this, so MCP servers and RAG internal tools route uniformly.
pub trait ToolExec: Send + Sync {
    fn call(&self, name: &str, args: Value) -> Result<ToolResult, String>;
}

// ---------------------------------------------------------------------------
// stdio JSON-RPC client for one server
// ---------------------------------------------------------------------------

struct StdioClient {
    child: Child,
    stdin: ChildStdin,
    reader: BufReader<ChildStdout>,
    next_id: AtomicI64,
    timeout: Duration,
}

impl StdioClient {
    fn spawn(cfg: &McpServerConfig, timeout: Duration) -> Result<Self, String> {
        if cfg.command.trim().is_empty() {
            return Err("no command configured".into());
        }
        // On Windows, npx/uvx are .cmd shims; run through cmd /c so PATH shims resolve.
        let mut cmd = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.arg("/c").arg(&cfg.command).args(&cfg.args);
            c
        } else {
            let mut c = Command::new(&cfg.command);
            c.args(&cfg.args);
            c
        };
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        crate::sys::no_window(&mut cmd);
        let mut child = cmd.spawn().map_err(|e| format!("spawn failed: {e}"))?;
        // Dies with luxon, even on a force-kill.
        crate::sys::adopt(&child);
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let stdout = child.stdout.take().ok_or("no stdout")?;
        Ok(Self {
            child,
            stdin,
            reader: BufReader::new(stdout),
            next_id: AtomicI64::new(1),
            timeout,
        })
    }

    fn send(&mut self, msg: &Value) -> Result<(), String> {
        let line = serde_json::to_string(msg).map_err(|e| e.to_string())?;
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.write_all(b"\n"))
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("write failed: {e}"))
    }

    /// Send a request and read lines until the response with matching id
    /// arrives (skipping notifications/logs). Honors the call timeout.
    fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))?;
        let deadline = Instant::now() + self.timeout;
        loop {
            if Instant::now() > deadline {
                return Err(format!("timeout waiting for '{method}'"));
            }
            let mut line = String::new();
            let n = self
                .reader
                .read_line(&mut line)
                .map_err(|e| format!("read failed: {e}"))?;
            if n == 0 {
                return Err("server closed the connection".into());
            }
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let v: Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => continue, // non-JSON log line
            };
            if v.get("id").and_then(Value::as_i64) == Some(id) {
                if let Some(err) = v.get("error") {
                    return Err(err["message"].as_str().unwrap_or("rpc error").to_string());
                }
                return Ok(v.get("result").cloned().unwrap_or(Value::Null));
            }
            // otherwise a notification or another id: ignore and keep reading
        }
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        self.send(&json!({ "jsonrpc": "2.0", "method": method, "params": params }))
    }

    fn initialize(&mut self) -> Result<(), String> {
        self.request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "luxon", "version": "0.1.0" },
            }),
        )?;
        self.notify("notifications/initialized", json!({}))?;
        Ok(())
    }

    fn list_tools(&mut self) -> Result<Vec<(String, String, Value)>, String> {
        let res = self.request("tools/list", json!({}))?;
        let mut out = Vec::new();
        if let Some(arr) = res["tools"].as_array() {
            for t in arr {
                let name = t["name"].as_str().unwrap_or_default().to_string();
                let desc = t["description"].as_str().unwrap_or_default().to_string();
                let schema = t["inputSchema"].clone();
                if !name.is_empty() {
                    out.push((name, desc, schema));
                }
            }
        }
        Ok(out)
    }

    fn call_tool(&mut self, name: &str, args: Value) -> Result<ToolResult, String> {
        let res = self.request("tools/call", json!({ "name": name, "arguments": args }))?;
        let is_error = res["isError"].as_bool().unwrap_or(false);
        let mut text = String::new();
        if let Some(arr) = res["content"].as_array() {
            for block in arr {
                if let Some(t) = block["text"].as_str() {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(t);
                }
            }
        }
        if text.is_empty() {
            text = res.to_string();
        }
        Ok(ToolResult { text, is_error })
    }
}

impl Drop for StdioClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// Manager: connects servers, aggregates tools, routes calls
// ---------------------------------------------------------------------------

struct Connection {
    client: StdioClient,
    tools: Vec<McpTool>,
}

/// Shared, thread-safe MCP manager. Connections live behind a Mutex so the
/// generation thread can call tools while the UI reads the tool list.
#[derive(Clone, Default)]
pub struct McpManager {
    inner: Arc<Mutex<BTreeMap<String, Connection>>>,
    timeout: Arc<Mutex<Duration>>,
}

impl McpManager {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(BTreeMap::new())),
            timeout: Arc::new(Mutex::new(Duration::from_secs(30))),
        }
    }

    pub fn set_timeout(&self, secs: u64) {
        *self.timeout.lock().unwrap() = Duration::from_secs(secs.max(1));
    }

    /// Connect one server (stdio only for now) and discover its tools.
    pub fn connect(&self, name: &str, cfg: &McpServerConfig) -> Result<usize, String> {
        if cfg.transport != "stdio" {
            return Err(format!("transport '{}' not supported yet", cfg.transport));
        }
        let timeout = *self.timeout.lock().unwrap();
        let mut client = StdioClient::spawn(cfg, timeout)?;
        client.initialize()?;
        let raw = client.list_tools()?;
        let tools: Vec<McpTool> = raw
            .into_iter()
            .map(|(tname, desc, schema)| McpTool {
                server: name.to_string(),
                wire_name: wire_name(name, &tname),
                name: tname,
                description: desc,
                input_schema: schema,
            })
            .collect();
        let count = tools.len();
        self.inner
            .lock()
            .unwrap()
            .insert(name.to_string(), Connection { client, tools });
        Ok(count)
    }

    pub fn disconnect(&self, name: &str) {
        self.inner.lock().unwrap().remove(name);
    }

    pub fn disconnect_all(&self) {
        self.inner.lock().unwrap().clear();
    }

    pub fn is_connected(&self, name: &str) -> bool {
        self.inner.lock().unwrap().contains_key(name)
    }

    /// All tools across connected servers.
    pub fn all_tools(&self) -> Vec<McpTool> {
        self.inner
            .lock()
            .unwrap()
            .values()
            .flat_map(|c| c.tools.clone())
            .collect()
    }

    pub fn connected_servers(&self) -> Vec<(String, usize)> {
        self.inner
            .lock()
            .unwrap()
            .iter()
            .map(|(n, c)| (n.clone(), c.tools.len()))
            .collect()
    }

    /// Call a tool by its wire name. Looks the wire name up across connected
    /// servers to recover the owning server + raw tool name.
    pub fn call(&self, wire_name: &str, args: Value) -> Result<ToolResult, String> {
        let mut guard = self.inner.lock().unwrap();
        for conn in guard.values_mut() {
            if let Some(t) = conn.tools.iter().find(|t| t.wire_name == wire_name) {
                let raw = t.name.clone();
                return conn.client.call_tool(&raw, args);
            }
        }
        Err(format!("tool '{wire_name}' not found on any connected server"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Live test: spawn the reference MCP "everything" server over npx and
    /// confirm the handshake + tools/list + a tools/call round-trip.
    /// Ignored by default (needs npx + network). Run explicitly:
    ///   cargo test --release mcp_everything_roundtrip -- --ignored --nocapture
    #[test]
    #[ignore]
    fn mcp_everything_roundtrip() {
        let mgr = McpManager::new();
        mgr.set_timeout(120);
        let cfg = McpServerConfig {
            transport: "stdio".into(),
            command: "npx".into(),
            args: vec!["-y".into(), "@modelcontextprotocol/server-everything".into()],
            ..Default::default()
        };
        let n = mgr.connect("everything", &cfg).expect("connect");
        println!("discovered {n} tools");
        let tools = mgr.all_tools();
        for t in &tools {
            println!("  {} :: {}", t.wire_name, t.description);
        }
        assert!(n > 0, "expected at least one tool");
        assert!(tools.iter().any(|t| t.name == "echo"), "echo tool present");

        let res = mgr
            .call("everything.echo", serde_json::json!({ "message": "luxon-mcp-ok" }))
            .expect("call echo");
        println!("echo result: {}", res.text);
        assert!(res.text.contains("luxon-mcp-ok"));
        mgr.disconnect_all();
    }
}
