//! Extensions, Jan-style: add-ons the user turns on and off in Settings.
//!
//! Each extension is a folder `data/extensions/<id>/` with an `extension.json`:
//!
//! ```json
//! { "id": "my-tools", "name": "My tools", "version": "1.0.0",
//!   "description": "...", "author": "me",
//!   "kind": "mcp", "command": "python", "args": ["server.py"], "env": {},
//!   "instructions": "optional text appended to the system prompt" }
//! ```
//!
//! Kinds:
//! - `mcp`: a program speaking MCP over stdio. luxon starts it (working dir =
//!   the extension folder) and offers its tools to the model, like an MCP server.
//! - `prompt`: just `instructions`, appended to every system prompt.
//! - `builtin`: shipped inside luxon (Web fetch, Calculator, Date & time);
//!   their tools run in-process.
//!
//! Jan's extensions are JavaScript packages; luxon has no JS runtime, so an
//! extension is any executable (Python, Node, Go, a .exe...) speaking MCP.

use crate::mcp::{McpServerConfig, ToolExec, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

pub const MANIFEST: &str = "extension.json";

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Manifest {
    pub id: String,
    pub name: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub author: String,
    /// "mcp" | "prompt" | "builtin".
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default)]
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub instructions: String,
    /// On when first installed? (default true for user extensions).
    #[serde(default = "default_true")]
    pub enabled_by_default: bool,
}

fn default_version() -> String {
    "1.0.0".to_owned()
}
fn default_kind() -> String {
    "prompt".to_owned()
}
fn default_true() -> bool {
    true
}

#[derive(Clone, Debug)]
pub struct Extension {
    pub manifest: Manifest,
    /// Folder on disk; None for built-ins.
    pub dir: Option<PathBuf>,
}

impl Extension {
    pub fn builtin(&self) -> bool {
        self.dir.is_none()
    }
    pub fn id(&self) -> &str {
        &self.manifest.id
    }
    /// MCP server name used when connecting an `mcp` extension.
    pub fn server_name(&self) -> String {
        format!("ext-{}", self.manifest.id)
    }
    /// Stdio MCP config for `mcp` extensions, run from the extension folder.
    pub fn mcp_config(&self) -> Option<McpServerConfig> {
        if self.manifest.kind != "mcp" || self.manifest.command.trim().is_empty() {
            return None;
        }
        let dir = self.dir.as_ref()?;
        // Relative script paths resolve against the extension folder.
        let args = self
            .manifest
            .args
            .iter()
            .map(|a| {
                let p = dir.join(a);
                if !Path::new(a).is_absolute() && p.exists() {
                    p.to_string_lossy().to_string()
                } else {
                    a.clone()
                }
            })
            .collect();
        let local_cmd = dir.join(&self.manifest.command);
        let command = if local_cmd.is_file() {
            local_cmd.to_string_lossy().to_string()
        } else {
            self.manifest.command.clone()
        };
        Some(McpServerConfig {
            transport: "stdio".to_owned(),
            command,
            args,
            env: self.manifest.env.clone(),
            url: String::new(),
            active: true,
        })
    }
}

pub fn extensions_dir() -> PathBuf {
    crate::store::data_root().join("extensions")
}

/// Is this extension on? Saved choice wins, else the manifest default.
/// Built-ins start off: tools change how models answer, so it's opt-in.
pub fn is_enabled(state: &BTreeMap<String, bool>, ext: &Extension) -> bool {
    state
        .get(ext.id())
        .copied()
        .unwrap_or(!ext.builtin() && ext.manifest.enabled_by_default)
}

// ---------------------------------------------------------------------------
// Built-ins
// ---------------------------------------------------------------------------

pub const TOOL_FETCH: &str = "luxon_fetch_url";
pub const TOOL_CALC: &str = "luxon_calculate";
pub const TOOL_TIME: &str = "luxon_datetime";

fn builtin(id: &str, name: &str, desc: &str) -> Extension {
    Extension {
        manifest: Manifest {
            id: id.to_owned(),
            name: name.to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            description: desc.to_owned(),
            author: "luxon".to_owned(),
            kind: "builtin".to_owned(),
            command: String::new(),
            args: Vec::new(),
            env: BTreeMap::new(),
            instructions: String::new(),
            enabled_by_default: false,
        },
        dir: None,
    }
}

pub fn builtins() -> Vec<Extension> {
    vec![
        builtin(
            "web-fetch",
            "Web fetch",
            "Lets the model open a web page (http/https) and read its text.",
        ),
        builtin(
            "calculator",
            "Calculator",
            "Exact arithmetic for the model: + - * / ^ %, sqrt, sin, log, pi...",
        ),
        builtin(
            "datetime",
            "Date & time",
            "Tells the model today's date and the current time.",
        ),
    ]
}

/// OpenAI function-tool defs for the enabled built-ins.
pub fn builtin_tool_defs(enabled: &BTreeSet<String>) -> Vec<Value> {
    let mut out = Vec::new();
    let f = |name: &str, desc: &str, params: Value| {
        json!({ "type": "function", "function": { "name": name, "description": desc, "parameters": params } })
    };
    if enabled.contains("web-fetch") {
        out.push(f(
            TOOL_FETCH,
            "Download a web page and return its readable text.",
            json!({ "type": "object", "properties": { "url": { "type": "string", "description": "http(s) URL" } }, "required": ["url"] }),
        ));
    }
    if enabled.contains("calculator") {
        out.push(f(
            TOOL_CALC,
            "Evaluate a math expression exactly, e.g. \"(12.5*4)^2 / sqrt(16)\".",
            json!({ "type": "object", "properties": { "expression": { "type": "string" } }, "required": ["expression"] }),
        ));
    }
    if enabled.contains("datetime") {
        out.push(f(
            TOOL_TIME,
            "Get the current date and time (UTC and the user's local time).",
            json!({ "type": "object", "properties": {} }),
        ));
    }
    out
}

/// Routes built-in extension tools in-process and everything else (MCP,
/// RAG) to the wrapped executor.
pub struct ExtRouter {
    pub enabled: BTreeSet<String>,
    pub inner: Option<Arc<dyn ToolExec>>,
}

impl ToolExec for ExtRouter {
    fn call(&self, name: &str, args: Value) -> Result<ToolResult, String> {
        let ok = |text: String| Ok(ToolResult { text, is_error: false });
        let fail = |text: String| Ok(ToolResult { text, is_error: true });
        match name {
            TOOL_FETCH if self.enabled.contains("web-fetch") => {
                let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("").trim().to_owned();
                match fetch_url(&url) {
                    Ok(t) => ok(t),
                    Err(e) => fail(e),
                }
            }
            TOOL_CALC if self.enabled.contains("calculator") => {
                let e = args.get("expression").and_then(|v| v.as_str()).unwrap_or("");
                match calc(e) {
                    Ok(v) => ok(format!("{e} = {}", fmt_num(v))),
                    Err(err) => fail(err),
                }
            }
            TOOL_TIME if self.enabled.contains("datetime") => ok(now_text()),
            _ => match &self.inner {
                Some(i) => i.call(name, args),
                None => Err(format!("unknown tool {name}")),
            },
        }
    }
}

// ---- web fetch ----

pub const FETCH_MAX_CHARS: usize = 20_000;

pub fn fetch_url(url: &str) -> Result<String, String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("url must start with http:// or https://".into());
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(25)))
        .build()
        .into();
    let resp = agent
        .get(url)
        .header("User-Agent", "Mozilla/5.0 (luxon web-fetch)")
        .call()
        .map_err(|e| format!("fetch failed: {e}"))?;
    let status = resp.status().as_u16();
    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut buf = Vec::new();
    resp.into_body()
        .into_reader()
        .take(3_000_000)
        .read_to_end(&mut buf)
        .map_err(|e| format!("read failed: {e}"))?;
    let raw = String::from_utf8_lossy(&buf).to_string();
    if status >= 400 {
        return Err(format!("HTTP {status} from {url}"));
    }
    let text = if ctype.contains("html") || raw.trim_start().starts_with('<') {
        html_to_text(&raw)
    } else {
        raw
    };
    let mut out: String = text.chars().take(FETCH_MAX_CHARS).collect();
    if text.chars().count() > FETCH_MAX_CHARS {
        out.push_str("\n[... page truncated]");
    }
    Ok(format!("{url}\n\n{out}"))
}

/// Rough readable text out of HTML: drop script/style/head noise and tags,
/// keep block breaks, decode common entities, squeeze whitespace.
pub fn html_to_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len() / 3);
    let mut i = 0;
    let b = html.as_bytes();
    while i < b.len() {
        if b[i] == b'<' {
            // Skip whole blocks whose content is never readable.
            let mut skipped = false;
            for tag in ["script", "style", "noscript", "svg", "head"] {
                if lower[i + 1..].starts_with(tag) {
                    let close = format!("</{tag}");
                    if let Some(end) = lower[i..].find(&close) {
                        let after = i + end;
                        i = lower[after..].find('>').map(|g| after + g + 1).unwrap_or(b.len());
                        skipped = true;
                        break;
                    }
                }
            }
            if skipped {
                out.push('\n');
                continue;
            }
            let end = lower[i..].find('>').map(|g| i + g + 1).unwrap_or(b.len());
            let tag = &lower[i..end];
            let block = ["<p", "</p", "<br", "<div", "</div", "<li", "<h1", "<h2", "<h3", "<h4", "<tr", "</tr", "<section", "<article"];
            if block.iter().any(|t| tag.starts_with(t)) {
                out.push('\n');
            } else if tag.starts_with("<td") || tag.starts_with("<th") {
                out.push(' ');
            }
            i = end;
        } else {
            let next = html[i..].find('<').map(|n| i + n).unwrap_or(b.len());
            out.push_str(&html[i..next]);
            i = next;
        }
    }
    let decoded = out
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'");
    let mut lines: Vec<String> = Vec::new();
    for l in decoded.lines() {
        let t = l.split_whitespace().collect::<Vec<_>>().join(" ");
        if !t.is_empty() {
            lines.push(t);
        }
    }
    lines.join("\n")
}

// ---- calculator ----

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Op(char),
    LP,
    RP,
    Id(String),
}

fn tokenize(s: &str) -> Result<Vec<Tok>, String> {
    let cs: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || c == '.' {
            let st = i;
            while i < cs.len() && (cs[i].is_ascii_digit() || cs[i] == '.' || cs[i] == '_') {
                i += 1;
            }
            // exponent: 1e5, 2.5E-3
            if i < cs.len() && (cs[i] == 'e' || cs[i] == 'E') {
                let mut j = i + 1;
                if j < cs.len() && (cs[j] == '+' || cs[j] == '-') {
                    j += 1;
                }
                if j < cs.len() && cs[j].is_ascii_digit() {
                    i = j;
                    while i < cs.len() && cs[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let t: String = cs[st..i].iter().filter(|c| **c != '_').collect();
            out.push(Tok::Num(t.parse().map_err(|_| format!("bad number '{t}'"))?));
        } else if c.is_alphabetic() {
            let st = i;
            while i < cs.len() && (cs[i].is_alphanumeric() || cs[i] == '_') {
                i += 1;
            }
            out.push(Tok::Id(cs[st..i].iter().collect::<String>().to_lowercase()));
        } else if "+-*/^%".contains(c) {
            out.push(Tok::Op(c));
            i += 1;
        } else if c == '×' {
            out.push(Tok::Op('*'));
            i += 1;
        } else if c == '÷' {
            out.push(Tok::Op('/'));
            i += 1;
        } else if c == '(' {
            out.push(Tok::LP);
            i += 1;
        } else if c == ')' {
            out.push(Tok::RP);
            i += 1;
        } else {
            return Err(format!("unexpected '{c}'"));
        }
    }
    Ok(out)
}

struct P {
    t: Vec<Tok>,
    i: usize,
}

impl P {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn expr(&mut self) -> Result<f64, String> {
        let mut v = self.term()?;
        while let Some(Tok::Op(o @ ('+' | '-'))) = self.peek().cloned() {
            self.i += 1;
            let r = self.term()?;
            v = if o == '+' { v + r } else { v - r };
        }
        Ok(v)
    }
    fn term(&mut self) -> Result<f64, String> {
        let mut v = self.unary()?;
        while let Some(Tok::Op(o @ ('*' | '/' | '%'))) = self.peek().cloned() {
            self.i += 1;
            let r = self.unary()?;
            v = match o {
                '*' => v * r,
                '/' => {
                    if r == 0.0 {
                        return Err("division by zero".into());
                    }
                    v / r
                }
                _ => v % r,
            };
        }
        Ok(v)
    }
    fn unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(Tok::Op('-')) => {
                self.i += 1;
                Ok(-self.unary()?)
            }
            Some(Tok::Op('+')) => {
                self.i += 1;
                self.unary()
            }
            _ => self.power(),
        }
    }
    fn power(&mut self) -> Result<f64, String> {
        let base = self.primary()?;
        if let Some(Tok::Op('^')) = self.peek() {
            self.i += 1;
            let e = self.unary()?; // right-assoc: 2^3^2 = 2^9
            return Ok(base.powf(e));
        }
        Ok(base)
    }
    fn primary(&mut self) -> Result<f64, String> {
        match self.peek().cloned() {
            Some(Tok::Num(n)) => {
                self.i += 1;
                Ok(n)
            }
            Some(Tok::LP) => {
                self.i += 1;
                let v = self.expr()?;
                if self.peek() != Some(&Tok::RP) {
                    return Err("missing ')'".into());
                }
                self.i += 1;
                Ok(v)
            }
            Some(Tok::Id(name)) => {
                self.i += 1;
                match name.as_str() {
                    "pi" => return Ok(std::f64::consts::PI),
                    "e" => return Ok(std::f64::consts::E),
                    _ => {}
                }
                if self.peek() != Some(&Tok::LP) {
                    return Err(format!("unknown name '{name}'"));
                }
                self.i += 1;
                let x = self.expr()?;
                if self.peek() != Some(&Tok::RP) {
                    return Err("missing ')'".into());
                }
                self.i += 1;
                Ok(match name.as_str() {
                    "sqrt" => x.sqrt(),
                    "abs" => x.abs(),
                    "sin" => x.sin(),
                    "cos" => x.cos(),
                    "tan" => x.tan(),
                    "asin" => x.asin(),
                    "acos" => x.acos(),
                    "atan" => x.atan(),
                    "ln" => x.ln(),
                    "log" | "log10" => x.log10(),
                    "log2" => x.log2(),
                    "exp" => x.exp(),
                    "floor" => x.floor(),
                    "ceil" => x.ceil(),
                    "round" => x.round(),
                    _ => return Err(format!("unknown function '{name}'")),
                })
            }
            Some(t) => Err(format!("unexpected {t:?}")),
            None => Err("expression ended early".into()),
        }
    }
}

pub fn calc(expr: &str) -> Result<f64, String> {
    let t = tokenize(expr)?;
    if t.is_empty() {
        return Err("empty expression".into());
    }
    let mut p = P { t, i: 0 };
    let v = p.expr()?;
    if p.i != p.t.len() {
        return Err(format!("unexpected {:?}", p.t[p.i]));
    }
    if !v.is_finite() {
        return Err("result is not a finite number".into());
    }
    Ok(v)
}

pub fn fmt_num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{v:.10}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

// ---- date & time ----

/// (year, month, day, hour, minute, second, weekday 0=Mon) for a unix time.
pub fn civil(unix: i64) -> (i64, u32, u32, u32, u32, u32, u32) {
    let days = unix.div_euclid(86_400);
    let secs = unix.rem_euclid(86_400);
    // Howard Hinnant's days -> civil date.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    let wd = ((days + 3).rem_euclid(7)) as u32; // 1970-01-01 was a Thursday
    (y, m, d, (secs / 3600) as u32, ((secs % 3600) / 60) as u32, (secs % 60) as u32, wd)
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Local UTC offset in minutes (Windows: GetTimeZoneInformation; override
/// with env LUXON_UTC_OFFSET_MIN). Computed once.
pub fn local_offset_minutes() -> i32 {
    static OFF: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        if let Ok(v) = std::env::var("LUXON_UTC_OFFSET_MIN") {
            if let Ok(n) = v.trim().parse() {
                return n;
            }
        }
        os_offset_minutes().unwrap_or(0)
    })
}

#[cfg(windows)]
fn os_offset_minutes() -> Option<i32> {
    // GetTimeZoneInformation via kernel32; Bias is minutes *west* of UTC.
    #[repr(C)]
    struct SystemTime {
        w: [u16; 8],
    }
    #[repr(C)]
    struct Tzi {
        bias: i32,
        standard_name: [u16; 32],
        standard_date: SystemTime,
        standard_bias: i32,
        daylight_name: [u16; 32],
        daylight_date: SystemTime,
        daylight_bias: i32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetTimeZoneInformation(tzi: *mut Tzi) -> u32;
    }
    let mut tzi: Tzi = unsafe { std::mem::zeroed() };
    let r = unsafe { GetTimeZoneInformation(&mut tzi) };
    if r == u32::MAX {
        return None;
    }
    let extra = if r == 2 { tzi.daylight_bias } else { tzi.standard_bias };
    Some(-(tzi.bias + extra))
}

#[cfg(not(windows))]
fn os_offset_minutes() -> Option<i32> {
    None
}

const WD: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

fn fmt_offset(min: i32) -> String {
    let sign = if min < 0 { '-' } else { '+' };
    format!("UTC{sign}{:02}:{:02}", min.abs() / 60, min.abs() % 60)
}

pub fn now_text() -> String {
    let now = unix_now();
    let off = local_offset_minutes();
    let (y, mo, d, h, mi, s, wd) = civil(now + off as i64 * 60);
    let (uy, umo, ud, uh, umi, _, _) = civil(now);
    format!(
        "Local: {} {y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02} ({})\nUTC: {uy:04}-{umo:02}-{ud:02} {uh:02}:{umi:02}",
        WD[wd as usize],
        fmt_offset(off)
    )
}

/// Today's local date, "2026-12-31", for `{{current_date}}` in prompts.
pub fn today() -> String {
    let (y, m, d, ..) = civil(unix_now() + local_offset_minutes() as i64 * 60);
    format!("{y:04}-{m:02}-{d:02}")
}

// ---------------------------------------------------------------------------
// Disk: load / install / remove
// ---------------------------------------------------------------------------

pub fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

pub fn parse_manifest(text: &str) -> Result<Manifest, String> {
    let m: Manifest = serde_json::from_str(text).map_err(|e| format!("bad extension.json: {e}"))?;
    if !valid_id(&m.id) {
        return Err(format!("bad id '{}': use letters, digits, - or _", m.id));
    }
    if m.name.trim().is_empty() {
        return Err("name is empty".into());
    }
    match m.kind.as_str() {
        "mcp" if m.command.trim().is_empty() => Err("kind \"mcp\" needs a command".into()),
        "mcp" | "prompt" => Ok(m),
        "builtin" => Err("kind \"builtin\" is reserved for luxon".into()),
        k => Err(format!("unknown kind \"{k}\" (use \"mcp\" or \"prompt\")")),
    }
}

/// Built-ins first, then every valid folder under `root`. Broken folders
/// come back as (folder, error) so the UI can show them.
pub fn load_all(root: &Path) -> (Vec<Extension>, Vec<(String, String)>) {
    let mut exts = builtins();
    let mut errs = Vec::new();
    let Ok(rd) = std::fs::read_dir(root) else { return (exts, errs) };
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    for d in dirs {
        let folder = d.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let mf = d.join(MANIFEST);
        let text = match std::fs::read_to_string(&mf) {
            Ok(t) => t,
            Err(_) => {
                errs.push((folder, format!("no {MANIFEST}")));
                continue;
            }
        };
        match parse_manifest(&text) {
            Ok(m) if exts.iter().any(|e| e.manifest.id == m.id) => {
                errs.push((folder, format!("duplicate id '{}'", m.id)));
            }
            Ok(m) => exts.push(Extension { manifest: m, dir: Some(d) }),
            Err(e) => errs.push((folder, e)),
        }
    }
    (exts, errs)
}

fn copy_dir(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for e in std::fs::read_dir(src)?.flatten() {
        let p = e.path();
        let name = e.file_name();
        if name == ".git" {
            continue;
        }
        if p.is_dir() {
            copy_dir(&p, &dst.join(&name))?;
        } else {
            std::fs::copy(&p, dst.join(&name))?;
        }
    }
    Ok(())
}

/// Copy a folder containing `extension.json` into `root/<id>`. Replaces an
/// older copy of the same id.
pub fn install_from(src: &Path, root: &Path) -> Result<Manifest, String> {
    let text = std::fs::read_to_string(src.join(MANIFEST))
        .map_err(|_| format!("{} has no {MANIFEST}", src.display()))?;
    let m = parse_manifest(&text)?;
    if builtins().iter().any(|b| b.manifest.id == m.id) {
        return Err(format!("'{}' is a built-in id", m.id));
    }
    let dst = root.join(&m.id);
    if dst.exists() {
        let same = std::fs::canonicalize(&dst).ok() == std::fs::canonicalize(src).ok();
        if same {
            return Ok(m);
        }
        std::fs::remove_dir_all(&dst).map_err(|e| format!("can't replace old copy: {e}"))?;
    }
    copy_dir(src, &dst).map_err(|e| format!("copy failed: {e}"))?;
    Ok(m)
}

pub fn remove(ext: &Extension) -> Result<(), String> {
    match &ext.dir {
        Some(d) => std::fs::remove_dir_all(d).map_err(|e| e.to_string()),
        None => Err("built-in extensions can't be removed (turn them off instead)".into()),
    }
}

/// Write a starter prompt extension the user can edit.
pub fn create_prompt_extension(root: &Path, name: &str, instructions: &str) -> Result<Manifest, String> {
    let mut id: String = name
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    id = id.trim_matches('-').to_owned();
    while id.contains("--") {
        id = id.replace("--", "-");
    }
    if !valid_id(&id) {
        return Err("give it a name with letters or digits".into());
    }
    let m = Manifest {
        id: id.clone(),
        name: name.trim().to_owned(),
        version: "1.0.0".into(),
        description: "Custom instructions added to every chat.".into(),
        author: String::new(),
        kind: "prompt".into(),
        command: String::new(),
        args: Vec::new(),
        env: BTreeMap::new(),
        instructions: instructions.trim().to_owned(),
        enabled_by_default: true,
    };
    let dir = root.join(&id);
    if dir.exists() {
        return Err(format!("an extension called '{id}' already exists"));
    }
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(&m).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(MANIFEST), json).map_err(|e| e.to_string())?;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_parses_and_validates() {
        let m = parse_manifest(r#"{"id":"py-tools","name":"Py tools","kind":"mcp","command":"python","args":["server.py"]}"#).unwrap();
        assert_eq!(m.version, "1.0.0");
        assert!(m.enabled_by_default);
        assert!(parse_manifest(r#"{"id":"bad id","name":"x"}"#).is_err());
        assert!(parse_manifest(r#"{"id":"x","name":"x","kind":"mcp"}"#).is_err());
        assert!(parse_manifest(r#"{"id":"x","name":"x","kind":"builtin"}"#).is_err());
        let p = parse_manifest(r#"{"id":"tone","name":"Tone","instructions":"Be brief."}"#).unwrap();
        assert_eq!(p.kind, "prompt");
    }

    #[test]
    fn install_load_remove_roundtrip() {
        let base = std::env::temp_dir().join(format!("luxon-ext-{}", uuid::Uuid::new_v4().simple()));
        let src = base.join("src");
        let root = base.join("extensions");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join(MANIFEST), r#"{"id":"demo","name":"Demo","kind":"mcp","command":"python","args":["srv.py"]}"#).unwrap();
        std::fs::write(src.join("srv.py"), "print('hi')").unwrap();
        install_from(&src, &root).unwrap();
        std::fs::create_dir_all(root.join("broken")).unwrap();
        let (exts, errs) = load_all(&root);
        let demo = exts.iter().find(|e| e.id() == "demo").expect("demo loaded");
        assert_eq!(errs.len(), 1, "broken folder reported");
        let cfg = demo.mcp_config().unwrap();
        assert!(cfg.args[0].ends_with("srv.py") && Path::new(&cfg.args[0]).is_absolute());
        assert!(is_enabled(&BTreeMap::new(), demo));
        assert!(!is_enabled(&BTreeMap::new(), &builtins()[0]), "built-ins start off");
        remove(demo).unwrap();
        assert!(!root.join("demo").exists());
        let made = create_prompt_extension(&root, "Hinglish mode!", "Reply in Hinglish.").unwrap();
        assert_eq!(made.id, "hinglish-mode");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn calculator() {
        assert_eq!(calc("2+3*4").unwrap(), 14.0);
        assert_eq!(calc("(2+3)*4").unwrap(), 20.0);
        assert_eq!(calc("-2^2").unwrap(), -4.0);
        assert_eq!(calc("2^3^2").unwrap(), 512.0);
        assert_eq!(calc("10 % 4").unwrap(), 2.0);
        assert!((calc("sqrt(16) + sin(0) + pi").unwrap() - (4.0 + std::f64::consts::PI)).abs() < 1e-12);
        assert_eq!(calc("1e3 / 4").unwrap(), 250.0);
        assert!(calc("1/0").is_err());
        assert!(calc("2 +").is_err());
        assert!(calc("foo(2)").is_err());
        assert_eq!(fmt_num(250.0), "250");
        assert_eq!(fmt_num(0.1 + 0.2), "0.3");
    }

    #[test]
    fn dates() {
        assert_eq!(civil(0), (1970, 1, 1, 0, 0, 0, 3));
        // 2026-12-31 18:30:00 UTC = Thursday
        let (y, m, d, h, mi, _, wd) = civil(1_798_741_800);
        assert_eq!((y, m, d, h, mi, WD[wd as usize]), (2026, 12, 31, 18, 30, "Thursday"));
        assert_eq!(fmt_offset(330), "UTC+05:30");
        assert_eq!(today().len(), 10);
    }

    #[test]
    fn html_strip() {
        let t = html_to_text("<html><head><title>x</title><style>p{}</style></head><body><h1>Hi &amp; bye</h1><script>var a=1;</script><p>one<br>two</p></body></html>");
        assert_eq!(t, "Hi & bye\none\ntwo");
    }

    #[test]
    fn router_handles_builtins_then_falls_through() {
        let enabled: BTreeSet<String> = ["calculator", "datetime"].iter().map(|s| s.to_string()).collect();
        let r = ExtRouter { enabled, inner: None };
        let out = r.call(TOOL_CALC, json!({"expression": "6*7"})).unwrap();
        assert_eq!(out.text, "6*7 = 42");
        assert!(r.call(TOOL_TIME, json!({})).unwrap().text.contains("Local:"));
        // Disabled built-in / unknown tool goes to inner (none here) -> error.
        assert!(r.call(TOOL_FETCH, json!({"url": "https://x"})).is_err());
        assert_eq!(builtin_tool_defs(&r.enabled).len(), 2);
    }

    /// Runs the shipped example (examples/extensions/quick-notes) as a real
    /// MCP extension: install -> load -> connect -> tools/list -> tools/call.
    /// Needs `python` on PATH.
    #[test]
    #[ignore]
    fn example_mcp_extension_real() {
        let base = std::env::temp_dir().join(format!("luxon-ext-real-{}", uuid::Uuid::new_v4().simple()));
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/extensions/quick-notes");
        install_from(&src, &base).unwrap();
        let (exts, errs) = load_all(&base);
        assert!(errs.is_empty(), "{errs:?}");
        let e = exts.iter().find(|e| e.id() == "quick-notes").unwrap();
        let mcp = crate::mcp::McpManager::new();
        let n = mcp.connect(&e.server_name(), &e.mcp_config().unwrap()).expect("connect");
        assert_eq!(n, 2);
        let wire: Vec<String> = mcp.all_tools().iter().map(|t| t.wire_name.clone()).collect();
        eprintln!("tools: {wire:?}");
        let save = wire.iter().find(|w| w.ends_with("save_note")).unwrap();
        let list = wire.iter().find(|w| w.ends_with("list_notes")).unwrap();
        assert_eq!(mcp.call(save, json!({"text": "buy servo horns"})).unwrap().text, "Saved.");
        let got = mcp.call(list, json!({})).unwrap().text;
        eprintln!("notes: {got}");
        assert!(got.contains("buy servo horns"));
        mcp.disconnect_all();
        let _ = std::fs::remove_dir_all(&base);
    }
}
