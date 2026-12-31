//! The luxon application: a Jan-shaped shell with a thread sidebar, a chat
//! view with streaming replies + a model picker, and a tabbed settings page
//! (incl. remote providers). Engine-agnostic: talks only to the Engine trait
//! and drains a channel of GenEvents.

use eframe::egui;

use std::sync::{Arc, Mutex};

use crate::engine::llamacpp::{LlamaEngine, LlamaManager};
use crate::engine::openai_http::OpenAiHttp;
use crate::engine::{Engine, GenEvent, Generation, MockEngine};
use crate::model::{AttachKind, Assistant, Attachment, Message, Role, Settings, ThemeMode, Thread};
use crate::extensions::{self as ext, Extension};
use std::sync::mpsc::Receiver;

use crate::hub::{self, DownloadJob, HubFile, HubModel};
use crate::providers::Provider;
use crate::theme as th;
use crate::engine::EngineConfig;
use crate::server::LocalServer;
use crate::store::{self, LocalModel};

#[derive(PartialEq, Eq, Clone, Copy)]
enum View {
    Chat,
    Hub,
    Settings,
}

/// Messages from background Hub fetches (search / file listing).
enum HubMsg {
    Models(Vec<HubModel>),
    Files(String, Vec<HubFile>),
    Err(String),
}

/// A deferred per-message action (collected during rendering, applied after).
enum MsgAction {
    Edit(usize),
    Delete(usize),
    Branch(usize),
    Regen,
}

/// A summary generation that folds older messages (`upto` exclusive).
struct Compaction {
    gen: Generation,
    upto: usize,
    text: String,
    /// Send the pending user turn once the summary is in.
    then_generate: bool,
}

/// One entry in the Ctrl+K palette.
#[derive(Clone)]
enum PaletteItem {
    Thread(String),
    Model(String, String),
    NewChat,
    Settings,
    Hub,
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum SettingsTab {
    Prompts,
    General,
    Appearance,
    Assistant,
    Parameters,
    Models,
    Engine,
    Server,
    Tools,
    Logs,
    About,
    Extensions,
    /// One remote provider's page (which one: `prov_sel`).
    Provider,
}

/// Results of background provider calls (GET /models).
enum ProvMsg {
    Test(String, Result<Vec<String>, String>),
    Fetch(String, Result<Vec<String>, String>),
}

pub struct LuxonApp {
    settings: Settings,
    assistants: Vec<Assistant>,
    active_asst: usize,
    providers: Vec<Provider>,
    threads: Vec<Thread>,
    active: Option<String>,
    messages: Vec<Message>,
    input: String,
    view: View,
    tab: SettingsTab,
    theme_applied: bool,
    /// An in-flight generation; its tokens stream into the last message.
    generating: Option<Generation>,
    gen_error: Option<String>,
    /// Transient status for the pending bubble (e.g. "loading model...").
    gen_status: Option<String>,
    /// Managed llama.cpp subprocess (shared with LlamaEngine).
    llama: Arc<Mutex<LlamaManager>>,
    /// Discovered local GGUF models.
    local_models: Vec<LocalModel>,
    // ---- Hub state ----
    hub_query: String,
    hub_models: Vec<HubModel>,
    hub_selected: Option<String>,
    hub_files: Vec<HubFile>,
    hub_status: String,
    hub_rx: Option<Receiver<HubMsg>>,
    downloads: Vec<DownloadJob>,
    // ---- Local server ----
    server: LocalServer,
    server_cfg: Arc<Mutex<EngineConfig>>,
    server_port: String,
    // ---- MCP ----
    mcp: crate::mcp::McpManager,
    mcp_config: crate::mcp::McpConfig,
    /// Enable tool calling in chat (send tools + run the loop).
    mcp_enabled: bool,
    /// Last connect/disconnect status per server, for the Tools tab.
    mcp_status: std::collections::BTreeMap<String, String>,
    /// Draft fields for adding a new server in the Tools tab.
    mcp_new_name: String,
    mcp_new_command: String,
    mcp_new_args: String,
    // ---- RAG ----
    /// Enable retrieval tools (needs an embedding model configured).
    rag_enabled: bool,
    /// Vector index for the active thread.
    rag_index: crate::rag::ThreadIndex,
    /// Draft path for attaching a document.
    rag_attach_path: String,
    /// Last ingest/retrieval status for the UI.
    rag_status: Option<String>,
    // ---- UI chrome ----
    sidebar_open: bool,
    search_open: bool,
    focus_search: bool,
    thread_filter: String,
    picker_filter: String,
    show_attach: bool,
    /// Frame time (seconds), for toasts.
    now: f64,
    toast: Option<(String, f64)>,
    // ---- Provider settings ----
    prov_sel: Option<String>,
    prov_show_key: bool,
    prov_advanced: bool,
    prov_adding: bool,
    prov_new_model: String,
    prov_model_filter: String,
    prov_confirm_delete: bool,
    prov_busy: std::collections::BTreeSet<String>,
    prov_status: std::collections::BTreeMap<String, (bool, String)>,
    prov_tx: std::sync::mpsc::Sender<ProvMsg>,
    prov_rx: Receiver<ProvMsg>,
    // ---- Add-provider dialog ----
    add_open: bool,
    add_name: String,
    add_url: String,
    add_key: String,
    add_type: String,
    add_key_url: String,
    // ---- Attachments (images / files on the next message) ----
    pending: Vec<Attachment>,
    attach_err: Option<String>,
    // ---- Extensions ----
    extensions: Vec<Extension>,
    ext_errors: Vec<(String, String)>,
    ext_status: Option<(bool, String)>,
    ext_new_open: bool,
    ext_new_name: String,
    ext_new_text: String,
    ext_confirm_remove: Option<String>,
    // ---- Downloads ----
    /// Leftover `.part` files: (repo, file, bytes) -> "Resume".
    partials: Vec<(String, String, u64)>,
    /// Also fetch the repo's vision projector with a model.
    hub_with_mmproj: bool,
    // ---- M9 ----
    /// When the current reply started (for "Thought for Ns").
    gen_started: Option<std::time::Instant>,
    /// Raw streamed text of the current reply (inline <think> parsing).
    gen_raw: String,
    /// Prompt tokens reported by the server for the current reply.
    gen_prompt_tokens: Option<u32>,
    compaction: Option<Compaction>,
    show_compacted: bool,
    /// Cached GGUF header for the selected local model.
    gguf_cache: std::collections::BTreeMap<String, Option<crate::gguf::GgufInfo>>,
    gpu: Arc<Mutex<Option<crate::sys::Gpu>>>,
    runtime_job: Option<Arc<crate::runtime::Job>>,
    runtime_variant: crate::runtime::Variant,
    update: Arc<Mutex<Option<(String, String)>>>,
    desktop: Option<crate::quick::Desktop>,
    hwnd: Option<isize>,
    /// Full-text search cache: thread id -> lowercase text of all messages.
    search_cache: Option<Vec<(String, String)>>,
    palette_open: bool,
    palette_query: String,
    palette_sel: usize,
    prompts: Vec<crate::prompts::Prompt>,
    prompt_new_name: String,
    prompt_new_text: String,
    fermion_child: Option<std::process::Child>,
    update_dismissed: bool,
    update_checking: bool,
}

impl LuxonApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let settings = store::load_settings();
        crate::theme::install_fonts(&cc.egui_ctx);
        // file:// image loader for attachment thumbnails.
        egui_extras::install_image_loaders(&cc.egui_ctx);
        // Style before the first frame, so its root Ui already has our text styles.
        crate::theme::apply(&cc.egui_ctx, settings.theme);
        let assistants = store::load_assistants();
        let providers = store::load_providers();
        let threads = store::list_threads();
        let active = threads.first().map(|t| t.id.clone());
        let messages = active
            .as_ref()
            .map(|id| store::load_messages(id))
            .unwrap_or_default();
        let local_models =
            store::scan_models(&store::models_dir(&settings.models_dir));
        let (prov_tx, prov_rx) = std::sync::mpsc::channel();
        let hwnd = crate::quick::hwnd_of(cc);
        let mut app = Self {
            settings,
            assistants,
            active_asst: 0,
            providers,
            threads,
            active,
            messages,
            input: String::new(),
            view: View::Chat,
            tab: SettingsTab::General,
            theme_applied: false,
            generating: None,
            gen_error: None,
            gen_status: None,
            llama: LlamaManager::shared(),
            local_models,
            hub_query: String::new(),
            hub_models: Vec::new(),
            hub_selected: None,
            hub_files: Vec::new(),
            hub_status: String::new(),
            hub_rx: None,
            downloads: Vec::new(),
            server: LocalServer::new(),
            server_cfg: Arc::new(Mutex::new(EngineConfig {
                provider: String::new(),
                model: String::new(),
                llama_bin: store::llama_bin(""),
                gpu_layers: -1,
                ctx_size: 8192,
                kv_cache: "f16".to_owned(),
                threads: -1,
                log_dir: store::log_dir(),
                providers: Vec::new(),
                tools: Vec::new(),
                tool_exec: None,
                local_engine: crate::model::LocalEngine::default(),
            })),
            server_port: "1337".to_owned(),
            mcp: crate::mcp::McpManager::new(),
            mcp_config: store::load_mcp_config(),
            mcp_enabled: true,
            mcp_status: std::collections::BTreeMap::new(),
            mcp_new_name: String::new(),
            mcp_new_command: String::new(),
            mcp_new_args: String::new(),
            rag_enabled: false,
            rag_index: crate::rag::ThreadIndex::default(),
            rag_attach_path: String::new(),
            rag_status: None,
            sidebar_open: true,
            search_open: false,
            focus_search: false,
            thread_filter: String::new(),
            picker_filter: String::new(),
            show_attach: false,
            now: 0.0,
            toast: None,
            prov_sel: None,
            prov_show_key: false,
            prov_advanced: false,
            prov_adding: false,
            prov_new_model: String::new(),
            prov_model_filter: String::new(),
            prov_confirm_delete: false,
            prov_busy: std::collections::BTreeSet::new(),
            prov_status: std::collections::BTreeMap::new(),
            prov_tx,
            prov_rx,
            add_open: false,
            add_name: String::new(),
            add_url: String::new(),
            add_key: String::new(),
            add_type: "openai".to_owned(),
            add_key_url: String::new(),
            pending: Vec::new(),
            attach_err: None,
            extensions: Vec::new(),
            ext_errors: Vec::new(),
            ext_status: None,
            ext_new_open: false,
            ext_new_name: String::new(),
            ext_new_text: String::new(),
            ext_confirm_remove: None,
            partials: Vec::new(),
            hub_with_mmproj: true,
            gen_started: None,
            gen_raw: String::new(),
            gen_prompt_tokens: None,
            compaction: None,
            show_compacted: false,
            gguf_cache: Default::default(),
            gpu: Arc::new(Mutex::new(None)),
            runtime_job: None,
            runtime_variant: crate::runtime::Variant::Cpu,
            update: Arc::new(Mutex::new(None)),
            desktop: None,
            hwnd,
            search_cache: None,
            palette_open: false,
            palette_query: String::new(),
            palette_sel: 0,
            prompts: crate::prompts::load(),
            prompt_new_name: String::new(),
            prompt_new_text: String::new(),
            fermion_child: None,
            update_dismissed: false,
            update_checking: false,
        };
        // Background probes: GPU (badges, runtime pick) and update check.
        {
            let gpu = app.gpu.clone();
            let ctx = cc.egui_ctx.clone();
            std::thread::spawn(move || {
                let g = crate::sys::nvidia_gpu();
                if let Ok(mut s) = gpu.lock() {
                    *s = g;
                }
                ctx.request_repaint();
            });
        }
        if app.settings.check_updates {
            let up = app.update.clone();
            let ctx = cc.egui_ctx.clone();
            std::thread::spawn(move || {
                let r = crate::runtime::check_update();
                if let Ok(mut s) = up.lock() {
                    *s = r;
                }
                ctx.request_repaint();
            });
        }
        app.runtime_variant = if cfg!(windows) && std::path::Path::new("C:\\Windows\\System32\\nvidia-smi.exe").exists() {
            crate::runtime::Variant::Cuda
        } else {
            crate::runtime::Variant::Cpu
        };
        if app.settings.fermion_cmd.is_empty() && std::path::Path::new("C:\\fermion\\fermion.bat").exists() {
            app.settings.fermion_cmd = "C:\\fermion\\fermion.bat serve neutrino-2".to_owned();
        }
        if app.settings.quick_hotkey || app.settings.tray_icon {
            app.desktop = Some(crate::quick::setup(
                cc.egui_ctx.clone(),
                hwnd,
                app.settings.quick_hotkey,
                app.settings.tray_icon,
            ));
        }
        app.reload_extensions();
        app.refresh_partials();
        app.rag_enabled = !app.settings.embed_provider.is_empty()
            && !app.settings.embed_model.is_empty();
        app.show_attach = app.rag_enabled;
        app.reload_rag_index();
        app.mcp.set_timeout(app.mcp_config.mcp_settings.tool_call_timeout_seconds);
        // Connect servers marked active in mcp_config.json.
        app.connect_active_mcp();
        // Optional autostart for headless testing: LUXON_SERVER_PORT=1337.
        if let Ok(pv) = std::env::var("LUXON_SERVER_PORT") {
            if let Ok(port) = pv.trim().parse::<u16>() {
                app.server_port = port.to_string();
                if let Ok(mut c) = app.server_cfg.lock() {
                    *c = app.engine_config();
                }
                let _ = app.server.start(port, app.server_cfg.clone(), app.llama.clone());
            }
        }
        app
    }

    /// Snapshot everything needed to build an engine from current state.
    fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            provider: self.settings.selected_provider.clone(),
            model: self.settings.selected_model.clone(),
            llama_bin: store::llama_bin(&self.settings.llama_bin),
            gpu_layers: self.settings.gpu_layers,
            ctx_size: self.settings.ctx_size,
            kv_cache: self.settings.kv_cache.clone(),
            threads: self.settings.threads,
            log_dir: store::log_dir(),
            providers: self.providers.clone(),
            tools: {
                let mut t: Vec<serde_json::Value> = Vec::new();
                if self.mcp_enabled {
                    t.extend(self.mcp.all_tools().iter().map(|x| x.to_openai()));
                    t.extend(ext::builtin_tool_defs(&self.enabled_builtins()));
                }
                let rag = self.rag_state();
                if rag.is_some() && !self.rag_index.files.is_empty() {
                    t.extend(crate::rag::tool_defs(crate::rag::DEFAULT_TOP_K.max(10)));
                }
                t
            },
            tool_exec: {
                let rag = self.rag_state();
                let rag_active = rag.is_some() && !self.rag_index.files.is_empty();
                let inner = if self.mcp_enabled || rag_active {
                    Some(crate::rag::make_router(
                        self.mcp.clone(),
                        if rag_active { rag } else { None },
                        self.rag_index.clone(),
                    ))
                } else {
                    None
                };
                let builtins = if self.mcp_enabled { self.enabled_builtins() } else { Default::default() };
                if builtins.is_empty() {
                    inner
                } else {
                    Some(Arc::new(ext::ExtRouter { enabled: builtins, inner }) as Arc<dyn crate::mcp::ToolExec>)
                }
            },
            local_engine: if self.settings.selected_provider == "local" {
                self.settings
                    .model_engines
                    .get(&self.settings.selected_model)
                    .copied()
                    .unwrap_or(self.settings.default_local_engine)
            } else {
                crate::model::LocalEngine::default()
            },
        }
    }

    /// Connect every server whose config has `active: true`.
    fn connect_active_mcp(&mut self) {
        let servers: Vec<(String, crate::mcp::McpServerConfig)> = self
            .mcp_config
            .mcp_servers
            .iter()
            .filter(|(_, c)| c.active)
            .map(|(n, c)| (n.clone(), c.clone()))
            .collect();
        for (name, cfg) in servers {
            match self.mcp.connect(&name, &cfg) {
                Ok(n) => {
                    self.mcp_status.insert(name, format!("connected ({n} tools)"));
                }
                Err(e) => {
                    self.mcp_status.insert(name, format!("error: {e}"));
                }
            }
        }
    }

    // ---- extensions ----

    fn reload_extensions(&mut self) {
        let root = ext::extensions_dir();
        let _ = std::fs::create_dir_all(&root);
        let (exts, errs) = ext::load_all(&root);
        self.extensions = exts;
        self.ext_errors = errs;
        // Start enabled MCP-kind extensions that aren't running yet.
        let todo: Vec<(String, crate::mcp::McpServerConfig)> = self
            .extensions
            .iter()
            .filter(|e| ext::is_enabled(&self.settings.extensions, e))
            .filter_map(|e| e.mcp_config().map(|c| (e.server_name(), c)))
            .filter(|(n, _)| !self.mcp.is_connected(n))
            .collect();
        for (name, cfg) in todo {
            let st = match self.mcp.connect(&name, &cfg) {
                Ok(n) => format!("connected ({n} tools)"),
                Err(e) => format!("error: {e}"),
            };
            self.mcp_status.insert(name, st);
        }
    }

    fn ext_enabled(&self, e: &Extension) -> bool {
        ext::is_enabled(&self.settings.extensions, e)
    }

    /// Ids of enabled built-in extensions (their tools run in-process).
    fn enabled_builtins(&self) -> std::collections::BTreeSet<String> {
        self.extensions
            .iter()
            .filter(|e| e.builtin() && self.ext_enabled(e))
            .map(|e| e.id().to_owned())
            .collect()
    }

    fn set_ext_enabled(&mut self, id: &str, on: bool) {
        self.settings.extensions.insert(id.to_owned(), on);
        store::save_settings(&self.settings);
        if let Some(e) = self.extensions.iter().find(|e| e.id() == id).cloned() {
            if let Some(cfg) = e.mcp_config() {
                let name = e.server_name();
                if on {
                    let st = match self.mcp.connect(&name, &cfg) {
                        Ok(n) => format!("connected ({n} tools)"),
                        Err(err) => format!("error: {err}"),
                    };
                    self.mcp_status.insert(name, st);
                } else {
                    self.mcp.disconnect(&name);
                    self.mcp_status.remove(&name);
                }
            }
        }
    }

    /// System-prompt additions from enabled extensions.
    fn ext_instructions(&self) -> String {
        self.extensions
            .iter()
            .filter(|e| self.ext_enabled(e) && !e.manifest.instructions.trim().is_empty())
            .map(|e| e.manifest.instructions.trim().to_owned())
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    fn refresh_partials(&mut self) {
        let dir = store::models_dir(&self.settings.models_dir);
        let active: Vec<String> = self.downloads.iter().filter(|d| !d.is_done()).map(|d| d.filename.clone()).collect();
        self.partials = hub::partial_downloads(&dir)
            .into_iter()
            .filter(|(_, f, _)| !active.contains(f))
            .collect();
    }

    fn refresh_local_models(&mut self) {
        self.local_models =
            store::scan_models(&store::models_dir(&self.settings.models_dir));
    }

    fn apply_theme(&self, ctx: &egui::Context) {
        crate::theme::apply(ctx, self.settings.theme);
    }

    /// Build the engine for the currently selected provider+model, or the mock
    /// engine when nothing usable is selected.
    fn current_engine(&self) -> Box<dyn Engine> {
        self.engine_config().build(self.llama.clone())
    }

    fn engine_label(&self) -> String {
        self.engine_config().label()
    }

    /// Load the vector index for the active thread (empty if none / no file).
    fn reload_rag_index(&mut self) {
        self.rag_index = match &self.active {
            Some(id) => store::load_rag_index(id),
            None => crate::rag::ThreadIndex::default(),
        };
    }

    /// Embedding endpoint derived from the configured embed provider.
    fn embed_config(&self) -> crate::rag::EmbedConfig {
        let p = self
            .providers
            .iter()
            .find(|p| p.id == self.settings.embed_provider);
        match p {
            Some(p) => crate::rag::EmbedConfig {
                base_url: p.base_url.clone(),
                api_key: p.api_key.clone(),
                model: self.settings.embed_model.clone(),
            },
            None => crate::rag::EmbedConfig::default(),
        }
    }

    /// RagState for the tool router, if RAG is on and embeddings are ready.
    fn rag_state(&self) -> Option<crate::rag::RagState> {
        if !self.rag_enabled {
            return None;
        }
        let cfg = self.embed_config();
        if !cfg.is_ready() {
            return None;
        }
        Some(crate::rag::RagState::new(cfg))
    }

    fn select_thread(&mut self, id: &str) {
        self.active = Some(id.to_owned());
        self.messages = store::load_messages(id);
        self.reload_rag_index();
        if let Some(aid) = self
            .threads
            .iter()
            .find(|t| t.id == id)
            .map(|t| t.assistant_id.clone())
        {
            if let Some(i) = self.assistants.iter().position(|a| a.id == aid) {
                self.active_asst = i;
            }
        }
        self.view = View::Chat;
    }

    fn new_thread(&mut self) {
        self.active = None;
        self.messages.clear();
        self.input.clear();
        self.rag_index = crate::rag::ThreadIndex::default();
        self.view = View::Chat;
    }

    fn delete_thread(&mut self, id: &str) {
        store::delete_thread(id);
        self.threads.retain(|t| t.id != id);
        if self.active.as_deref() == Some(id) {
            self.active = self.threads.first().map(|t| t.id.clone());
            self.messages = self
                .active
                .as_ref()
                .map(|i| store::load_messages(i))
                .unwrap_or_default();
            self.reload_rag_index();
        }
    }

    fn persist_active(&mut self) {
        if let Some(id) = self.active.clone() {
            store::save_messages(&id, &self.messages);
            if let Some(t) = self.threads.iter_mut().find(|t| t.id == id) {
                t.updated = crate::model::now_ms();
                store::save_thread(t);
            }
            self.threads.sort_by(|a, b| b.updated.cmp(&a.updated));
        }
    }

    fn submit(&mut self) {
        if self.generating.is_some() || self.compaction.is_some() {
            return;
        }
        // `/name rest` expands a saved prompt.
        if let Some(x) = crate::prompts::expand(&self.prompts, &self.input) {
            self.input = x;
        }
        let text = self.input.trim().to_owned();
        if text.is_empty() && self.pending.is_empty() {
            return;
        }
        self.input.clear();
        let attachments = std::mem::take(&mut self.pending);
        self.attach_err = None;

        // Create a thread on first message.
        if self.active.is_none() {
            let title: String = if text.is_empty() {
                attachments.first().map(|a| a.name.clone()).unwrap_or_default()
            } else {
                text.chars().take(40).collect()
            };
            let mut t = Thread::new(title, self.engine_label());
            let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
            t.assistant_id = self.assistants[idx].id.clone();
            let id = t.id.clone();
            store::save_thread(&t);
            self.threads.insert(0, t);
            self.active = Some(id);
            self.messages.clear();
        }

        let mut msg = Message::new(Role::User, text);
        msg.attachments = attachments;
        self.messages.push(msg);
        self.search_cache = None;
        let limit = self.context_limit() as f32;
        if self.settings.auto_compact
            && self.context_used() as f32 > limit * COMPACT_AT
            && self.start_compaction(true)
        {
            return;
        }
        self.start_generation();
    }

    // ---- context meter + compaction ----

    /// GGUF header of a local model (cached).
    fn gguf_info(&mut self, path: &str) -> Option<crate::gguf::GgufInfo> {
        if !self.gguf_cache.contains_key(path) {
            let info = crate::gguf::read(std::path::Path::new(path));
            self.gguf_cache.insert(path.to_owned(), info);
        }
        self.gguf_cache.get(path).cloned().flatten()
    }

    /// Context window for the selected model, in tokens.
    fn context_limit(&mut self) -> u32 {
        let s = self.settings.clone();
        if s.selected_provider.is_empty() || s.selected_model.is_empty() {
            return 8192;
        }
        if s.selected_provider == "local" {
            let train = self.gguf_info(&s.selected_model).map(|i| i.ctx_train).unwrap_or(0);
            return if train > 0 { s.ctx_size.min(train) } else { s.ctx_size };
        }
        let base = self
            .providers
            .iter()
            .find(|p| p.id == s.selected_provider)
            .map(|p| p.base_url.clone())
            .unwrap_or_default();
        remote_context(&s.selected_model, &base)
    }

    /// Tokens the next request would use: the server's own count for the
    /// last reply when we have it, plus an estimate for anything newer.
    fn context_used(&self) -> u32 {
        let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
        let mut sys = est_text_tokens(&self.assistants[idx].instructions) + 60;
        let live: Vec<&Message> = self.messages.iter().filter(|m| !m.compacted).collect();
        for m in &live {
            if m.summary {
                sys += est_text_tokens(&m.text);
            }
        }
        let anchor = live.iter().rposition(|m| m.role == Role::Assistant && m.prompt_tokens.is_some());
        if let Some(a) = anchor {
            let m = live[a];
            let mut used = m.prompt_tokens.unwrap_or(0) + m.tokens.unwrap_or_else(|| est_tokens(m));
            for m in &live[a + 1..] {
                used += est_tokens(m);
            }
            return used;
        }
        sys + live.iter().filter(|m| !m.summary).map(|m| est_tokens(m)).sum::<u32>()
    }

    /// Fold everything except the last few messages into a summary. Returns
    /// false when there is not enough to compact.
    fn start_compaction(&mut self, then_generate: bool) -> bool {
        if self.compaction.is_some() || self.generating.is_some() {
            return false;
        }
        let live: Vec<usize> = (0..self.messages.len()).filter(|&i| !self.messages[i].compacted).collect();
        if live.len() < KEEP_RECENT + 2 {
            return false;
        }
        let upto = live[live.len() - KEEP_RECENT];
        let fold: Vec<usize> = live.iter().copied().filter(|&i| i < upto).collect();
        let mut transcript = String::new();
        for &i in &fold {
            let m = &self.messages[i];
            let who = match (m.role, m.summary) {
                (_, true) => "Earlier summary",
                (Role::User, _) => "User",
                (Role::Assistant, _) => "Assistant",
                (Role::System, _) => "Note",
            };
            transcript.push_str(&format!("{who}: {}

", m.content_text().trim()));
        }
        // Keep the transcript inside the model's own window.
        let max_chars = (self.context_limit() as usize * 3).saturating_sub(4000).max(4000);
        if transcript.len() > max_chars {
            let cut = transcript.len() - max_chars;
            let cut = (cut..transcript.len()).find(|&c| transcript.is_char_boundary(c)).unwrap_or(cut);
            transcript = format!("[...older part trimmed...]\n{}", &transcript[cut..]);
        }
        let mut cfg = self.engine_config();
        cfg.tools.clear();
        cfg.tool_exec = None;
        let engine = cfg.build(self.llama.clone());
        let system = "You compress chat history. Summarize the conversation below so it can replace the original messages. \
Keep facts, names, numbers, decisions, code identifiers, file names, open questions and the user's preferences. \
Use short bullet points grouped by topic. Write only the summary, no preamble.";
        let mut params = self.assistants[self.active_asst.min(self.assistants.len().saturating_sub(1))].parameters.clone();
        params.temperature = 0.2;
        params.max_tokens = 1500;
        let gen = engine.start(system, &[Message::new(Role::User, transcript)], &params);
        self.compaction = Some(Compaction { gen, upto, text: String::new(), then_generate });
        self.gen_error = None;
        true
    }

    fn poll_compaction(&mut self, ctx: &egui::Context) {
        let Some(c) = self.compaction.as_mut() else { return };
        let mut done = false;
        let mut err: Option<String> = None;
        loop {
            match c.gen.rx.try_recv() {
                Ok(GenEvent::Token(t)) => c.text.push_str(&t),
                Ok(GenEvent::Done { .. }) => {
                    done = true;
                    break;
                }
                Ok(GenEvent::Error(e)) => {
                    err = Some(e);
                    break;
                }
                Ok(_) => {}
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    done = true;
                    break;
                }
            }
        }
        if !done && err.is_none() {
            ctx.request_repaint();
            return;
        }
        let c = self.compaction.take().unwrap();
        let (_, summary) = split_think(&c.text);
        let summary = summary.trim().to_owned();
        if err.is_none() && !summary.is_empty() {
            let n = (0..c.upto.min(self.messages.len())).filter(|&i| !self.messages[i].compacted).count();
            let upto = c.upto.min(self.messages.len());
            for m in self.messages[..upto].iter_mut() {
                m.compacted = true;
            }
            let mut sm = Message::new(Role::System, summary);
            sm.summary = true;
            self.messages.insert(c.upto.min(self.messages.len()), sm);
            self.persist_active();
            self.show_toast(format!("Compacted {n} earlier messages into a summary"));
        } else {
            let why = err.unwrap_or_else(|| "empty summary".into());
            self.show_toast(format!("Couldn't compact: {}", truncate(&why, 80)));
        }
        if c.then_generate {
            self.start_generation();
        }
    }

    /// Push a fresh assistant placeholder and kick off streaming on the current
    /// message history. Shared by submit() and regenerate().
    fn start_generation(&mut self) {
        self.gen_error = None;
        self.messages.push(Message::new(Role::Assistant, String::new()));
        self.persist_active();
        let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
        let mut system = self.assistants[idx]
            .instructions
            .replace("{{current_date}}", &ext::today());
        let extra = self.ext_instructions();
        if !extra.is_empty() {
            if !system.trim().is_empty() {
                system.push_str("\n\n");
            }
            system.push_str(&extra);
        }
        let params = self.assistants[idx].parameters.clone();
        // History excludes the empty placeholder we just pushed, compacted
        // messages, and summaries (those go into the system prompt, since
        // many chat templates refuse a system turn mid-conversation).
        let upto = self.messages.len() - 1;
        for m in self.messages[..upto].iter().filter(|m| m.summary && !m.compacted) {
            system.push_str("\n\nSummary of the earlier part of this conversation:\n");
            system.push_str(&m.text);
        }
        let history: Vec<Message> = self.messages[..upto]
            .iter()
            .filter(|m| !m.compacted && !m.summary)
            .cloned()
            .collect();
        let engine = self.current_engine();
        let gen = engine.start(&system, &history, &params);
        self.generating = Some(gen);
        self.gen_status = Some("starting...".to_owned());
        self.gen_started = Some(std::time::Instant::now());
        self.gen_raw.clear();
        self.gen_prompt_tokens = None;
    }

    /// Regenerate the last assistant turn: drop trailing assistant messages
    /// back to the last user message, then stream a new reply.
    fn regenerate(&mut self) {
        if self.generating.is_some() || self.compaction.is_some() {
            return;
        }
        while matches!(self.messages.last().map(|m| m.role), Some(Role::Assistant)) {
            self.messages.pop();
        }
        if self.messages.is_empty() {
            self.persist_active();
            return;
        }
        self.start_generation();
    }

    /// Delete a single message by index.
    fn delete_message(&mut self, idx: usize) {
        if idx < self.messages.len() {
            self.messages.remove(idx);
            self.persist_active();
        }
    }

    /// Edit a user message: pull its text back into the composer and drop it +
    /// everything after, so the user can resend.
    fn edit_message(&mut self, idx: usize) {
        if self.generating.is_some() || idx >= self.messages.len() {
            return;
        }
        self.input = self.messages[idx].text.clone();
        self.pending = self.messages[idx].attachments.clone();
        self.messages.truncate(idx);
        self.persist_active();
    }

    /// Branch: clone the conversation up to and including `idx` into a new
    /// thread and switch to it.
    fn branch_from(&mut self, idx: usize) {
        if idx >= self.messages.len() {
            return;
        }
        let slice: Vec<Message> = self.messages[..=idx].to_vec();
        let title = slice
            .iter()
            .find(|m| m.role == Role::User)
            .map(|m| m.text.chars().take(40).collect::<String>())
            .unwrap_or_else(|| "branch".to_owned());
        let t = Thread::new(title, self.engine_label());
        let id = t.id.clone();
        store::save_thread(&t);
        store::save_messages(&id, &slice);
        self.threads.insert(0, t);
        self.active = Some(id);
        self.messages = slice;
        self.view = View::Chat;
    }

    /// Drain streamed tokens into the last (assistant) message.
    fn poll_generation(&mut self, ctx: &egui::Context) {
        let mut finished = false;
        let mut done_counts: Option<(u32, f32)> = None;
        let mut err: Option<String> = None;

        if let Some(gen) = &self.generating {
            loop {
                match gen.rx.try_recv() {
                    Ok(GenEvent::Status(st)) => {
                        self.gen_status = Some(st);
                    }
                    Ok(GenEvent::Token(t)) => {
                        self.gen_status = None;
                        self.gen_raw.push_str(&t);
                        let (think, answer) = split_think(&self.gen_raw);
                        let secs = self.gen_started.map(|t| t.elapsed().as_secs_f32());
                        if let Some(last) = self.messages.last_mut() {
                            if let Some(th) = think {
                                last.thinking = th;
                            }
                            last.text = answer;
                            if !last.thinking.is_empty() && !last.text.is_empty() && last.think_secs.is_none() {
                                last.think_secs = secs;
                            }
                        }
                    }
                    Ok(GenEvent::Thinking(t)) => {
                        self.gen_status = None;
                        if let Some(last) = self.messages.last_mut() {
                            last.thinking.push_str(&t);
                        }
                    }
                    Ok(GenEvent::Usage { prompt_tokens }) => {
                        self.gen_prompt_tokens = Some(prompt_tokens);
                    }
                    Ok(GenEvent::Done { tokens, tok_per_sec }) => {
                        done_counts = Some((tokens, tok_per_sec));
                        finished = true;
                        break;
                    }
                    Ok(GenEvent::Error(e)) => {
                        err = Some(e);
                        finished = true;
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        finished = true;
                        break;
                    }
                }
            }
        }

        if let Some(e) = err {
            self.gen_error = Some(e.clone());
            if let Some(last) = self.messages.last_mut() {
                if last.text.is_empty() {
                    last.text = format!("[error] {e}");
                } else {
                    last.text.push_str(&format!("\n\n[error] {e}"));
                }
            }
        }
        if let Some((tokens, tps)) = done_counts {
            let secs = self.gen_started.map(|t| t.elapsed().as_secs_f32());
            let pt = self.gen_prompt_tokens;
            if let Some(last) = self.messages.last_mut() {
                last.tokens = Some(tokens);
                last.tokens_per_sec = Some(tps);
                last.prompt_tokens = pt;
                if !last.thinking.is_empty() && last.think_secs.is_none() {
                    last.think_secs = secs;
                }
                if last.text.trim().is_empty() && !last.thinking.is_empty() {
                    last.text = "_(The model used its whole token budget thinking. Raise max_tokens in Settings > Model Parameters, or ask again.)_".to_owned();
                }
            }
        }

        if finished {
            self.generating = None;
            self.gen_status = None;
            self.search_cache = None;
            self.persist_active();
        } else if self.generating.is_some() {
            // keep the UI animating while tokens arrive
            ctx.request_repaint();
        }
    }

    // ---- rendering ----

    fn header(&mut self, ui: &mut egui::Ui) {
        let p = th::ui_palette(ui);
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if !self.sidebar_open && th::icon_button(ui, "\u{00BB}", "Show sidebar (Ctrl B)").clicked() {
                self.sidebar_open = true;
            }
            if self.view != View::Chat {
                return;
            }
            let ready = self.model_ready();
            th::dot(ui, if ready { p.ok } else { p.muted });
            self.model_picker(ui);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(8.0);
                if !self.messages.is_empty()
                    && th::icon_button(ui, "\u{2193}", "Export chat as Markdown").clicked()
                {
                    self.export_markdown();
                }
                let title = self
                    .active
                    .as_ref()
                    .and_then(|id| self.threads.iter().find(|t| &t.id == id))
                    .map(|t| t.title.clone())
                    .unwrap_or_default();
                ui.label(egui::RichText::new(truncate(&title, 48)).size(13.0).color(p.muted));
            });
        });
        ui.add_space(6.0);
    }

    /// True when the selected model can actually run (local, or a provider
    /// that is enabled and has a key / is a local server).
    fn model_ready(&self) -> bool {
        let s = &self.settings;
        if s.selected_provider.is_empty() || s.selected_model.is_empty() {
            return false;
        }
        if s.selected_provider == "local" {
            return true;
        }
        self.providers
            .iter()
            .find(|p| p.id == s.selected_provider)
            .map(|p| p.is_ready())
            .unwrap_or(false)
    }

    /// Friendly label for the model pill: "gpt-4o  OpenAI", "Jan-v3.5-4B".
    fn picker_label(&self) -> String {
        let s = &self.settings;
        if s.selected_provider.is_empty() || s.selected_model.is_empty() {
            return "Select a model".to_owned();
        }
        if s.selected_provider == "local" {
            let name = local_label(&s.selected_model);
            return if self.model_vision() { format!("{name}  \u{00B7} vision") } else { name };
        }
        let pname = self
            .providers
            .iter()
            .find(|p| p.id == s.selected_provider)
            .map(|p| p.name.clone())
            .unwrap_or_else(|| s.selected_provider.clone());
        format!("{}  \u{00B7}  {}", truncate(&s.selected_model, 28), pname)
    }

    /// Can the selected model take images? Local: only with an mmproj next
    /// to it. Cloud: assume yes (the API says no if not).
    fn model_vision(&self) -> bool {
        let s = &self.settings;
        if s.selected_provider.is_empty() || s.selected_model.is_empty() {
            return false;
        }
        if s.selected_provider == "local" {
            return store::find_mmproj(&s.selected_model).is_some();
        }
        true
    }

    /// Composer chip to switch assistant; only shown with 2+ assistants.
    fn assistant_picker(&mut self, ui: &mut egui::Ui) {
        let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
        let name = self.assistants[idx].name.clone();
        let mut pick: Option<usize> = None;
        egui::ComboBox::from_id_salt("composer_asst")
            .selected_text(egui::RichText::new(format!("\u{1F464} {name}")).size(13.0))
            .show_ui(ui, |ui| {
                for (i, a) in self.assistants.iter().enumerate() {
                    if ui.selectable_label(i == idx, a.name.clone()).clicked() {
                        pick = Some(i);
                    }
                }
            });
        if let Some(i) = pick {
            self.active_asst = i;
            // Rebind the active thread to this assistant.
            if let Some(id) = self.active.clone() {
                let aid = self.assistants[i].id.clone();
                if let Some(t) = self.threads.iter_mut().find(|t| t.id == id) {
                    t.assistant_id = aid;
                    store::save_thread(t);
                }
            }
        }
    }

    fn model_picker(&mut self, ui: &mut egui::Ui) {
        let label = self.picker_label();
        let mut pick: Option<(String, String)> = None;
        let mut manage = false;
        let cur_p = self.settings.selected_provider.clone();
        let cur_m = self.settings.selected_model.clone();
        let filter_id = egui::Id::new("model_picker_filter");
        egui::ComboBox::from_id_salt("model_picker")
            .selected_text(th::mid(label, 14.0))
            .height(440.0)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show_ui(ui, |ui| {
                ui.set_min_width(320.0);
                let r = ui.add(
                    egui::TextEdit::singleline(&mut self.picker_filter)
                        .id(filter_id)
                        .hint_text("\u{1F50D} Search models")
                        .desired_width(f32::INFINITY),
                );
                if ui.memory(|m| m.focused().is_none() || m.has_focus(egui::Id::new("composer_input"))) {
                    r.request_focus();
                }
                let f = self.picker_filter.to_lowercase();
                let hit = |s: &str| f.is_empty() || s.to_lowercase().contains(&f);
                let mut picked = false;
                if !self.local_models.is_empty() {
                    let local: Vec<&LocalModel> =
                        self.local_models.iter().filter(|lm| hit(&lm.name)).collect();
                    if !local.is_empty() {
                        th::section_label(ui, "Local");
                        for lm in local {
                            let sel = cur_p == "local" && cur_m == lm.path;
                            let label = if lm.vision {
                                format!("{}   \u{00B7} vision", lm.name)
                            } else {
                                lm.name.clone()
                            };
                            if ui
                                .selectable_label(sel, label)
                                .on_hover_text(if lm.vision { "Can read images (has a vision projector)" } else { "Text only" })
                                .clicked()
                            {
                                pick = Some(("local".to_owned(), lm.path.clone()));
                                picked = true;
                            }
                        }
                    }
                }
                for p in &self.providers {
                    if !p.active {
                        continue;
                    }
                    let ms: Vec<&String> =
                        p.models.iter().filter(|m| hit(m) || hit(&p.name)).collect();
                    if ms.is_empty() {
                        continue;
                    }
                    let head = if p.is_ready() { p.name.clone() } else { format!("{} (no API key)", p.name) };
                    th::section_label(ui, &head);
                    for m in ms {
                        let sel = cur_p == p.id && &cur_m == m;
                        if ui.selectable_label(sel, m.as_str()).clicked() {
                            pick = Some((p.id.clone(), m.clone()));
                            picked = true;
                        }
                    }
                }
                if hit("mock engine") {
                    th::section_label(ui, "Built-in");
                    if ui
                        .selectable_label(cur_p.is_empty(), "Mock engine (demo replies)")
                        .on_hover_text("Echo-style replies for trying the UI without a model")
                        .clicked()
                    {
                        pick = Some((String::new(), String::new()));
                        picked = true;
                    }
                }
                ui.separator();
                if ui.button("\u{2699}  Manage providers").clicked() {
                    manage = true;
                    picked = true;
                }
                if picked {
                    ui.close();
                }
            });
        if let Some((pid, m)) = pick {
            self.settings.selected_provider = pid;
            self.settings.selected_model = m;
            self.picker_filter.clear();
            store::save_settings(&self.settings);
        }
        if manage {
            let id = if self.providers.iter().any(|p| p.id == cur_p) { cur_p } else { "openai".to_owned() };
            self.view = View::Settings;
            self.select_provider(id);
        }
    }

    fn sidebar(&mut self, ui: &mut egui::Ui) {
        use th::{nav_row, section_label, Lead};
        let pal = th::ui_palette(ui);
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.add_space(8.0);
            ui.label(th::strong("luxon", 18.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if th::icon_button(ui, "\u{00AB}", "Hide sidebar (Ctrl B)").clicked() {
                    self.sidebar_open = false;
                }
            });
        });
        ui.add_space(6.0);
        if nav_row(ui, Lead::Icon("\u{270F}"), "New Chat", "Ctrl N", None, false).clicked() {
            self.new_thread();
        }
        if nav_row(ui, Lead::Icon("\u{1F50D}"), "Search", "Ctrl F", None, self.search_open).clicked() {
            self.search_open = !self.search_open;
            self.focus_search = self.search_open;
            if !self.search_open {
                self.thread_filter.clear();
            }
        }
        if self.search_open {
            let r = ui.add(
                egui::TextEdit::singleline(&mut self.thread_filter)
                    .id(egui::Id::new("thread_search"))
                    .hint_text("Search chats")
                    .desired_width(f32::INFINITY)
                    .margin(egui::Margin::symmetric(10, 6)),
            );
            if self.focus_search {
                r.request_focus();
                self.focus_search = false;
            }
            if r.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.search_open = false;
                self.thread_filter.clear();
            }
        }
        let dl_hint = self
            .download_progress()
            .map(|f| format!("\u{2193} {:.0}%", f * 100.0))
            .unwrap_or_default();
        let dl_failed = self.downloads.iter().any(|d| d.is_done() && d.error().is_some() && !d.was_cancelled());
        let hub_row = nav_row(
            ui,
            Lead::Icon("\u{1F4E6}"),
            "Hub",
            &dl_hint,
            if dl_failed { Some(pal.err) } else { None },
            self.view == View::Hub,
        );
        let hub_row = if dl_hint.is_empty() { hub_row } else { hub_row.on_hover_text("Downloading; click to see progress") };
        if hub_row.clicked() {
            self.view = View::Hub;
            self.refresh_partials();
        }
        if nav_row(ui, Lead::Icon("\u{2699}"), "Settings", "Ctrl ,", None, self.view == View::Settings)
            .clicked()
        {
            self.view = View::Settings;
        }
        ui.add_space(6.0);
        section_label(ui, "Chats");

        let f = self.thread_filter.trim().to_lowercase();
        if !f.is_empty() && self.search_cache.is_none() {
            // Full-text index: every thread's messages, lowercased (built once
            // per search session; cleared when messages change).
            self.search_cache = Some(
                self.threads
                    .iter()
                    .map(|t| {
                        let body: String = store::load_messages(&t.id)
                            .iter()
                            .map(|m| m.text.to_lowercase())
                            .collect::<Vec<_>>()
                            .join("\n");
                        (t.id.clone(), body)
                    })
                    .collect(),
            );
        }
        let cache = self.search_cache.as_ref();
        let in_body = |id: &str| {
            cache.map_or(false, |c| c.iter().any(|(tid, body)| tid == id && body.contains(&f)))
        };
        let list: Vec<(String, String)> = self
            .threads
            .iter()
            .filter(|t| f.is_empty() || t.title.to_lowercase().contains(&f) || in_body(&t.id))
            .map(|t| (t.id.clone(), t.title.clone()))
            .collect();

        let mut to_select: Option<String> = None;
        let mut to_delete: Option<String> = None;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if list.is_empty() {
                    ui.horizontal(|ui| {
                        ui.add_space(10.0);
                        let msg = if f.is_empty() { "No chats yet" } else { "No matching chats" };
                        ui.label(egui::RichText::new(msg).size(13.0).color(pal.muted));
                    });
                }
                for (id, title) in &list {
                    let selected = self.active.as_deref() == Some(id) && self.view == View::Chat;
                    let (open, del) = thread_row(ui, title, selected);
                    if open {
                        to_select = Some(id.clone());
                    }
                    if del {
                        to_delete = Some(id.clone());
                    }
                }
            });

        if let Some(id) = to_select {
            self.select_thread(&id);
        }
        if let Some(id) = to_delete {
            self.delete_thread(&id);
        }
    }

    /// Attachment strip shown above the composer when RAG is on: indexed file
    /// chips (with remove), a path field, and an Index button.
    fn attachments_bar(&mut self, ui: &mut egui::Ui) {
        let ready = self.embed_config().is_ready();
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("\u{1F4CE} docs").small().weak());
            let mut remove: Option<String> = None;
            for f in &self.rag_index.files {
                let chunks = f.chunks.len();
                if ui
                    .button(egui::RichText::new(format!("{} ({chunks}) \u{00D7}", f.name)).small())
                    .on_hover_text("Remove from index")
                    .clicked()
                {
                    remove = Some(f.file_id.clone());
                }
            }
            if let Some(fid) = remove {
                self.rag_index.files.retain(|f| f.file_id != fid);
                if let Some(id) = self.active.clone() {
                    store::save_rag_index(&id, &self.rag_index);
                }
                self.rag_status = Some("Removed document.".to_owned());
            }
        });
        ui.horizontal(|ui| {
            ui.add_sized(
                [ui.available_width() - 90.0, 24.0],
                egui::TextEdit::singleline(&mut self.rag_attach_path)
                    .hint_text("path to a .txt / .md file to index"),
            );
            if ui.add_enabled(ready, egui::Button::new("Index")).clicked() {
                self.ingest_attachment();
            }
        });
        if !ready {
            ui.label(
                egui::RichText::new(
                    "Set an embedding provider + model in Settings \u{2192} Tools to index.",
                )
                .small()
                .weak(),
            );
        }
        if let Some(st) = self.rag_status.clone() {
            ui.label(egui::RichText::new(st).small().weak());
        }
        ui.add_space(4.0);
    }

    /// Read the drafted path, chunk + embed it, add to the active thread index.
    fn ingest_attachment(&mut self) {
        let path = self.rag_attach_path.trim().to_owned();
        if path.is_empty() {
            return;
        }
        // A thread must exist to attach to; create an empty one if needed.
        if self.active.is_none() {
            let name = std::path::Path::new(&path)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "Untitled".to_owned());
            let mut t = Thread::new(name, self.engine_label());
            let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
            if !self.assistants.is_empty() {
                t.assistant_id = self.assistants[idx].id.clone();
            }
            let id = t.id.clone();
            store::save_thread(&t);
            self.threads.insert(0, t);
            self.active = Some(id);
        }
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                self.rag_status = Some(format!("Read failed: {e}"));
                return;
            }
        };
        let name = std::path::Path::new(&path)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| path.clone());
        let cfg = self.embed_config();
        self.rag_status = Some(format!("Embedding {name}..."));
        match crate::rag::build_indexed_file(&cfg, &name, &text) {
            Ok(file) => {
                let chunks = file.chunks.len();
                self.rag_index.files.retain(|f| f.name != file.name);
                self.rag_index.files.push(file);
                if let Some(id) = self.active.clone() {
                    store::save_rag_index(&id, &self.rag_index);
                }
                self.rag_attach_path.clear();
                self.rag_status = Some(format!("Indexed {name} ({chunks} chunks)."));
            }
            Err(e) => {
                self.rag_status = Some(format!("Index failed: {e}"));
            }
        }
    }

    /// Stop the in-flight generation: dropping the receiver makes the worker
    /// thread's next send fail, which ends the stream.
    fn stop_generation(&mut self) {
        if let Some(c) = self.compaction.take() {
            if c.then_generate {
                self.start_generation();
                return;
            }
        }
        if self.generating.take().is_some() {
            self.gen_status = None;
            if let Some(last) = self.messages.last_mut() {
                if last.text.is_empty() {
                    last.text = "[stopped]".to_owned();
                }
            }
            self.persist_active();
        }
    }

    /// Jan-style composer: rounded card, multiline input (Enter sends,
    /// Shift+Enter breaks the line), + for attachments, tools chip, round send.
    fn composer(&mut self, ui: &mut egui::Ui, busy: bool) {
        let p = th::ui_palette(ui);
        if self.show_attach {
            self.attachments_bar(ui);
        }
        let input_id = egui::Id::new("composer_input");
        let focused = ui.memory(|m| m.has_focus(input_id));
        let enter = focused
            && ui.input_mut(|i| {
                !i.modifiers.shift && i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
            });
        let mut send = false;
        let mut stop = false;
        let mut pick = false;
        let mut compact = false;
        let used = self.context_used() + est_text_tokens(&self.input);
        let limit = self.context_limit().max(1);
        // `/command` suggestions from saved prompts.
        let sugg: Vec<crate::prompts::Prompt> =
            crate::prompts::suggestions(&self.prompts, &self.input).into_iter().cloned().collect();
        let tab_fill = focused
            && !sugg.is_empty()
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Tab));
        let mut fill: Option<String> = if tab_fill { Some(sugg[0].name.clone()) } else { None };
        let ntools = self.mcp.all_tools().len() + ext::builtin_tool_defs(&self.enabled_builtins()).len();
        // Drag-and-drop anywhere in the window attaches the files.
        let (dropped, hovering) = ui.ctx().input(|i| {
            (
                i.raw
                    .dropped_files
                    .iter()
                    .map(|f| f.path().to_path_buf())
                    .filter(|p| !p.as_os_str().is_empty())
                    .collect::<Vec<std::path::PathBuf>>(),
                !i.raw.hovered_files.is_empty(),
            )
        });
        for path in dropped {
            self.add_attachment(&path);
        }
        let border = if hovering { p.accent } else { p.border };
        egui::Frame::new()
            .fill(p.surface)
            .stroke(egui::Stroke::new(if hovering { 2.0 } else { 1.0 }, border))
            .corner_radius(egui::CornerRadius::same(18))
            .inner_margin(egui::Margin { left: 16, right: 10, top: 12, bottom: 8 })
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                if !self.pending.is_empty() {
                    let pend = self.pending.clone();
                    if let Some(i) = attachment_view(ui, &pend, 64.0, true) {
                        self.pending.remove(i);
                    }
                    if pend.iter().any(|a| a.kind == AttachKind::Image) && !self.model_vision() {
                        ui.label(
                            egui::RichText::new(
                                "This model can't see images. Pick one marked \u{00B7} vision, or a cloud model.",
                            )
                            .size(12.0)
                            .color(p.warn),
                        );
                    }
                    ui.add_space(4.0);
                }
                if let Some(e) = self.attach_err.clone() {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(e).size(12.0).color(p.err));
                        if ghost_button(ui, "\u{00D7}", p.muted).clicked() {
                            self.attach_err = None;
                        }
                    });
                }
                if !sugg.is_empty() {
                    egui::Frame::new()
                        .fill(p.raised)
                        .corner_radius(egui::CornerRadius::same(8))
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            for (i, pr) in sugg.iter().take(6).enumerate() {
                                let first: String = pr.text.lines().next().unwrap_or("").chars().take(70).collect();
                                let r = ui.horizontal(|ui| {
                                    let r = ui.selectable_label(i == 0, egui::RichText::new(format!("/{}", pr.name)).monospace().size(13.0));
                                    ui.label(egui::RichText::new(first).size(12.0).color(p.muted));
                                    r
                                });
                                if r.inner.clicked() {
                                    fill = Some(pr.name.clone());
                                }
                            }
                            ui.label(egui::RichText::new("Tab to pick \u{00B7} type text after the command \u{00B7} Enter sends").size(11.0).color(p.muted));
                        });
                    ui.add_space(4.0);
                }
                let hint = if hovering {
                    "Drop to attach"
                } else if busy {
                    "luxon is replying..."
                } else {
                    "Ask me anything..."
                };
                let resp = ui.add(
                    egui::TextEdit::multiline(&mut self.input)
                        .id(input_id)
                        .frame(egui::Frame::new())
                        .desired_rows(2)
                        .desired_width(f32::INFINITY)
                        .hint_text(hint),
                );
                ui.horizontal(|ui| {
                    if th::round_button(ui, "+", false, "Attach images or files (or drop them here)").clicked() {
                        pick = true;
                    }
                    if self.rag_enabled
                        && ui
                            .selectable_label(self.show_attach, egui::RichText::new("\u{1F4DA} Docs").size(13.0))
                            .on_hover_text("Index documents for retrieval (RAG)")
                            .clicked()
                    {
                        self.show_attach = !self.show_attach;
                    }
                    if self.assistants.len() > 1 {
                        self.assistant_picker(ui);
                    }
                    if ntools > 0 {
                        let txt = format!("\u{1F527} {ntools} tools");
                        if ui
                            .selectable_label(self.mcp_enabled, egui::RichText::new(txt).size(13.0))
                            .on_hover_text("Let the model use tools (extensions + MCP servers)")
                            .clicked()
                        {
                            self.mcp_enabled = !self.mcp_enabled;
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let can_send = !busy && (!self.input.trim().is_empty() || !self.pending.is_empty());
                        if th::send_button(ui, can_send, busy).clicked() {
                            if busy {
                                stop = true;
                            } else {
                                send = true;
                            }
                        }
                        ui.add_space(6.0);
                        // Context meter: how full the model's window is.
                        let frac = used as f32 / limit as f32;
                        let color = if frac >= 1.0 {
                            p.err
                        } else if frac >= COMPACT_AT {
                            p.warn
                        } else {
                            p.muted
                        };
                        let tip = format!(
                            "About {} of {} tokens in this chat's context window.\n\
                             The model re-reads the whole chat each turn. {}",
                            used,
                            limit,
                            if self.settings.auto_compact {
                                "At 80% luxon summarizes older messages automatically."
                            } else {
                                "Auto-compact is off (Settings > Engine)."
                            }
                        );
                        ui.label(egui::RichText::new(format!("{} / {}", fmt_k(used), fmt_k(limit))).size(12.0).color(color))
                            .on_hover_text(tip.clone());
                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(54.0, 5.0), egui::Sense::hover());
                        let painter = ui.painter();
                        painter.rect_filled(rect, 2.5, p.border);
                        let mut fill = rect;
                        fill.set_width((rect.width() * frac.clamp(0.0, 1.0)).max(3.0));
                        painter.rect_filled(fill, 2.5, if color == p.muted { p.accent } else { color });
                        resp.on_hover_text(tip);
                        if !busy
                            && frac > 0.3
                            && self.messages.iter().filter(|m| !m.compacted).count() >= KEEP_RECENT + 2
                            && ghost_button(ui, "Compact", p.muted)
                                .on_hover_text("Summarize older messages now to free up context")
                                .clicked()
                        {
                            compact = true;
                        }
                    });
                });
                if enter && !busy {
                    send = true;
                }
                // Jan keeps the composer focused: type anywhere and it lands here.
                if send || ui.memory(|m| m.focused().is_none()) {
                    resp.request_focus();
                }
            });
        if let Some(name) = fill {
            self.input = format!("/{name} ");
            let id = egui::Id::new("composer_input");
            if let Some(mut st) = egui::text_edit::TextEditState::load(ui.ctx(), id) {
                let c = egui::text::CCursor::new(self.input.chars().count());
                st.cursor.set_char_range(Some(egui::text::CCursorRange::one(c)));
                st.store(ui.ctx(), id);
            }
        }
        if compact && !self.start_compaction(false) {
            self.show_toast("Not enough messages to compact yet");
        }
        if pick {
            self.pick_attachments();
        }
        if send {
            self.submit();
        }
        if stop {
            self.stop_generation();
        }
    }

    /// Native file dialog for images / documents.
    fn pick_attachments(&mut self) {
        let mut all: Vec<&str> = crate::attach::IMAGE_EXTS.to_vec();
        all.extend_from_slice(crate::attach::DOC_EXTS);
        let picked = rfd::FileDialog::new()
            .set_title("Attach images or files")
            .add_filter("Images and documents", &all)
            .add_filter("Images", crate::attach::IMAGE_EXTS)
            .add_filter("Documents and code", crate::attach::DOC_EXTS)
            .add_filter("All files", &["*"])
            .pick_files();
        for p in picked.unwrap_or_default() {
            self.add_attachment(&p);
        }
    }

    fn add_attachment(&mut self, path: &std::path::Path) {
        const MAX: usize = 10;
        if self.pending.len() >= MAX {
            self.attach_err = Some(format!("Up to {MAX} attachments per message."));
            return;
        }
        let key = path.to_string_lossy().to_string();
        if self.pending.iter().any(|a| a.kind == AttachKind::File && a.path == key) {
            return;
        }
        match crate::attach::load(path) {
            Ok(a) => {
                self.pending.push(a);
                self.attach_err = None;
            }
            Err(e) => self.attach_err = Some(e),
        }
    }

    fn chat(&mut self, ui: &mut egui::Ui) {
        let busy = self.generating.is_some() || self.compaction.is_some();
        let pal = th::ui_palette(ui);

        // New chat: Jan's centered greeting with the composer right under it.
        if self.messages.is_empty() && !busy {
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(pal.bg))
                .show(ui, |ui| {
                    let h = ui.available_height();
                    ui.add_space((h * 0.26).max(24.0));
                    ui.vertical_centered(|ui| {
                        ui.label(th::display("How can I help you today?"));
                        ui.add_space(6.0);
                        let hint = if self.model_ready() {
                            format!("Chatting with {}", self.picker_label())
                        } else {
                            "Pick a model at the top left, or add a provider in Settings.".to_owned()
                        };
                        ui.label(egui::RichText::new(hint).size(13.0).color(pal.muted));
                    });
                    ui.add_space(20.0);
                    centered(ui, 720.0, |ui| self.composer(ui, busy));
                });
            return;
        }

        egui::Panel::bottom("composer")
            .frame(egui::Frame::new().fill(pal.bg).inner_margin(egui::Margin::symmetric(16, 10)))
            .show_separator_line(false)
            .show(ui, |ui| {
                centered(ui, 760.0, |ui| self.composer(ui, busy));
            });

        let mut action: Option<MsgAction> = None;
        let mut retry = false;
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(pal.bg).inner_margin(egui::Margin::symmetric(16, 8)))
            .show(ui, |ui| {
            if let Some(e) = self.gen_error.clone() {
                ui.add_space(th::space::S2);
                centered(ui, 760.0, |ui| {
                    if th::error_state(ui, &e, "Retry") {
                        retry = true;
                    }
                });
                ui.add_space(th::space::S2);
            }
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                  centered(ui, 760.0, |ui| {
                    ui.add_space(8.0);
                    let count = self.messages.len();
                    for idx in 0..count {
                        if self.messages[idx].compacted && !self.show_compacted {
                            if idx == 0 || !self.messages[idx - 1].compacted {
                                let n = self.messages[idx..].iter().take_while(|m| m.compacted).count();
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(format!("{n} earlier messages are folded into the summary below"))
                                            .size(12.0)
                                            .color(pal.muted),
                                    );
                                    if ghost_button(ui, "Show", pal.accent).clicked() {
                                        self.show_compacted = true;
                                    }
                                });
                                ui.add_space(th::space::S2);
                            }
                            continue;
                        }
                        if self.messages[idx].compacted
                            && (idx == 0 || !self.messages[idx - 1].compacted)
                        {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Compacted messages (not sent to the model)").size(12.0).color(pal.muted));
                                if ghost_button(ui, "Hide", pal.accent).clicked() {
                                    self.show_compacted = false;
                                }
                            });
                        }
                        if self.messages[idx].compacted {
                            ui.set_opacity(0.45);
                        } else {
                            ui.set_opacity(1.0);
                        }
                        let role = self.messages[idx].role;
                        let is_last = idx + 1 == count;
                        let empty = self.messages[idx].text.is_empty();
                        let p = pal;
                        let text = self.messages[idx].text.clone();
                        let atts = self.messages[idx].attachments.clone();
                        match role {
                            Role::User => {
                                ui.with_layout(egui::Layout::top_down(egui::Align::Max), |ui| {
                                    let max_w = (ui.available_width() * 0.8).max(140.0);
                                    egui::Frame::new()
                                        .fill(p.raised)
                                        .corner_radius(egui::CornerRadius::same(14))
                                        .inner_margin(egui::Margin::symmetric(14, 9))
                                        .show(ui, |ui| {
                                            ui.set_max_width(max_w);
                                            if !atts.is_empty() {
                                                attachment_view(ui, &atts, 180.0, false);
                                            }
                                            if !text.is_empty() {
                                                ui.label(egui::RichText::new(&text).color(p.text));
                                            }
                                        });
                                });
                                if !(empty && busy) {
                                    ui.allocate_ui_with_layout(
                                        egui::vec2(ui.available_width(), 22.0),
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if !busy && ghost_button(ui, "Delete", p.muted).clicked() {
                                                action = Some(MsgAction::Delete(idx));
                                            }
                                            if !busy && ghost_button(ui, "Branch", p.muted).clicked() {
                                                action = Some(MsgAction::Branch(idx));
                                            }
                                            if !busy && ghost_button(ui, "Edit", p.muted).clicked() {
                                                action = Some(MsgAction::Edit(idx));
                                            }
                                            if ghost_button(ui, "Copy", p.muted).clicked() {
                                                ui.ctx().copy_text(text.clone());
                                            }
                                        },
                                    );
                                }
                            }
                            Role::System if self.messages[idx].summary => {
                                egui::Frame::new()
                                    .fill(p.surface)
                                    .stroke(egui::Stroke::new(1.0, p.border))
                                    .corner_radius(egui::CornerRadius::same(10))
                                    .inner_margin(egui::Margin::symmetric(12, 8))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        egui::CollapsingHeader::new(
                                            egui::RichText::new("\u{1F5DC} Summary of earlier messages").size(13.0).color(p.muted),
                                        )
                                        .id_salt(("summary", self.messages[idx].id.clone()))
                                        .default_open(false)
                                        .show(ui, |ui| {
                                            crate::markdown::render(ui, &text);
                                        });
                                    });
                            }
                            Role::System => {
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        egui::RichText::new(&text).small().italics().color(p.muted),
                                    );
                                });
                            }
                            Role::Assistant => {
                                let thinking = self.messages[idx].thinking.clone();
                                let live = is_last && busy;
                                if !thinking.is_empty() {
                                    let label = match self.messages[idx].think_secs {
                                        Some(s) if !(live && empty) => format!("\u{1F4A1} Thought for {}", fmt_secs(s)),
                                        _ => "\u{1F4A1} Thinking...".to_owned(),
                                    };
                                    egui::CollapsingHeader::new(egui::RichText::new(label).size(13.0).color(p.muted))
                                        .id_salt(("think", self.messages[idx].id.clone()))
                                        .default_open(false)
                                        .open(if live && empty { Some(true) } else { None })
                                        .show(ui, |ui| {
                                            egui::ScrollArea::vertical()
                                                .id_salt(("think_scroll", idx))
                                                .max_height(260.0)
                                                .stick_to_bottom(live)
                                                .show(ui, |ui| {
                                                    ui.label(egui::RichText::new(&thinking).size(13.0).color(p.muted));
                                                });
                                        });
                                    ui.add_space(4.0);
                                }
                                let empty = empty && thinking.is_empty();
                                if empty && busy {
                                    let st = self
                                        .gen_status
                                        .clone()
                                        .unwrap_or_else(|| "...".to_owned());
                                    ui.horizontal(|ui| {
                                        ui.spinner();
                                        ui.label(egui::RichText::new(st).italics().color(p.muted));
                                    });
                                } else {
                                    crate::markdown::render(ui, &text);
                                }
                                if !(empty && busy) {
                                    let (tok, tps) = (
                                        self.messages[idx].tokens,
                                        self.messages[idx].tokens_per_sec,
                                    );
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        if ghost_button(ui, "Copy", p.muted).clicked() {
                                            ui.ctx().copy_text(text.clone());
                                        }
                                        if is_last
                                            && !busy
                                            && ghost_button(ui, "Regenerate", p.muted).clicked()
                                        {
                                            action = Some(MsgAction::Regen);
                                        }
                                        if !busy && ghost_button(ui, "Branch", p.muted).clicked() {
                                            action = Some(MsgAction::Branch(idx));
                                        }
                                        if !busy && ghost_button(ui, "Delete", p.muted).clicked() {
                                            action = Some(MsgAction::Delete(idx));
                                        }
                                        if let (Some(tok), Some(tps)) = (tok, tps) {
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    ui.label(
                                                        egui::RichText::new(format!(
                                                            "{tok} tok \u{00b7} {tps:.1} tok/s"
                                                        ))
                                                        .small()
                                                        .color(p.muted),
                                                    );
                                                },
                                            );
                                        }
                                    });
                                }
                            }
                        }
                        ui.add_space(th::space::S4);
                    }
                    ui.set_opacity(1.0);
                    if self.compaction.is_some() {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(egui::RichText::new("Summarizing earlier messages to free up context...").italics().color(pal.muted));
                        });
                    }
                  });
                });
        });

        if retry {
            self.regenerate();
        }
        match action {
            Some(MsgAction::Edit(i)) => self.edit_message(i),
            Some(MsgAction::Delete(i)) => self.delete_message(i),
            Some(MsgAction::Branch(i)) => self.branch_from(i),
            Some(MsgAction::Regen) => self.regenerate(),
            None => {}
        }
    }

    // ---- Hub ----

    fn hub_search(&mut self) {
        let q = self.hub_query.trim().to_owned();
        self.hub_status = "searching...".to_owned();
        self.hub_models.clear();
        self.hub_files.clear();
        self.hub_selected = None;
        let (tx, rx) = std::sync::mpsc::channel();
        self.hub_rx = Some(rx);
        std::thread::spawn(move || {
            let msg = match hub::search_models(&q) {
                Ok(m) => HubMsg::Models(m),
                Err(e) => HubMsg::Err(e),
            };
            let _ = tx.send(msg);
        });
    }

    fn hub_select(&mut self, id: String) {
        self.hub_status = format!("loading files for {id}...");
        self.hub_selected = Some(id.clone());
        self.hub_files.clear();
        let (tx, rx) = std::sync::mpsc::channel();
        self.hub_rx = Some(rx);
        std::thread::spawn(move || {
            let msg = match hub::list_ggufs(&id) {
                Ok(f) => HubMsg::Files(id, f),
                Err(e) => HubMsg::Err(e),
            };
            let _ = tx.send(msg);
        });
    }

    fn hub_poll(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.hub_rx {
            match rx.try_recv() {
                Ok(HubMsg::Models(m)) => {
                    self.hub_status = format!("{} models", m.len());
                    self.hub_models = m;
                    self.hub_rx = None;
                }
                Ok(HubMsg::Files(_id, f)) => {
                    self.hub_status = format!("{} gguf files", f.len());
                    self.hub_files = f;
                    self.hub_rx = None;
                }
                Ok(HubMsg::Err(e)) => {
                    self.hub_status = format!("error: {e}");
                    self.hub_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.hub_rx = None;
                }
            }
        }
        // Downloads run on their own threads; this only watches them, from
        // any view. Successes drop off with a toast; failures stay listed
        // (with the reason + Retry) until dismissed.
        if !self.downloads.is_empty() {
            let mut msgs: Vec<String> = Vec::new();
            let mut changed = false;
            for d in &mut self.downloads {
                if d.is_done() && !d.notified {
                    d.notified = true;
                    changed = true;
                    match d.error() {
                        None => msgs.push(format!("Downloaded {}", d.filename)),
                        Some(_) if d.was_cancelled() => {}
                        Some(e) => msgs.push(format!("{} stopped: {e}", d.filename)),
                    }
                }
            }
            self.downloads.retain(|d| !(d.is_done() && d.error().is_none()));
            if changed {
                self.refresh_local_models();
                self.refresh_partials();
            }
            for m in msgs {
                self.show_toast(m);
            }
            if self.downloads.iter().any(|d| !d.is_done()) {
                ctx.request_repaint_after(std::time::Duration::from_millis(250));
            }
        }
    }

    fn hub_download(&mut self, model_id: &str, filename: &str) {
        if self.downloads.iter().any(|d| !d.is_done() && d.filename == filename && d.model_id == model_id) {
            return;
        }
        // A retry replaces the failed row.
        self.downloads.retain(|d| !(d.filename == filename && d.model_id == model_id));
        let dir = store::models_dir(&self.settings.models_dir);
        let tok = Some(self.settings.hf_token.clone()).filter(|t| !t.trim().is_empty());
        let job = hub::start_download(model_id, filename, &dir, tok);
        self.downloads.push(job);
        self.refresh_partials();
        self.hub_status = format!("downloading {filename}...");
    }

    /// Model download + (optionally) the repo's vision projector, unless it
    /// is already on disk.
    fn hub_download_with_vision(&mut self, model_id: &str, filename: &str) {
        self.hub_download(model_id, filename);
        if !self.hub_with_mmproj || hub::is_mmproj(filename) {
            return;
        }
        let Some(mm) = hub::pick_mmproj(&self.hub_files).map(|f| f.filename.clone()) else { return };
        let dir = store::models_dir(&self.settings.models_dir);
        if !hub::local_path(&dir, model_id, &mm).exists() {
            self.hub_download(model_id, &mm);
        }
    }

    /// Overall progress of running downloads, 0..1 (None when idle).
    fn download_progress(&self) -> Option<f32> {
        let running: Vec<&DownloadJob> = self.downloads.iter().filter(|d| !d.is_done()).collect();
        if running.is_empty() {
            return None;
        }
        let ord = std::sync::atomic::Ordering::Relaxed;
        let total: u64 = running.iter().map(|d| d.total.load(ord)).sum();
        let got: u64 = running.iter().map(|d| d.received.load(ord)).sum();
        Some(if total == 0 { 0.0 } else { (got as f64 / total as f64) as f32 })
    }

    /// Running / failed downloads and resumable leftovers.
    fn downloads_panel(&mut self, ui: &mut egui::Ui) {
        if self.downloads.is_empty() && self.partials.is_empty() {
            return;
        }
        let pal = th::ui_palette(ui);
        let ord = std::sync::atomic::Ordering::Relaxed;
        let gb = |b: u64| b as f64 / 1_073_741_824.0;
        let mut cancel: Option<usize> = None;
        let mut retry: Option<(String, String)> = None;
        let mut dismiss: Option<usize> = None;
        let mut drop_part: Option<(String, String)> = None;
        ui.add_space(8.0);
        th::card(ui, |ui| {
            th::card_header(ui, "Downloads", |_| {});
            ui.label(
                egui::RichText::new("Downloads keep going while you chat or change pages. Closing luxon pauses them; they resume from where they stopped.")
                    .size(12.0)
                    .color(pal.muted),
            );
            ui.add_space(4.0);
            for (i, d) in self.downloads.iter().enumerate() {
                th::divider(ui);
                let got = d.received.load(ord);
                let total = d.total.load(ord);
                let err = d.error();
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new(&d.filename).size(13.5).color(pal.text));
                        ui.label(egui::RichText::new(&d.model_id).size(11.5).color(pal.muted));
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if d.is_done() {
                            if th::secondary_button(ui, "Dismiss").clicked() {
                                dismiss = Some(i);
                            }
                            let label = if d.was_cancelled() { "Resume" } else { "Retry" };
                            if th::secondary_button(ui, label).clicked() {
                                retry = Some((d.model_id.clone(), d.filename.clone()));
                            }
                        } else if th::secondary_button(ui, "Cancel").on_hover_text("Stops and keeps the partial file, so it can resume").clicked() {
                            cancel = Some(i);
                        }
                    });
                });
                match (&err, d.is_done()) {
                    (Some(_), true) if d.was_cancelled() => {
                        ui.label(egui::RichText::new(format!("Paused at {:.2} of {:.2} GB", gb(got), gb(total))).size(12.0).color(pal.muted));
                    }
                    (Some(e), true) => {
                        ui.label(egui::RichText::new(e).size(12.0).color(pal.err));
                    }
                    _ => {
                        let speed = d.speed();
                        let left = if speed > 1.0 && total > got {
                            let secs = ((total - got) as f64 / speed) as u64;
                            if secs >= 60 { format!(" \u{00B7} {}m {}s left", secs / 60, secs % 60) } else { format!(" \u{00B7} {secs}s left") }
                        } else {
                            String::new()
                        };
                        let text = if total > 0 {
                            format!("{:.2} / {:.2} GB \u{00B7} {:.1} MB/s{left}", gb(got), gb(total), speed / 1_048_576.0)
                        } else {
                            "connecting...".to_owned()
                        };
                        ui.add(egui::ProgressBar::new(d.fraction()).text(text).desired_height(16.0));
                    }
                }
            }
            for (repo, file, bytes) in &self.partials {
                if self.downloads.iter().any(|d| &d.filename == file) {
                    continue;
                }
                th::divider(ui);
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new(file).size(13.5).color(pal.text));
                        ui.label(
                            egui::RichText::new(format!("{repo} \u{00B7} paused at {:.2} GB", gb(*bytes)))
                                .size(11.5)
                                .color(pal.muted),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if th::secondary_button(ui, "Delete").on_hover_text("Delete the partial file").clicked() {
                            drop_part = Some((repo.clone(), file.clone()));
                        }
                        if th::secondary_button(ui, "Resume").clicked() {
                            retry = Some((repo.clone(), file.clone()));
                        }
                    });
                });
            }
        });
        if let Some(i) = cancel {
            self.downloads[i].request_cancel();
        }
        if let Some(i) = dismiss {
            self.downloads.remove(i);
            self.refresh_partials();
        }
        if let Some((repo, file)) = retry {
            self.hub_download(&repo, &file);
        }
        if let Some((repo, file)) = drop_part {
            let dir = store::models_dir(&self.settings.models_dir);
            let fin = hub::local_path(&dir, &repo, &file);
            let part = fin.with_file_name(format!("{}.part", fin.file_name().and_then(|x| x.to_str()).unwrap_or("")));
            let _ = std::fs::remove_file(part);
            self.refresh_partials();
        }
    }

    fn hub_view(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.heading("Model Hub");
        ui.label(
            egui::RichText::new(
                "Search HuggingFace for GGUF models and download them into your \
                 models folder. Downloaded models appear in the model picker.",
            )
            .weak(),
        );
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let resp = ui.add_sized(
                [ui.available_width() - 90.0, 26.0],
                egui::TextEdit::singleline(&mut self.hub_query)
                    .hint_text("e.g. qwen2.5 7b instruct gguf"),
            );
            let go = ui.button("Search").clicked()
                || (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)));
            if go {
                self.hub_search();
            }
        });
        if !self.hub_status.is_empty() {
            ui.label(egui::RichText::new(&self.hub_status).small().weak());
        }

        self.downloads_panel(ui);

        ui.add_space(6.0);
        ui.separator();
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // File list for the selected model.
                if let Some(id) = self.hub_selected.clone() {
                    ui.horizontal(|ui| {
                        if ui.button("< back").clicked() {
                            self.hub_selected = None;
                            self.hub_files.clear();
                        }
                        ui.label(egui::RichText::new(&id).strong());
                    });
                    ui.add_space(4.0);
                    let files = self.hub_files.clone();
                    if let Some(mm) = hub::pick_mmproj(&files) {
                        let gbm = mm.size as f64 / 1_073_741_824.0;
                        ui.checkbox(
                            &mut self.hub_with_mmproj,
                            format!("Also get the vision projector ({}, {:.2} GB) so this model can read images", mm.filename, gbm),
                        );
                        ui.add_space(4.0);
                    }
                    let dir = store::models_dir(&self.settings.models_dir);
                    let vram = self.vram_bytes();
                    for f in &files {
                        let have = hub::local_path(&dir, &id, &f.filename).exists();
                        ui.horizontal(|ui| {
                            let gb = f.size as f64 / 1_073_741_824.0;
                            let label = if f.size > 0 {
                                let fit = match vram {
                                    Some(v) if !hub::is_mmproj(&f.filename) => {
                                        format!("  \u{00B7} {}", crate::gguf::fit_by_size(f.size, v).label())
                                    }
                                    _ => String::new(),
                                };
                                format!("{}  ({:.2} GB){}", f.filename, gb, fit)
                            } else {
                                f.filename.clone()
                            };
                            ui.label(label);
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let running = self
                                        .downloads
                                        .iter()
                                        .any(|d| !d.is_done() && d.filename == f.filename);
                                    if have {
                                        ui.label(egui::RichText::new("\u{2714} downloaded").small().weak());
                                    } else if running {
                                        ui.label(egui::RichText::new("downloading...").small().weak());
                                    } else if ui.small_button("Download").clicked() {
                                        self.hub_download_with_vision(&id, &f.filename);
                                    }
                                },
                            );
                        });
                    }
                } else if self.hub_rx.is_some() && self.hub_models.is_empty() {
                    crate::theme::skeleton_rows(ui, 6);
                } else if self.hub_models.is_empty() && !self.hub_query.trim().is_empty() {
                    crate::theme::empty_state(
                        ui,
                        "\u{1F50D}",
                        "No models found",
                        "Try a different search, e.g. a model family or quant.",
                    );
                } else {
                    // Model search results.
                    let models = self.hub_models.clone();
                    for m in &models {
                        ui.horizontal(|ui| {
                            if ui
                                .selectable_label(false, egui::RichText::new(&m.id).monospace())
                                .clicked()
                            {
                                self.hub_select(m.id.clone());
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "\u{2193} {}  \u{2665} {}",
                                            m.downloads, m.likes
                                        ))
                                        .small()
                                        .weak(),
                                    );
                                },
                            );
                        });
                    }
                }
            });
    }

    fn settings_page(&mut self, ui: &mut egui::Ui) {
        use th::{nav_row, Lead};
        let pal = th::ui_palette(ui);
        let mut go: Option<SettingsTab> = None;
        let mut go_prov: Option<String> = None;
        let mut open_add = false;
        let tab = self.tab;
        let sel_prov = self.prov_sel.clone();
        egui::Panel::left("settings_nav")
            .resizable(false)
            .exact_size(236.0)
            .frame(egui::Frame::new().fill(pal.bg).inner_margin(egui::Margin::symmetric(10, 14)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.add_space(8.0);
                            ui.label(th::strong("Settings", 18.0));
                        });
                        ui.add_space(8.0);
                        let general = [
                            (SettingsTab::General, "\u{2699}", "General"),
                            (SettingsTab::Appearance, "\u{1F3A8}", "Appearance"),
                            (SettingsTab::Assistant, "\u{1F464}", "Assistants"),
                            (SettingsTab::Parameters, "\u{1F39A}", "Model Parameters"),
                            (SettingsTab::Prompts, "/", "Prompts"),
                            (SettingsTab::Engine, "\u{1F527}", "Engine"),
                            (SettingsTab::Server, "\u{1F310}", "Local API Server"),
                            (SettingsTab::Logs, "\u{1F4C4}", "Logs"),
                            (SettingsTab::About, "\u{2139}", "About"),
                        ];
                        for (t, icon, label) in general {
                            if nav_row(ui, Lead::Icon(icon), label, "", None, tab == t).clicked() {
                                go = Some(t);
                            }
                        }
                        th::section_label(ui, "INTEGRATIONS");
                        let n_on = self.extensions.iter().filter(|e| self.ext_enabled(e)).count();
                        let ext_hint = if n_on > 0 { format!("{n_on} on") } else { String::new() };
                        if nav_row(ui, Lead::Icon("\u{1F9E9}"), "Extensions", &ext_hint, None, tab == SettingsTab::Extensions)
                            .clicked()
                        {
                            go = Some(SettingsTab::Extensions);
                        }
                        if nav_row(ui, Lead::Icon("\u{1F50C}"), "MCP Servers", "", None, tab == SettingsTab::Tools)
                            .clicked()
                        {
                            go = Some(SettingsTab::Tools);
                        }
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            ui.add_space(10.0);
                            ui.label(th::mid("MODEL PROVIDERS", 12.0).color(pal.muted));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if th::icon_button(ui, "+", "Add a provider").clicked() {
                                    open_add = true;
                                }
                            });
                        });
                        let nlocal = self.local_models.len();
                        let hint = if nlocal > 0 { nlocal.to_string() } else { String::new() };
                        if nav_row(ui, Lead::Icon("\u{1F5A5}"), "Local (llama.cpp)", &hint, None, tab == SettingsTab::Models)
                            .on_hover_text("GGUF models on this machine")
                            .clicked()
                        {
                            go = Some(SettingsTab::Models);
                        }
                        for p in &self.providers {
                            let (dot, tip) = if p.is_ready() {
                                (Some(pal.ok), "On and ready")
                            } else if p.active {
                                (Some(pal.warn), "On, but needs an API key")
                            } else {
                                (None, "Off")
                            };
                            let sel = tab == SettingsTab::Provider && sel_prov.as_deref() == Some(p.id.as_str());
                            if nav_row(ui, Lead::Avatar(&p.name), &p.name, "", dot, sel)
                                .on_hover_text(tip)
                                .clicked()
                            {
                                go_prov = Some(p.id.clone());
                            }
                        }
                        ui.add_space(2.0);
                        if nav_row(ui, Lead::Icon("+"), "Add provider", "", None, false).clicked() {
                            open_add = true;
                        }
                        ui.add_space(8.0);
                    });
            });
        if let Some(t) = go {
            self.tab = t;
        }
        if let Some(id) = go_prov {
            self.select_provider(id);
        }
        if open_add {
            self.open_add_dialog();
        }

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(pal.bg)
                    .inner_margin(egui::Margin { left: 28, right: 20, top: 18, bottom: 8 }),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        centered(ui, 780.0, |ui| match self.tab {
                            SettingsTab::General => self.tab_general(ui),
                            SettingsTab::Appearance => self.tab_appearance(ui),
                            SettingsTab::Provider => {
                                self.tab_provider(ui);
                                self.fermion_card(ui);
                            }
                            SettingsTab::Models => self.tab_models(ui),
                            SettingsTab::Parameters => self.tab_parameters(ui),
                            SettingsTab::Assistant => self.tab_assistant(ui),
                            SettingsTab::Engine => self.tab_engine(ui),
                            SettingsTab::Server => self.tab_server(ui),
                            SettingsTab::Tools => self.tab_tools(ui),
                            SettingsTab::Logs => self.tab_logs(ui),
                            SettingsTab::About => self.tab_about(ui),
                            SettingsTab::Extensions => self.tab_extensions(ui),
                            SettingsTab::Prompts => self.tab_prompts(ui),
                        });
                        ui.add_space(24.0);
                    });
            });
    }

    fn tab_general(&mut self, ui: &mut egui::Ui) {
        let pal = th::ui_palette(ui);
        page_title(ui, "General", "Shortcuts and where luxon keeps your data.");
        th::card(ui, |ui| {
            th::card_header(ui, "Data", |_| {});
            let root = store::data_root().display().to_string();
            th::card_item(ui, "Data folder", &root, |ui| {
                if th::secondary_button(ui, "Copy path").clicked() {
                    ui.ctx().copy_text(root.clone());
                }
            });
        });
        th::card(ui, |ui| {
            th::card_header(ui, "Hugging Face", |_| {});
            let mut changed = false;
            th::card_item(
                ui,
                "Access token",
                "Only needed for gated models (e.g. meta-llama, google). Make one at huggingface.co/settings/tokens.",
                |ui| {
                    changed = ui
                        .add(
                            egui::TextEdit::singleline(&mut self.settings.hf_token)
                                .password(true)
                                .hint_text("hf_...")
                                .desired_width(220.0),
                        )
                        .changed();
                },
            );
            if changed {
                store::save_settings(&self.settings);
            }
        });
        self.desktop_card(ui);
        th::card(ui, |ui| {
            th::card_header(ui, "Keyboard shortcuts", |_| {});
            let rows = [
                ("Ctrl N", "New chat"),
                ("Ctrl K", "Command palette"),
                ("Ctrl F", "Search chats"),
                ("/name", "Use a saved prompt"),
                ("Ctrl B", "Show / hide sidebar"),
                ("Ctrl ,", "Open / close settings"),
                ("Enter", "Send message"),
                ("Shift Enter", "New line"),
                ("Esc", "Back to chat"),
            ];
            for (i, (k, d)) in rows.iter().enumerate() {
                if i > 0 {
                    th::divider(ui);
                }
                th::card_item(ui, d, "", |ui| {
                    egui::Frame::new()
                        .fill(pal.raised)
                        .stroke(egui::Stroke::new(1.0, pal.border))
                        .corner_radius(egui::CornerRadius::same(6))
                        .inner_margin(egui::Margin::symmetric(8, 2))
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new(*k).monospace().size(12.0).color(pal.text));
                        });
                });
            }
        });
    }

    fn tab_prompts(&mut self, ui: &mut egui::Ui) {
        let pal = th::ui_palette(ui);
        page_title(
            ui,
            "Prompts",
            "Saved prompts you can run by typing /name in the composer. {{input}} is replaced with the text after the command.",
        );
        let mut remove: Option<usize> = None;
        let mut changed = false;
        th::card(ui, |ui| {
            th::card_header(ui, "Saved prompts", |ui| {
                if th::secondary_button(ui, "Reset to defaults").clicked() {
                    self.prompts = crate::prompts::defaults();
                    changed = true;
                }
            });
            if self.prompts.is_empty() {
                ui.label(th::muted(ui, "No saved prompts yet."));
            }
            for i in 0..self.prompts.len() {
                if i > 0 {
                    th::divider(ui);
                }
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(format!("/{}", self.prompts[i].name)).monospace().color(pal.accent));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if th::icon_button(ui, "\u{2715}", "Delete").clicked() {
                            remove = Some(i);
                        }
                    });
                });
                if ui
                    .add(
                        egui::TextEdit::multiline(&mut self.prompts[i].text)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY),
                    )
                    .lost_focus()
                {
                    changed = true;
                }
            }
        });
        th::card(ui, |ui| {
            th::card_header(ui, "New prompt", |_| {});
            ui.horizontal(|ui| {
                ui.label("/");
                ui.add(
                    egui::TextEdit::singleline(&mut self.prompt_new_name)
                        .hint_text("name")
                        .desired_width(180.0),
                );
            });
            ui.add(
                egui::TextEdit::multiline(&mut self.prompt_new_text)
                    .hint_text("Prompt text. Use {{input}} where the typed text should go.")
                    .desired_rows(3)
                    .desired_width(f32::INFINITY),
            );
            let name = crate::prompts::slug(&self.prompt_new_name);
            let ok = !name.is_empty() && !self.prompt_new_text.trim().is_empty();
            if th::primary_button(ui, ok, "Add prompt").clicked() && ok {
                self.prompts.retain(|p| p.name != name);
                self.prompts.push(crate::prompts::Prompt { name, text: self.prompt_new_text.trim().to_string() });
                self.prompt_new_name.clear();
                self.prompt_new_text.clear();
                changed = true;
            }
        });
        if let Some(i) = remove {
            self.prompts.remove(i);
            changed = true;
        }
        if changed {
            crate::prompts::save(&self.prompts);
        }
    }

    fn desktop_card(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        let label = self.desktop.as_ref().map(|d| d.hotkey_label.clone()).unwrap_or_default();
        let err = self.desktop.as_ref().and_then(|d| d.hotkey_error.clone());
        th::card(ui, |ui| {
            th::card_header(ui, "Desktop", |_| {});
            let desc = if !label.is_empty() {
                format!("Press {label} anywhere to open a fresh chat. Takes effect after restart.")
            } else if let Some(e) = &err {
                format!("Could not register the shortcut: {e}")
            } else {
                "Open a fresh chat from anywhere with Alt+Space. Takes effect after restart.".to_string()
            };
            th::card_item(ui, "Quick ask shortcut", &desc, |ui| {
                changed |= th::toggle(ui, &mut self.settings.quick_hotkey).changed();
            });
            th::divider(ui);
            th::card_item(ui, "Tray icon", "Show luxon in the system tray. Takes effect after restart.", |ui| {
                changed |= th::toggle(ui, &mut self.settings.tray_icon).changed();
            });
            th::divider(ui);
            th::card_item(ui, "Close to tray", "The close button hides the window instead of quitting. Quit from the tray menu.", |ui| {
                changed |= th::toggle(ui, &mut self.settings.close_to_tray).changed();
            });
            th::divider(ui);
            th::card_item(ui, "Check for updates", "Look for a newer luxon release on GitHub at startup.", |ui| {
                changed |= th::toggle(ui, &mut self.settings.check_updates).changed();
            });
        });
        if changed {
            store::save_settings(&self.settings);
        }
    }

    fn tab_extensions(&mut self, ui: &mut egui::Ui) {
        let pal = th::ui_palette(ui);
        page_title(
            ui,
            "Extensions",
            "Add-ons that give models new tools or standing instructions. Turn each one on or off.",
        );
        let root = ext::extensions_dir();
        let mut install = false;
        let mut reload = false;
        let mut toggles: Vec<(String, bool)> = Vec::new();
        let mut remove: Option<String> = None;
        let mut confirm: Option<Option<String>> = None;
        ui.horizontal(|ui| {
            if th::primary_button(ui, true, "Install from folder...").clicked() {
                install = true;
            }
            if th::secondary_button(ui, "New prompt extension").clicked() {
                self.ext_new_open = !self.ext_new_open;
            }
            if th::secondary_button(ui, "Open folder").clicked() {
                let _ = std::fs::create_dir_all(&root);
                let _ = std::process::Command::new("explorer").arg(&root).spawn();
            }
            if th::secondary_button(ui, "Reload").on_hover_text("Re-read the extensions folder").clicked() {
                reload = true;
            }
        });
        if let Some((ok, msg)) = self.ext_status.clone() {
            ui.add_space(4.0);
            ui.label(egui::RichText::new(msg).size(12.5).color(if ok { pal.ok } else { pal.err }));
        }
        ui.add_space(6.0);

        if self.ext_new_open {
            let mut create = false;
            th::card(ui, |ui| {
                th::card_header(ui, "New prompt extension", |_| {});
                ui.label(
                    egui::RichText::new("Instructions added to every chat while it's on, e.g. a tone, a language, house rules.")
                        .size(12.0)
                        .color(pal.muted),
                );
                ui.add_space(4.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.ext_new_name)
                        .hint_text("Name, e.g. Hinglish mode")
                        .desired_width(f32::INFINITY),
                );
                ui.add(
                    egui::TextEdit::multiline(&mut self.ext_new_text)
                        .hint_text("Reply in casual Hinglish, short and friendly.")
                        .desired_rows(3)
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal(|ui| {
                    let ok = !self.ext_new_name.trim().is_empty() && !self.ext_new_text.trim().is_empty();
                    if th::primary_button(ui, ok, "Create").clicked() {
                        create = true;
                    }
                    if th::secondary_button(ui, "Cancel").clicked() {
                        self.ext_new_open = false;
                    }
                });
            });
            if create {
                match ext::create_prompt_extension(&root, &self.ext_new_name, &self.ext_new_text) {
                    Ok(m) => {
                        self.ext_status = Some((true, format!("Created {}. It's on.", m.name)));
                        self.ext_new_open = false;
                        self.ext_new_name.clear();
                        self.ext_new_text.clear();
                        reload = true;
                    }
                    Err(e) => self.ext_status = Some((false, e)),
                }
            }
        }

        let exts = self.extensions.clone();
        th::card(ui, |ui| {
            th::card_header(ui, "Built-in", |_| {});
            ui.label(
                egui::RichText::new("Tools that run inside luxon. The model uses them when the \u{1F527} tools chip in the chat box is on.")
                    .size(12.0)
                    .color(pal.muted),
            );
            for (i, e) in exts.iter().filter(|e| e.builtin()).enumerate() {
                if i > 0 {
                    th::divider(ui);
                }
                let mut on = self.ext_enabled(e);
                th::card_item(ui, &e.manifest.name, &e.manifest.description, |ui| {
                    if th::toggle(ui, &mut on).changed() {
                        toggles.push((e.id().to_owned(), on));
                    }
                });
            }
        });

        let installed: Vec<&Extension> = exts.iter().filter(|e| !e.builtin()).collect();
        th::card(ui, |ui| {
            th::card_header(ui, "Installed", |_| {});
            if installed.is_empty() {
                ui.label(
                    egui::RichText::new("None yet. Install a folder with an extension.json, or make a prompt extension above.")
                        .size(12.5)
                        .color(pal.muted),
                );
            }
            for (i, e) in installed.iter().enumerate() {
                if i > 0 {
                    th::divider(ui);
                }
                let m = &e.manifest;
                let kind = match m.kind.as_str() {
                    "mcp" => "Tools (MCP)",
                    _ => "Instructions",
                };
                let mut desc = format!("v{} \u{00B7} {kind}", m.version);
                if !m.author.is_empty() {
                    desc.push_str(&format!(" \u{00B7} by {}", m.author));
                }
                if !m.description.is_empty() {
                    desc.push_str(&format!("\n{}", m.description));
                }
                if m.kind == "mcp" {
                    if let Some(st) = self.mcp_status.get(&e.server_name()) {
                        desc.push_str(&format!("\n{st}"));
                    }
                }
                let mut on = self.ext_enabled(e);
                let asking = self.ext_confirm_remove.as_deref() == Some(e.id());
                th::card_item(ui, &m.name, &desc, |ui| {
                    if asking {
                        if th::danger_button(ui, "Remove").clicked() {
                            remove = Some(e.id().to_owned());
                        }
                        if th::secondary_button(ui, "Keep").clicked() {
                            confirm = Some(None);
                        }
                    } else {
                        if th::toggle(ui, &mut on).changed() {
                            toggles.push((e.id().to_owned(), on));
                        }
                        if ghost_button(ui, "Remove", pal.muted).clicked() {
                            confirm = Some(Some(e.id().to_owned()));
                        }
                    }
                });
            }
        });

        if !self.ext_errors.is_empty() {
            th::card(ui, |ui| {
                th::card_header(ui, "Couldn't load", |_| {});
                for (folder, err) in &self.ext_errors {
                    ui.label(egui::RichText::new(format!("{folder}: {err}")).size(12.5).color(pal.err));
                }
            });
        }

        th::card(ui, |ui| {
            th::card_header(ui, "Make your own", |_| {});
            ui.label(
                egui::RichText::new(
                    "An extension is a folder with an extension.json. \"prompt\" adds instructions; \"mcp\" runs a program \
                     (Python, Node, Go, an .exe...) that speaks MCP over stdio, and its tools go to the model.",
                )
                .size(12.5)
                .color(pal.muted),
            );
            ui.add_space(4.0);
            let sample = "{\n  \"id\": \"my-tools\",\n  \"name\": \"My tools\",\n  \"version\": \"1.0.0\",\n  \"kind\": \"mcp\",\n  \"command\": \"python\",\n  \"args\": [\"server.py\"],\n  \"instructions\": \"optional\"\n}";
            egui::Frame::new()
                .fill(pal.raised)
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(egui::RichText::new(sample).monospace().size(12.0).color(pal.text));
                });
            ui.add_space(4.0);
            ui.label(egui::RichText::new(format!("Folder: {}", root.display())).size(11.5).color(pal.muted));
        });

        for (id, on) in toggles {
            self.set_ext_enabled(&id, on);
        }
        if let Some(c) = confirm {
            self.ext_confirm_remove = c;
        }
        if let Some(id) = remove {
            if let Some(e) = self.extensions.iter().find(|e| e.id() == id).cloned() {
                if e.mcp_config().is_some() {
                    self.mcp.disconnect(&e.server_name());
                    self.mcp_status.remove(&e.server_name());
                }
                match ext::remove(&e) {
                    Ok(()) => {
                        self.settings.extensions.remove(&id);
                        store::save_settings(&self.settings);
                        self.ext_status = Some((true, format!("Removed {}", e.manifest.name)));
                    }
                    Err(err) => self.ext_status = Some((false, err)),
                }
            }
            self.ext_confirm_remove = None;
            reload = true;
        }
        if install {
            if let Some(dir) = rfd::FileDialog::new()
                .set_title("Pick an extension folder (it has an extension.json)")
                .pick_folder()
            {
                match ext::install_from(&dir, &root) {
                    Ok(m) => self.ext_status = Some((true, format!("Installed {} v{}", m.name, m.version))),
                    Err(e) => self.ext_status = Some((false, e)),
                }
                reload = true;
            }
        }
        if reload {
            self.reload_extensions();
        }
    }

    fn tab_appearance(&mut self, ui: &mut egui::Ui) {
        page_title(ui, "Appearance", "Theme and interface size.");
        let mut changed = false;
        th::card(ui, |ui| {
            let theme_name = match self.settings.theme {
                ThemeMode::Dark => "Dark",
                ThemeMode::Light => "Light",
                ThemeMode::System => "System",
            };
            th::card_item(ui, "Theme", "System currently follows dark.", |ui| {
                egui::ComboBox::from_id_salt("theme_pick")
                    .selected_text(theme_name)
                    .show_ui(ui, |ui| {
                        changed |= ui.selectable_value(&mut self.settings.theme, ThemeMode::Dark, "Dark").changed();
                        changed |= ui.selectable_value(&mut self.settings.theme, ThemeMode::Light, "Light").changed();
                        changed |= ui.selectable_value(&mut self.settings.theme, ThemeMode::System, "System").changed();
                    });
            });
            th::divider(ui);
            th::card_item(ui, "Interface size", "Scales text and controls. Applies when you let go.", |ui| {
                let r = ui.add(
                    egui::Slider::new(&mut self.settings.font_scale, 0.8..=1.6)
                        .step_by(0.05)
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
                );
                if r.drag_stopped() || (r.changed() && !r.dragged()) {
                    changed = true;
                }
            });
        });
        if changed {
            store::save_settings(&self.settings);
            self.theme_applied = false;
        }
    }

    /// One remote provider, Jan-style: header with on/off, API key card
    /// (show/copy, fallback keys, test), connection card, models card
    /// (fetch / add / use / remove), and delete for custom providers.
    fn tab_provider(&mut self, ui: &mut egui::Ui) {
        let pal = th::ui_palette(ui);
        let Some(id) = self.prov_sel.clone() else {
            self.tab = SettingsTab::General;
            return;
        };
        let Some(idx) = self.providers.iter().position(|p| p.id == id) else {
            self.prov_sel = None;
            self.tab = SettingsTab::General;
            return;
        };
        let busy = self.prov_busy.contains(&id);
        let status = self.prov_status.get(&id).cloned();
        let cur_p = self.settings.selected_provider.clone();
        let cur_m = self.settings.selected_model.clone();
        let mut changed = false;
        let mut test = false;
        let mut fetch = false;
        let mut use_model: Option<String> = None;
        let mut delete = false;
        let mut copied = false;
        let mut auto_on = false;

        let p = &mut self.providers[idx];
        let had_key = !p.keys().is_empty();

        // ---- Title row ----
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            th::avatar(ui, &p.name, 36.0);
            ui.add_space(4.0);
            ui.vertical(|ui| {
                ui.label(th::strong(&p.name, 22.0));
                let kind = if p.custom { "Custom" } else { "Built-in" };
                ui.label(th::muted(ui, format!("{} \u{00B7} {kind}", p.format_label())));
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if th::toggle(ui, &mut p.active)
                    .on_hover_text("Show this provider's models in the chat model picker")
                    .changed()
                {
                    changed = true;
                }
                ui.label(th::muted(ui, if p.active { "On" } else { "Off" }));
            });
        });
        ui.add_space(14.0);

        // ---- API key ----
        th::card(ui, |ui| {
            let explore = p.explore_url.clone();
            th::card_header(ui, "API key", |ui| {
                if !explore.is_empty() {
                    ui.hyperlink_to(egui::RichText::new("Get a key \u{2197}").size(13.0), &explore);
                }
            });
            let local = p.is_local();
            let note = if local {
                "This is a local server, so a key is optional."
            } else {
                "Encrypted on this machine with Windows DPAPI (only your Windows account can read it) and only sent to this provider."
            };
            ui.label(th::muted(ui, note));
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let w = (ui.available_width() - 72.0).max(120.0);
                let hint = if local { "Optional" } else { "Paste your API key" };
                changed |= ui
                    .add(
                        egui::TextEdit::singleline(&mut p.api_key)
                            .password(!self.prov_show_key)
                            .hint_text(hint)
                            .desired_width(w)
                            .margin(egui::Margin::symmetric(10, 7)),
                    )
                    .changed();
                let eye_tip = if self.prov_show_key { "Hide key" } else { "Show key" };
                if th::icon_button(ui, "\u{1F441}", eye_tip).clicked() {
                    self.prov_show_key = !self.prov_show_key;
                }
                if th::icon_button(ui, "\u{1F4CB}", "Copy key").clicked() && !p.api_key.is_empty() {
                    ui.ctx().copy_text(p.api_key.clone());
                    copied = true;
                }
            });

            // Fallback keys (Jan's "Advanced").
            ui.add_space(6.0);
            let n_extra = p.extra_keys.iter().filter(|k| !k.trim().is_empty()).count();
            let arrow = if self.prov_advanced { "\u{25BE}" } else { "\u{25B8}" };
            let label = if n_extra > 0 {
                format!("{arrow}  Fallback keys ({n_extra})")
            } else {
                format!("{arrow}  Fallback keys")
            };
            if ui
                .add(egui::Button::new(th::mid(label, 13.0).color(pal.muted)).frame(false))
                .clicked()
            {
                self.prov_advanced = !self.prov_advanced;
            }
            if self.prov_advanced {
                ui.label(th::muted(
                    ui,
                    "Tried in order when a key is rejected or rate-limited (401 / 402 / 403 / 429).",
                ));
                let mut rm: Option<usize> = None;
                for (i, k) in p.extra_keys.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        let w = (ui.available_width() - 40.0).max(120.0);
                        changed |= ui
                            .add(
                                egui::TextEdit::singleline(k)
                                    .password(!self.prov_show_key)
                                    .hint_text(format!("Fallback key {}", i + 1))
                                    .desired_width(w)
                                    .margin(egui::Margin::symmetric(10, 6)),
                            )
                            .changed();
                        if th::icon_button(ui, "\u{2715}", "Remove key").clicked() {
                            rm = Some(i);
                        }
                    });
                }
                if let Some(i) = rm {
                    p.extra_keys.remove(i);
                    changed = true;
                }
                if th::secondary_button(ui, "+ Add key").clicked() {
                    p.extra_keys.push(String::new());
                }
            }

            ui.add_space(10.0);
            th::divider(ui);
            ui.add_space(10.0);
            let can = local || !p.keys().is_empty();
            ui.horizontal(|ui| {
                let r = ui.add_enabled_ui(can && !busy, |ui| th::secondary_button(ui, "Test connection"));
                if r.inner.clicked() {
                    test = true;
                }
                if busy {
                    ui.add(egui::Spinner::new().size(16.0));
                    ui.label(th::muted(ui, "Checking..."));
                } else if !can {
                    ui.label(th::muted(ui, "Add a key first."));
                }
            });
            if let (false, Some((ok, msg))) = (busy, &status) {
                let (icon, color) = if *ok { ("\u{2714}", pal.ok) } else { ("\u{2716}", pal.err) };
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(egui::RichText::new(format!("{icon}  {msg}")).size(13.0).color(color))
                        .wrap(),
                );
            }
        });

        // ---- Connection ----
        th::card(ui, |ui| {
            th::card_header(ui, "Connection", |_| {});
            let desc = if p.is_anthropic() {
                "Messages API root; luxon calls {base}/messages."
            } else {
                "OpenAI-compatible root, usually ending in /v1."
            };
            th::card_item(ui, "Base URL", desc, |ui| {
                changed |= ui
                    .add(
                        egui::TextEdit::singleline(&mut p.base_url)
                            .desired_width(300.0)
                            .margin(egui::Margin::symmetric(10, 6)),
                    )
                    .changed();
            });
            if !crate::providers::valid_url(&p.base_url) {
                ui.label(
                    egui::RichText::new("Base URL must start with http:// or https://")
                        .size(12.0)
                        .color(pal.err),
                );
            }
            if p.custom {
                th::divider(ui);
                let fmt = p.format_label();
                th::card_item(ui, "API format", "How luxon talks to this server.", |ui| {
                    egui::ComboBox::from_id_salt("prov_fmt")
                        .selected_text(fmt)
                        .show_ui(ui, |ui| {
                            changed |= ui
                                .selectable_value(&mut p.api_type, "openai".to_owned(), "OpenAI-compatible")
                                .changed();
                            changed |= ui
                                .selectable_value(&mut p.api_type, "anthropic".to_owned(), "Anthropic-compatible")
                                .changed();
                        });
                });
            }
        });

        // ---- Models ----
        th::card(ui, |ui| {
            let n = p.models.len();
            let can = p.is_local() || !p.keys().is_empty();
            th::card_header(ui, &format!("Models ({n})"), |ui| {
                if th::icon_button(ui, "+", "Add a model by id").clicked() {
                    self.prov_adding = !self.prov_adding;
                }
                if busy {
                    ui.add(egui::Spinner::new().size(16.0));
                } else {
                    let r = ui.add_enabled_ui(can, |ui| {
                        th::icon_button(ui, "\u{1F504}", "Fetch the model list from the provider")
                    });
                    if r.inner.clicked() {
                        fetch = true;
                    }
                }
            });
            ui.label(th::muted(
                ui,
                "These show in the chat model picker. \u{1F504} pulls the list from the provider; + adds one by id.",
            ));
            if self.prov_adding {
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 96.0).max(120.0);
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut self.prov_new_model)
                            .hint_text("Model id, e.g. gpt-4o-mini")
                            .desired_width(w)
                            .margin(egui::Margin::symmetric(10, 6)),
                    );
                    let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let m = self.prov_new_model.trim().to_owned();
                    let add = th::primary_button(ui, !m.is_empty(), "Add").clicked() || enter;
                    if add && !m.is_empty() {
                        if !p.models.contains(&m) {
                            p.models.insert(0, m);
                            changed = true;
                        }
                        self.prov_new_model.clear();
                    }
                });
            }
            if n > 8 {
                ui.add_space(8.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.prov_model_filter)
                        .hint_text("\u{1F50D} Filter models")
                        .desired_width(f32::INFINITY)
                        .margin(egui::Margin::symmetric(10, 6)),
                );
            }
            ui.add_space(6.0);
            if n == 0 {
                ui.add_space(6.0);
                ui.label(th::muted(
                    ui,
                    "No models yet. Click \u{1F504} to fetch them, or + to add one by id.",
                ));
            }
            let f = self.prov_model_filter.trim().to_lowercase();
            let mut remove: Option<usize> = None;
            let mut first = true;
            for (mi, m) in p.models.iter().enumerate() {
                if !f.is_empty() && !m.to_lowercase().contains(&f) {
                    continue;
                }
                if !first {
                    th::divider(ui);
                }
                first = false;
                let in_use = cur_p == id && &cur_m == m;
                ui.horizontal(|ui| {
                    ui.set_min_height(36.0);
                    ui.label(th::mid(m.as_str(), 14.0));
                    if in_use {
                        pill(ui, "In use", pal.ok);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if th::icon_button(ui, "\u{1F5D1}", "Remove model").clicked() {
                            remove = Some(mi);
                        }
                        if !in_use && th::secondary_button(ui, "Use").clicked() {
                            use_model = Some(m.clone());
                        }
                    });
                });
            }
            if let Some(mi) = remove {
                p.models.remove(mi);
                changed = true;
            }
        });

        // ---- Danger zone (custom only) ----
        if p.custom {
            th::card(ui, |ui| {
                th::card_item(ui, "Delete provider", "Removes this provider and its keys from luxon.", |ui| {
                    if self.prov_confirm_delete {
                        if th::danger_button(ui, "Yes, delete").clicked() {
                            delete = true;
                        }
                        if th::secondary_button(ui, "Cancel").clicked() {
                            self.prov_confirm_delete = false;
                        }
                    } else if th::danger_button(ui, "Delete").clicked() {
                        self.prov_confirm_delete = true;
                    }
                });
            });
        }

        // Pasting the first key into an "off" provider turns it on.
        if !had_key && !p.keys().is_empty() && !p.active {
            p.active = true;
            changed = true;
            auto_on = true;
        }
        let pname = p.name.clone();

        if changed {
            store::save_providers(&self.providers);
        }
        if auto_on {
            self.show_toast(format!("{pname} is on. Its models now show in the picker."));
        }
        if copied {
            self.show_toast("API key copied");
        }
        if test {
            self.prov_job(&id, false);
        }
        if fetch {
            self.prov_job(&id, true);
        }
        if let Some(m) = use_model {
            if let Some(pp) = self.providers.iter_mut().find(|x| x.id == id) {
                if !pp.active {
                    pp.active = true;
                    store::save_providers(&self.providers);
                }
            }
            self.settings.selected_provider = id.clone();
            self.settings.selected_model = m.clone();
            store::save_settings(&self.settings);
            self.show_toast(format!("Now chatting with {m} ({pname})"));
        }
        if delete {
            self.providers.retain(|x| x.id != id);
            if self.settings.selected_provider == id {
                self.settings.selected_provider.clear();
                self.settings.selected_model.clear();
                store::save_settings(&self.settings);
            }
            store::save_providers(&self.providers);
            self.prov_status.remove(&id);
            self.prov_sel = None;
            self.prov_confirm_delete = false;
            self.tab = SettingsTab::General;
            self.show_toast(format!("Deleted {pname}"));
        }
    }

    /// Open one provider's settings page.
    fn select_provider(&mut self, id: String) {
        if id == "local" {
            self.tab = SettingsTab::Models;
            return;
        }
        if self.prov_sel.as_deref() != Some(id.as_str()) {
            self.prov_show_key = false;
            self.prov_confirm_delete = false;
            self.prov_adding = false;
            self.prov_new_model.clear();
            self.prov_model_filter.clear();
        }
        self.prov_sel = Some(id);
        self.tab = SettingsTab::Provider;
    }

    /// Background /models call for a provider: a connection test, or a fetch
    /// that merges new chat-model ids into the provider's list.
    fn prov_job(&mut self, id: &str, fetch: bool) {
        let Some(p) = self.providers.iter().find(|p| p.id == id) else {
            return;
        };
        let (base, keys, anth) = (p.base_url.clone(), p.keys(), p.is_anthropic());
        let tx = self.prov_tx.clone();
        let pid = id.to_owned();
        self.prov_busy.insert(pid.clone());
        std::thread::spawn(move || {
            let r = crate::provider_api::list_models(&base, &keys, anth);
            let _ = tx.send(if fetch { ProvMsg::Fetch(pid, r) } else { ProvMsg::Test(pid, r) });
        });
    }

    fn prov_poll(&mut self, ctx: &egui::Context) {
        let mut save = false;
        let mut toasts: Vec<String> = Vec::new();
        while let Ok(msg) = self.prov_rx.try_recv() {
            match msg {
                ProvMsg::Test(id, res) => {
                    self.prov_busy.remove(&id);
                    let st = match res {
                        Ok(ids) => (true, format!("Connected \u{00B7} {} models available", ids.len())),
                        Err(e) => (false, e),
                    };
                    self.prov_status.insert(id, st);
                }
                ProvMsg::Fetch(id, res) => {
                    self.prov_busy.remove(&id);
                    match res {
                        Ok(ids) => {
                            let total = ids.len();
                            if let Some(p) = self.providers.iter_mut().find(|p| p.id == id) {
                                let mut added = 0;
                                for m in ids.into_iter().filter(|m| crate::provider_api::is_chat_model(m)) {
                                    if !p.models.contains(&m) {
                                        p.models.push(m);
                                        added += 1;
                                    }
                                }
                                if added > 0 {
                                    save = true;
                                    toasts.push(format!("Added {added} new model(s) from {}", p.name));
                                } else {
                                    toasts.push(
                                        "No new models found. All available models are already added."
                                            .to_owned(),
                                    );
                                }
                            }
                            self.prov_status
                                .insert(id, (true, format!("Connected \u{00B7} {total} models available")));
                        }
                        Err(e) => {
                            toasts.push("Couldn't fetch models. See the API key card for details.".to_owned());
                            self.prov_status.insert(id, (false, e));
                        }
                    }
                }
            }
            ctx.request_repaint();
        }
        if save {
            store::save_providers(&self.providers);
        }
        for t in toasts {
            self.show_toast(t);
        }
        if !self.prov_busy.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), self.now + 3.5));
    }

    fn toast_overlay(&mut self, ctx: &egui::Context) {
        let Some((msg, until)) = self.toast.clone() else {
            return;
        };
        if self.now > until {
            self.toast = None;
            return;
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(250));
        egui::Area::new(egui::Id::new("luxon_toast"))
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -28.0))
            .order(egui::Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                let pal = th::ui_palette(ui);
                egui::Frame::new()
                    .fill(pal.raised)
                    .stroke(egui::Stroke::new(1.0, pal.border))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::symmetric(14, 9))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new(msg).size(13.0).color(pal.text));
                    });
            });
    }

    fn open_add_dialog(&mut self) {
        self.add_open = true;
        self.add_name.clear();
        self.add_url.clear();
        self.add_key.clear();
        self.add_key_url.clear();
        self.add_type = "openai".to_owned();
    }

    /// Jan's "Add Custom Provider" dialog plus quick-fill presets.
    fn add_provider_modal(&mut self, ctx: &egui::Context) {
        if !self.add_open {
            return;
        }
        let mut create = false;
        let mut cancel = false;
        let mp = th::palette(self.settings.theme);
        let frame = egui::Frame::new()
            .fill(mp.surface)
            .stroke(egui::Stroke::new(1.0, mp.border))
            .corner_radius(egui::CornerRadius::same(14))
            .inner_margin(egui::Margin::same(22));
        let resp = egui::Modal::new(egui::Id::new("add_provider")).frame(frame).show(ctx, |ui| {
            let pal = th::ui_palette(ui);
            ui.set_width(460.0);
            ui.label(th::strong("Add a provider", 19.0));
            ui.add_space(2.0);
            ui.label(th::muted(
                ui,
                "Any OpenAI-compatible server works: OpenRouter, Ollama, LM Studio, vLLM, your own gateway.",
            ));
            ui.add_space(12.0);
            ui.label(th::mid("Quick fill", 13.0).color(pal.muted));
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                for pr in crate::providers::presets() {
                    let on = self.add_name == pr.name && self.add_url == pr.base_url;
                    if ui
                        .add(
                            egui::Button::new(egui::RichText::new(pr.name).size(13.0))
                                .selected(on)
                                .corner_radius(egui::CornerRadius::same(12)),
                        )
                        .clicked()
                    {
                        self.add_name = pr.name.to_owned();
                        self.add_url = pr.base_url.to_owned();
                        self.add_type = pr.api_type.to_owned();
                        self.add_key_url = pr.key_url.to_owned();
                    }
                }
            });
            ui.add_space(12.0);
            ui.label(th::mid("Name", 13.0));
            ui.add(
                egui::TextEdit::singleline(&mut self.add_name)
                    .hint_text("e.g. My vLLM box")
                    .desired_width(f32::INFINITY)
                    .margin(egui::Margin::symmetric(10, 7)),
            );
            ui.add_space(10.0);
            ui.label(th::mid("API format", 13.0));
            ui.horizontal(|ui| {
                ui.radio_value(&mut self.add_type, "openai".to_owned(), "OpenAI-compatible");
                ui.add_space(8.0);
                ui.radio_value(&mut self.add_type, "anthropic".to_owned(), "Anthropic-compatible");
            });
            ui.add_space(10.0);
            ui.label(th::mid("Base URL", 13.0));
            ui.add(
                egui::TextEdit::singleline(&mut self.add_url)
                    .hint_text("https://api.example.com/v1")
                    .desired_width(f32::INFINITY)
                    .margin(egui::Margin::symmetric(10, 7)),
            );
            let url_ok = crate::providers::valid_url(&self.add_url);
            let base = crate::providers::normalize_url(&self.add_url);
            if !self.add_url.trim().is_empty() && !url_ok {
                ui.label(
                    egui::RichText::new("Must start with http:// or https://")
                        .size(12.0)
                        .color(pal.err),
                );
            } else if url_ok {
                let tail = if self.add_type == "anthropic" { "/messages" } else { "/chat/completions" };
                ui.label(th::muted(ui, format!("Chat requests go to {base}{tail}")));
            }
            ui.add_space(10.0);
            let local = crate::providers::is_local_url(&self.add_url);
            ui.horizontal(|ui| {
                ui.label(th::mid("API key", 13.0));
                if local {
                    ui.label(th::muted(ui, "optional for local servers"));
                }
                if !self.add_key_url.is_empty() {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.hyperlink_to(egui::RichText::new("Get a key \u{2197}").size(13.0), &self.add_key_url);
                    });
                }
            });
            ui.add(
                egui::TextEdit::singleline(&mut self.add_key)
                    .password(true)
                    .hint_text(if local { "Not needed for local servers" } else { "Paste your API key" })
                    .desired_width(f32::INFINITY)
                    .margin(egui::Margin::symmetric(10, 7)),
            );
            ui.add_space(16.0);
            let ok = !self.add_name.trim().is_empty()
                && url_ok
                && (local || !self.add_key.trim().is_empty());
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if th::primary_button(ui, ok, "Create").clicked() {
                        create = true;
                    }
                    if th::secondary_button(ui, "Cancel").clicked() {
                        cancel = true;
                    }
                    if !ok {
                        let why = if self.add_name.trim().is_empty() {
                            "Give it a name"
                        } else if !url_ok {
                            "Enter a valid base URL"
                        } else {
                            "Paste an API key"
                        };
                        ui.label(th::muted(ui, why));
                    }
                });
            });
            if ok && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                create = true;
            }
        });
        if resp.should_close() {
            cancel = true;
        }
        if create {
            let name = self.add_name.trim().to_owned();
            let url = crate::providers::normalize_url(&self.add_url);
            let id = crate::providers::slug(&name, &self.providers);
            let mut p = Provider::custom(&id, &name, &url, &self.add_type, &self.add_key);
            p.explore_url = self.add_key_url.clone();
            self.providers.push(p);
            store::save_providers(&self.providers);
            self.add_open = false;
            self.view = View::Settings;
            self.select_provider(id.clone());
            self.prov_job(&id, true);
            self.show_toast(format!("Added {name}. Fetching its models..."));
        } else if cancel {
            self.add_open = false;
        }
    }

    fn tab_models(&mut self, ui: &mut egui::Ui) {
        ui.heading("Local Models");
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(
                "luxon runs GGUF models locally. llama.cpp uses a managed llama-server                  subprocess (same engine as Jan); mistral.rs runs in-process (opt-in build).                  Drop .gguf files in the models folder, then pick one.",
            )
            .weak(),
        );
        ui.add_space(10.0);

        let mut changed = false;
        ui.label("Models folder");
        ui.horizontal(|ui| {
            changed |= ui
                .add(
                    egui::TextEdit::singleline(&mut self.settings.models_dir)
                        .desired_width(380.0)
                        .hint_text(store::models_dir("").display().to_string()),
                )
                .changed();
            if ui.button("Rescan").clicked() {
                changed = true;
            }
        });
        ui.monospace(store::models_dir(&self.settings.models_dir).display().to_string());

        ui.add_space(8.0);
        ui.label("llama-server binary");
        changed |= ui
            .add(
                egui::TextEdit::singleline(&mut self.settings.llama_bin)
                    .desired_width(380.0)
                    .hint_text(store::llama_bin("").display().to_string()),
            )
            .changed();
        let bin = store::llama_bin(&self.settings.llama_bin);
        let (badge, color) = if bin.exists() {
            ("found", egui::Color32::from_rgb(120, 200, 120))
        } else {
            ("missing", egui::Color32::from_rgb(220, 140, 120))
        };
        ui.horizontal(|ui| {
            ui.monospace(bin.display().to_string());
            ui.colored_label(color, badge);
        });

        ui.add_space(12.0);
        ui.separator();
        ui.horizontal(|ui| {
            ui.label("Default local engine");
            let before = self.settings.default_local_engine;
            egui::ComboBox::from_id_salt("default_local_engine")
                .selected_text(self.settings.default_local_engine.label())
                .show_ui(ui, |ui| {
                    for e in crate::model::LocalEngine::ALL {
                        ui.selectable_value(
                            &mut self.settings.default_local_engine,
                            e,
                            e.label(),
                        );
                    }
                });
            if before != self.settings.default_local_engine {
                changed = true;
            }
        });
        ui.label(
            egui::RichText::new(
                "Used for any model without its own engine override below.",
            )
            .small()
            .weak(),
        );

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Available models").strong());
            if ui.small_button("refresh").clicked() {
                changed = true;
            }
        });
        ui.add_space(4.0);
        if self.local_models.is_empty() {
            crate::theme::empty_state(
                ui,
                "\u{1F4E6}",
                "No local models yet",
                "Download a GGUF from the Model Hub, or set your models folder above.",
            );
        } else {
            let selected = if self.settings.selected_provider == "local" {
                self.settings.selected_model.clone()
            } else {
                String::new()
            };
            let mut pick: Option<String> = None;
            let mut del: Option<String> = None;
            let rows: Vec<(String, String, u64)> = self
                .local_models
                .iter()
                .map(|lm| (lm.name.clone(), lm.path.clone(), lm.size_bytes))
                .collect();
            let default_engine = self.settings.default_local_engine;
            for (name, path, size_bytes) in rows {
                let is_sel = path == selected;
                let gb = size_bytes as f64 / 1_073_741_824.0;
                let fit = self.fit_label(size_bytes);
                let label = format!("{}  ({:.2} GB){}", name, gb, fit);
                ui.horizontal(|ui| {
                    if ui.selectable_label(is_sel, label).clicked() {
                        pick = Some(path.clone());
                    }
                    ui.with_layout(
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            if ui
                                .small_button("delete")
                                .on_hover_text("Delete this .gguf file from disk")
                                .clicked()
                            {
                                del = Some(path.clone());
                            }
                            // Per-model engine override.
                            let mut eng = self
                                .settings
                                .model_engines
                                .get(&path)
                                .copied()
                                .unwrap_or(default_engine);
                            let before = eng;
                            egui::ComboBox::from_id_salt(format!("eng_{path}"))
                                .selected_text(eng.label())
                                .width(96.0)
                                .show_ui(ui, |ui| {
                                    for e in crate::model::LocalEngine::ALL {
                                        ui.selectable_value(&mut eng, e, e.label());
                                    }
                                });
                            if eng != before {
                                if eng == default_engine {
                                    self.settings.model_engines.remove(&path);
                                } else {
                                    self.settings.model_engines.insert(path.clone(), eng);
                                }
                                changed = true;
                            }
                        },
                    );
                });
            }
            if let Some(path) = pick {
                self.settings.selected_provider = "local".to_owned();
                self.settings.selected_model = path;
                changed = true;
            }
            if let Some(path) = del {
                let _ = store::delete_model(&path);
                if self.settings.selected_model == path {
                    self.settings.selected_provider.clear();
                    self.settings.selected_model.clear();
                }
                changed = true;
            }
        }

        ui.add_space(12.0);
        ui.separator();
        // Server status + controls.
        let (running, model) = {
            match self.llama.lock() {
                Ok(mut m) => (m.is_running(), m.running_model().map(|s| s.to_owned())),
                Err(_) => (false, None),
            }
        };
        ui.horizontal(|ui| {
            ui.label("llama-server:");
            if running {
                ui.colored_label(
                    egui::Color32::from_rgb(120, 200, 120),
                    format!("running ({})", model.as_deref().map(local_label).unwrap_or_default()),
                );
                if ui.button("Stop").clicked() {
                    if let Ok(mut m) = self.llama.lock() {
                        m.stop();
                    }
                }
            } else {
                ui.colored_label(egui::Color32::GRAY, "stopped");
            }
        });

        if changed {
            store::save_settings(&self.settings);
            self.refresh_local_models();
        }
    }

    fn tab_parameters(&mut self, ui: &mut egui::Ui) {
        ui.heading("Model Parameters");
        ui.add_space(8.0);
        let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
        ui.label(
            egui::RichText::new(format!("for assistant: {}", self.assistants[idx].name))
                .weak(),
        );
        ui.add_space(4.0);
        let p = &mut self.assistants[idx].parameters;
        let mut changed = false;
        changed |= ui
            .add(egui::Slider::new(&mut p.temperature, 0.0..=2.0).text("temperature"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut p.top_p, 0.0..=1.0).text("top_p"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut p.top_k, 0..=100).text("top_k"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut p.repeat_penalty, 0.8..=2.0).text("repeat_penalty"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut p.max_tokens, 64..=8192).text("max_tokens"))
            .changed();
        if changed {
            store::save_assistant(&self.assistants[idx]);
        }
    }

    fn tab_assistant(&mut self, ui: &mut egui::Ui) {
        ui.heading("Assistants");
        ui.add_space(8.0);
        // Row of actions.
        let mut save_idx: Option<usize> = None;
        let mut delete_id: Option<String> = None;
        ui.horizontal(|ui| {
            if ui.button("+  New").clicked() {
                let mut a = Assistant::default();
                a.id = uuid::Uuid::new_v4().simple().to_string();
                a.name = "new assistant".to_owned();
                a.instructions = "You are a helpful assistant.".to_owned();
                store::save_assistant(&a);
                self.assistants.push(a);
                self.active_asst = self.assistants.len() - 1;
            }
            let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
            let can_delete = self.assistants.len() > 1 && self.assistants[idx].id != "luxon";
            if ui
                .add_enabled(can_delete, egui::Button::new("Delete"))
                .clicked()
            {
                delete_id = Some(self.assistants[idx].id.clone());
            }
        });
        ui.separator();
        // Picker.
        let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
        egui::ComboBox::from_id_salt("asst_picker")
            .selected_text(self.assistants[idx].name.clone())
            .show_ui(ui, |ui| {
                for (i, a) in self.assistants.iter().enumerate() {
                    ui.selectable_value(&mut self.active_asst, i, a.name.clone());
                }
            });
        ui.add_space(8.0);
        let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
        let mut changed = false;
        ui.label("Name");
        changed |= ui
            .text_edit_singleline(&mut self.assistants[idx].name)
            .changed();
        ui.add_space(6.0);
        ui.label("Description");
        changed |= ui
            .text_edit_singleline(&mut self.assistants[idx].description)
            .changed();
        ui.add_space(6.0);
        ui.label("System prompt (instructions)");
        changed |= ui
            .add(
                egui::TextEdit::multiline(&mut self.assistants[idx].instructions)
                    .desired_rows(8)
                    .desired_width(f32::INFINITY),
            )
            .changed();
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new("{{current_date}} expands to today's date.").weak().small(),
        );
        if changed {
            save_idx = Some(idx);
        }
        if let Some(i) = save_idx {
            store::save_assistant(&self.assistants[i]);
        }
        if let Some(id) = delete_id {
            store::delete_assistant(&id);
            self.assistants.retain(|a| a.id != id);
            self.active_asst = 0;
        }
    }

    fn tab_engine(&mut self, ui: &mut egui::Ui) {
        let pal = th::ui_palette(ui);
        page_title(ui, "Engine", "How local GGUF models run: the llama.cpp runtime, context size and memory.");
        let mut changed = false;

        // ---- Runtime ----
        let bin = store::llama_bin(&self.settings.llama_bin);
        let have = bin.exists();
        let mut install = false;
        let mut cancel = false;
        th::card(ui, |ui| {
            th::card_header(ui, "llama.cpp runtime", |_| {});
            let desc = if have {
                format!("Installed: {}", bin.display())
            } else {
                "Not installed. Download the build for your hardware (about 200 MB for CUDA).".to_string()
            };
            th::card_item(ui, "Build", &desc, |ui| {
                egui::ComboBox::from_id_salt("rt_variant")
                    .selected_text(self.runtime_variant.label())
                    .show_ui(ui, |ui| {
                        for v in crate::runtime::Variant::ALL {
                            ui.selectable_value(&mut self.runtime_variant, v, v.label());
                        }
                    });
            });
            if let Some(job) = &self.runtime_job {
                th::divider(ui);
                let stage = job.stage.lock().map(|g| g.clone()).unwrap_or_default();
                ui.label(th::muted(ui, stage));
                let done = job.done_bytes.load(std::sync::atomic::Ordering::Relaxed);
                let bar = egui::ProgressBar::new(job.fraction().unwrap_or(0.0))
                    .text(format!("{:.0} MB", done as f64 / 1_048_576.0));
                ui.add(bar);
                if th::secondary_button(ui, "Cancel").clicked() {
                    cancel = true;
                }
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
            } else {
                th::divider(ui);
                ui.horizontal(|ui| {
                    let label = if have { "Download latest" } else { "Download" };
                    if th::primary_button(ui, true, label).clicked() {
                        install = true;
                    }
                    ui.label(th::muted(ui, "From github.com/ggml-org/llama.cpp releases."));
                });
            }
        });
        if install {
            self.runtime_job = Some(crate::runtime::start_install(self.runtime_variant, store::data_root()));
        }
        if cancel {
            if let Some(j) = &self.runtime_job {
                j.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }

        // ---- Context ----
        let local = self.settings.selected_provider == "local" && !self.settings.selected_model.is_empty();
        let info = if local { self.gguf_info(&self.settings.selected_model.clone()) } else { None };
        let vram = self.vram_bytes();
        let gpu = self.gpu.lock().ok().and_then(|g| g.clone());
        let mut fit_max: Option<u32> = None;
        th::card(ui, |ui| {
            th::card_header(ui, "Context", |_| {});
            let train = info.as_ref().map(|i| i.ctx_train).filter(|&c| c > 0).unwrap_or(131072);
            let desc = match &info {
                Some(i) => format!("Tokens the model can see at once. This model was trained for up to {}.", fmt_k(i.ctx_train)),
                None => "Tokens the model can see at once. Pick a local model to see its limit.".to_string(),
            };
            th::card_item(ui, "Context size", &desc, |ui| {
                let max = train.max(2048);
                changed |= ui
                    .add(egui::Slider::new(&mut self.settings.ctx_size, 2048..=max).logarithmic(true).step_by(1024.0))
                    .changed();
            });
            th::divider(ui);
            th::card_item(
                ui,
                "KV cache type",
                "q8_0 halves the memory the context uses with almost no quality loss; q4_0 quarters it.",
                |ui| {
                    egui::ComboBox::from_id_salt("kv_type")
                        .selected_text(self.settings.kv_cache.clone())
                        .show_ui(ui, |ui| {
                            for k in ["f16", "q8_0", "q4_0"] {
                                changed |= ui.selectable_value(&mut self.settings.kv_cache, k.to_string(), k).changed();
                            }
                        });
                },
            );
            if let Some(i) = &info {
                th::divider(ui);
                let kv = i.kv_bytes(self.settings.ctx_size, &self.settings.kv_cache);
                let need = i.file_bytes + kv + 700 * 1_048_576;
                let gb = |b: u64| b as f64 / 1_073_741_824.0;
                let line = match vram {
                    Some(v) => format!(
                        "Model {:.1} GB + context {:.1} GB + buffers 0.7 GB = {:.1} GB of {:.1} GB VRAM",
                        gb(i.file_bytes), gb(kv), gb(need), gb(v)
                    ),
                    None => format!("Model {:.1} GB + context {:.1} GB (no NVIDIA GPU found)", gb(i.file_bytes), gb(kv)),
                };
                let over = vram.map_or(false, |v| need > v);
                th::card_item(ui, "Memory estimate", &line, |ui| {
                    if let Some(v) = vram {
                        let extra = store::find_mmproj(&self.settings.selected_model)
                            .and_then(|m| std::fs::metadata(m).ok())
                            .map(|m| m.len())
                            .unwrap_or(0);
                        let m = i.max_ctx_for(v, extra, &self.settings.kv_cache);
                        if th::secondary_button(ui, &format!("Max that fits ({})", fmt_k(m))).clicked() && m >= 2048 {
                            fit_max = Some(m);
                        }
                    }
                });
                if over {
                    ui.label(egui::RichText::new("Won't fit fully on the GPU: expect slower replies, or lower the context / use q8_0.").color(pal.warn).size(12.0));
                }
            }
            th::divider(ui);
            th::card_item(
                ui,
                "Auto-compact",
                "When a chat reaches 80% of the context, summarize older messages so it can keep going.",
                |ui| {
                    changed |= th::toggle(ui, &mut self.settings.auto_compact).changed();
                },
            );
        });
        if let Some(m) = fit_max {
            self.settings.ctx_size = m;
            changed = true;
        }

        // ---- Hardware ----
        th::card(ui, |ui| {
            th::card_header(ui, "Hardware", |_| {});
            let gdesc = match &gpu {
                Some(g) => format!("{}: {} / {} MB in use", g.name, g.used_mb, g.total_mb),
                None => "No NVIDIA GPU detected.".to_string(),
            };
            th::card_item(ui, "GPU layers", &format!("-1 puts every layer on the GPU. {gdesc}"), |ui| {
                changed |= ui.add(egui::Slider::new(&mut self.settings.gpu_layers, -1..=100)).changed();
            });
            th::divider(ui);
            th::card_item(ui, "CPU threads", "-1 picks automatically.", |ui| {
                changed |= ui.add(egui::Slider::new(&mut self.settings.threads, -1..=64)).changed();
            });
            th::divider(ui);
            th::card_item(
                ui,
                "Unload when idle",
                "Stop the local model after this many idle minutes to free VRAM (0 = never).",
                |ui| {
                    changed |= ui.add(egui::Slider::new(&mut self.settings.unload_after_min, 0..=120).suffix(" min")).changed();
                },
            );
            th::divider(ui);
            let running = self.llama.lock().map(|mut l| l.is_running()).unwrap_or(false);
            th::card_item(
                ui,
                "Loaded model",
                if running { "llama-server is running." } else { "Nothing loaded." },
                |ui| {
                    if running && th::secondary_button(ui, "Unload now").clicked() {
                        if let Ok(mut l) = self.llama.lock() {
                            l.stop();
                        }
                    }
                },
            );
        });
        if changed {
            store::save_settings(&self.settings);
        }
    }

    fn tab_server(&mut self, ui: &mut egui::Ui) {
        ui.heading("Local API Server");
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(
                "Serve the currently selected model over an OpenAI-compatible HTTP API on                  localhost, so other apps can use luxon as their backend. Endpoints:                  GET /v1/models and POST /v1/chat/completions (streaming supported).",
            )
            .weak(),
        );
        ui.add_space(10.0);

        let running = self.server.is_running();
        ui.horizontal(|ui| {
            ui.label("Port");
            ui.add_enabled(
                !running,
                egui::TextEdit::singleline(&mut self.server_port).desired_width(80.0),
            );
            if running {
                if ui.button("Stop").clicked() {
                    self.server.stop();
                }
            } else if ui.button("Start").clicked() {
                let port: u16 = self.server_port.trim().parse().unwrap_or(1337);
                self.server_port = port.to_string();
                if let Ok(mut c) = self.server_cfg.lock() {
                    *c = self.engine_config();
                }
                let _ = self.server.start(
                    port,
                    self.server_cfg.clone(),
                    self.llama.clone(),
                );
            }
        });

        ui.add_space(8.0);
        if running {
            let base = format!("http://127.0.0.1:{}", self.server.port());
            ui.horizontal(|ui| {
                ui.colored_label(egui::Color32::from_rgb(120, 200, 120), "running");
                ui.monospace(format!("{base}/v1"));
            });
            ui.add_space(8.0);
            ui.label(egui::RichText::new("Serving model").strong());
            ui.monospace(self.engine_label());
            ui.add_space(8.0);
            ui.label(egui::RichText::new("Try it").strong());
            let curl = format!(
                "curl {base}/v1/chat/completions -H \"Content-Type: application/json\" -d \"{{\\\"messages\\\":[{{\\\"role\\\":\\\"user\\\",\\\"content\\\":\\\"hi\\\"}}]}}\"",
            );
            ui.horizontal(|ui| {
                if ui.small_button("copy").clicked() {
                    ui.ctx().copy_text(curl.clone());
                }
                ui.add(
                    egui::Label::new(egui::RichText::new(&curl).monospace().small()).wrap(),
                );
            });
        } else {
            ui.colored_label(egui::Color32::from_rgb(180, 180, 180), "stopped");
            if let Some(e) = self.server.last_error() {
                ui.add_space(6.0);
                ui.colored_label(egui::Color32::from_rgb(220, 140, 120), e);
            }
        }
    }

    fn tab_tools(&mut self, ui: &mut egui::Ui) {
        use crate::theme::space;
        ui.heading("Tools (MCP)");
        ui.label(
            egui::RichText::new(
                "Connect Model Context Protocol servers to give the model tools.                  Servers and settings are stored in mcp_config.json, the same                  format Jan uses.",
            )
            .weak(),
        );
        ui.add_space(space::S3);

        let mut enabled = self.mcp_enabled;
        if ui
            .checkbox(&mut enabled, "Enable tool calling in chat")
            .changed()
        {
            self.mcp_enabled = enabled;
        }
        ui.add_space(space::S2);
        ui.separator();
        ui.add_space(space::S2);

        // ---- Configured servers ----
        ui.label(egui::RichText::new("Servers").strong());
        ui.add_space(space::S1);

        let names: Vec<String> = self.mcp_config.mcp_servers.keys().cloned().collect();
        if names.is_empty() {
            crate::theme::empty_state(
                ui,
                "\u{1F50C}",
                "No MCP servers yet",
                "Add one below, e.g. command `npx` args `-y @modelcontextprotocol/server-everything`.",
            );
        }

        let mut to_remove: Option<String> = None;
        let mut to_connect: Option<String> = None;
        let mut to_disconnect: Option<String> = None;
        for name in &names {
            let cfg = self.mcp_config.mcp_servers.get(name).unwrap().clone();
            let connected = self.mcp.is_connected(name);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    let dot = if connected { "\u{25CF}" } else { "\u{25CB}" };
                    let color = if connected {
                        egui::Color32::from_rgb(0x54, 0xa9, 0x79)
                    } else {
                        egui::Color32::GRAY
                    };
                    ui.colored_label(color, dot);
                    ui.label(egui::RichText::new(name).strong());
                    ui.with_layout(
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            if ui.small_button("Remove").clicked() {
                                to_remove = Some(name.clone());
                            }
                            if connected {
                                if ui.small_button("Disconnect").clicked() {
                                    to_disconnect = Some(name.clone());
                                }
                            } else if ui.small_button("Connect").clicked() {
                                to_connect = Some(name.clone());
                            }
                        },
                    );
                });
                let cmd_line = if cfg.transport == "stdio" {
                    format!("{} {}", cfg.command, cfg.args.join(" "))
                } else {
                    format!("{} {}", cfg.transport, cfg.url)
                };
                ui.label(egui::RichText::new(cmd_line.trim()).monospace().small().weak());
                if let Some(st) = self.mcp_status.get(name) {
                    ui.label(egui::RichText::new(st).small().weak());
                }
            });
            ui.add_space(space::S1);
        }

        if let Some(n) = to_remove {
            self.mcp.disconnect(&n);
            self.mcp_config.mcp_servers.remove(&n);
            self.mcp_status.remove(&n);
            store::save_mcp_config(&self.mcp_config);
        }
        if let Some(n) = to_disconnect {
            self.mcp.disconnect(&n);
            if let Some(c) = self.mcp_config.mcp_servers.get_mut(&n) {
                c.active = false;
            }
            self.mcp_status.insert(n, "disconnected".to_owned());
            store::save_mcp_config(&self.mcp_config);
        }
        if let Some(n) = to_connect {
            let cfg = self.mcp_config.mcp_servers.get(&n).unwrap().clone();
            self.mcp_status.insert(n.clone(), "connecting...".to_owned());
            match self.mcp.connect(&n, &cfg) {
                Ok(count) => {
                    self.mcp_status.insert(n.clone(), format!("connected ({count} tools)"));
                    if let Some(c) = self.mcp_config.mcp_servers.get_mut(&n) {
                        c.active = true;
                    }
                    store::save_mcp_config(&self.mcp_config);
                }
                Err(e) => {
                    self.mcp_status.insert(n, format!("error: {e}"));
                }
            }
        }

        ui.add_space(space::S2);
        ui.separator();
        ui.add_space(space::S2);

        // ---- Add server (stdio) ----
        ui.label(egui::RichText::new("Add a server (stdio)").strong());
        ui.add_space(space::S1);
        egui::Grid::new("mcp_add")
            .num_columns(2)
            .spacing([space::S3, space::S1])
            .show(ui, |ui| {
                ui.label("Name");
                ui.text_edit_singleline(&mut self.mcp_new_name);
                ui.end_row();
                ui.label("Command");
                ui.add(
                    egui::TextEdit::singleline(&mut self.mcp_new_command)
                        .hint_text("npx / uvx / path to exe"),
                );
                ui.end_row();
                ui.label("Args");
                ui.add(
                    egui::TextEdit::singleline(&mut self.mcp_new_args)
                        .hint_text("-y @modelcontextprotocol/server-everything"),
                );
                ui.end_row();
            });
        ui.add_space(space::S2);
        let can_add = !self.mcp_new_name.trim().is_empty()
            && !self.mcp_new_command.trim().is_empty();
        if ui.add_enabled(can_add, egui::Button::new("Add server")).clicked() {
            let args: Vec<String> = self
                .mcp_new_args
                .split_whitespace()
                .map(|s| s.to_string())
                .collect();
            let cfg = crate::mcp::McpServerConfig {
                transport: "stdio".into(),
                command: self.mcp_new_command.trim().to_string(),
                args,
                ..Default::default()
            };
            self.mcp_config
                .mcp_servers
                .insert(self.mcp_new_name.trim().to_string(), cfg);
            store::save_mcp_config(&self.mcp_config);
            self.mcp_new_name.clear();
            self.mcp_new_command.clear();
            self.mcp_new_args.clear();
        }

        // ---- Discovered tools ----
        let tools = self.mcp.all_tools();
        if !tools.is_empty() {
            ui.add_space(space::S3);
            ui.separator();
            ui.add_space(space::S2);
            ui.label(
                egui::RichText::new(format!("Available tools ({})", tools.len())).strong(),
            );
            ui.add_space(space::S1);
            for t in &tools {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&t.wire_name).monospace().small());
                    ui.label(
                        egui::RichText::new(truncate(&t.description, 70))
                            .small()
                            .weak(),
                    );
                });
            }
        }

        // ---- RAG (document retrieval) ----
        ui.add_space(space::S3);
        ui.separator();
        ui.add_space(space::S2);
        let embed_before = (
            self.settings.embed_provider.clone(),
            self.settings.embed_model.clone(),
        );
        ui.label(egui::RichText::new("Retrieval (RAG)").strong());
        ui.label(
            egui::RichText::new(
                "Attach documents to a chat; the model retrieves relevant snippets                  through internal tools (retrieve / list_attachments / get_chunks),                  the same approach Jan uses. Needs an embedding model.",
            )
            .weak(),
        );
        ui.add_space(space::S2);

        let mut rag_on = self.rag_enabled;
        if ui
            .checkbox(&mut rag_on, "Enable document retrieval in chat")
            .changed()
        {
            self.rag_enabled = rag_on;
        }
        ui.add_space(space::S1);

        egui::Grid::new("rag_embed_cfg")
            .num_columns(2)
            .spacing([space::S3 as f32, space::S1 as f32])
            .show(ui, |ui| {
                ui.label("Embedding provider");
                egui::ComboBox::from_id_salt("embed_provider")
                    .selected_text(if self.settings.embed_provider.is_empty() {
                        "(none)".to_owned()
                    } else {
                        self.settings.embed_provider.clone()
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.settings.embed_provider,
                            String::new(),
                            "(none)",
                        );
                        for p in &self.providers {
                            ui.selectable_value(
                                &mut self.settings.embed_provider,
                                p.id.clone(),
                                &p.name,
                            );
                        }
                    });
                ui.end_row();

                ui.label("Embedding model");
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.embed_model)
                        .hint_text("e.g. text-embedding-3-small / nomic-embed-text"),
                );
                ui.end_row();
            });

        ui.add_space(space::S1);
        if self.embed_config().is_ready() {
            ui.label(
                egui::RichText::new("\u{2714} embeddings configured")
                    .small()
                    .color(egui::Color32::from_rgb(0x54, 0xa9, 0x79)),
            );
        } else {
            ui.label(
                egui::RichText::new(
                    "Pick a provider and model to enable retrieval. Attach docs from the \u{1F4CE} strip above the composer.",
                )
                .small()
                .weak(),
            );
        }
        ui.add_space(space::S1);
        ui.label(
            egui::RichText::new(format!(
                "Active thread index: {} file(s), {} chunk(s).",
                self.rag_index.files.len(),
                self.rag_index.total_chunks(),
            ))
            .small()
            .weak(),
        );

        if embed_before
            != (
                self.settings.embed_provider.clone(),
                self.settings.embed_model.clone(),
            )
        {
            self.rag_enabled = !self.settings.embed_provider.is_empty()
                && !self.settings.embed_model.is_empty();
            store::save_settings(&self.settings);
        }
    }

    fn tab_logs(&mut self, ui: &mut egui::Ui) {
        ui.heading("Logs");
        ui.add_space(4.0);
        let path = store::log_dir().join("llama-server.log");
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("llama-server.log").strong());
            ui.monospace(path.display().to_string());
        });
        ui.add_space(6.0);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|_| {
            "(no log yet \u{2014} start a local model to generate one)".to_owned()
        });
        // Show the tail (last ~400 lines) so the view stays responsive.
        let tail: String = {
            let lines: Vec<&str> = text.lines().collect();
            let start = lines.len().saturating_sub(400);
            lines[start..].join("\n")
        };
        ui.horizontal(|ui| {
            if ui.small_button("copy").clicked() {
                ui.ctx().copy_text(tail.clone());
            }
            ui.label(egui::RichText::new("(tail, last 400 lines)").weak().small());
        });
        ui.add_space(4.0);
        let mut shown = tail;
        egui::ScrollArea::vertical()
            .stick_to_bottom(true)
            .max_height(420.0)
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut shown)
                        .font(egui::TextStyle::Monospace)
                        .desired_width(f32::INFINITY)
                        .desired_rows(24)
                        .interactive(false),
                );
            });
    }

    fn tab_about(&mut self, ui: &mut egui::Ui) {
        let pal = th::ui_palette(ui);
        page_title(ui, "About luxon", "A tiny native local-LLM chat app. Pure Rust.");
        let upd = self.update.lock().ok().and_then(|g| g.clone());
        let mut check = false;
        th::card(ui, |ui| {
            th::card_header(ui, "Version", |_| {});
            let desc = match &upd {
                Some((tag, _)) => format!("{tag} is available."),
                None if self.update_checking => "Checking...".to_string(),
                None => "You're on the latest release (as of the last check).".to_string(),
            };
            th::card_item(ui, &format!("luxon {}", env!("CARGO_PKG_VERSION")), &desc, |ui| {
                if let Some((_, url)) = &upd {
                    ui.hyperlink_to(egui::RichText::new("Get it \u{2197}").color(pal.accent), url);
                } else if th::secondary_button(ui, "Check now").clicked() {
                    check = true;
                }
            });
            th::divider(ui);
            th::card_item(ui, "Source", "MIT licensed.", |ui| {
                ui.hyperlink_to("github.com/nikhilsaps/luxon", "https://github.com/nikhilsaps/luxon");
            });
        });
        if check {
            self.spawn_update_check(ui.ctx().clone());
        }
    }

    // ---- M9 helpers ----

    fn vram_bytes(&self) -> Option<u64> {
        self.gpu.lock().ok().and_then(|g| g.as_ref().map(|g| g.total_mb * 1_048_576))
    }

    fn fit_label(&self, size: u64) -> String {
        match self.vram_bytes() {
            Some(v) => format!("  \u{00B7} {}", crate::gguf::fit_by_size(size, v).label()),
            None => String::new(),
        }
    }

    fn spawn_update_check(&mut self, ctx: egui::Context) {
        self.update_checking = true;
        self.update_dismissed = false;
        let slot = self.update.clone();
        std::thread::spawn(move || {
            let r = crate::runtime::check_update();
            if let Ok(mut g) = slot.lock() {
                *g = r;
            }
            ctx.request_repaint();
        });
    }

    fn update_banner(&mut self, ui: &mut egui::Ui) {
        if self.update_dismissed {
            return;
        }
        let Some((tag, url)) = self.update.lock().ok().and_then(|g| g.clone()) else { return };
        let pal = th::ui_palette(ui);
        let mut close = false;
        egui::Panel::top("update_banner")
            .show_separator_line(false)
            .frame(egui::Frame::new().fill(pal.accent_weak).inner_margin(egui::Margin::symmetric(14, 6)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(format!("luxon {tag} is out.")).color(pal.text));
                    ui.hyperlink_to("Download", &url);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if th::icon_button(ui, "\u{2715}", "Dismiss").clicked() {
                            close = true;
                        }
                    });
                });
            });
        if close {
            self.update_dismissed = true;
        }
    }

    /// Runtime download finished: point the engine at the new llama-server.
    fn runtime_poll(&mut self) {
        let Some(job) = &self.runtime_job else { return };
        if !job.finished.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let res = job.result.lock().ok().and_then(|mut g| g.take());
        self.runtime_job = None;
        match res {
            Some(Ok(path)) => {
                self.settings.llama_bin = path.display().to_string();
                store::save_settings(&self.settings);
                if let Ok(mut l) = self.llama.lock() {
                    l.stop();
                }
                self.show_toast("llama.cpp runtime installed");
            }
            Some(Err(e)) => self.show_toast(format!("Runtime download failed: {}", truncate(&e, 80))),
            None => {}
        }
    }

    /// Hotkey/tray flags, close-to-tray and the idle unload timer.
    fn desktop_poll(&mut self, ctx: &egui::Context) {
        let flags = self.desktop.as_ref().map(|d| d.flags.clone());
        if let Some(f) = &flags {
            if f.quick.swap(false, std::sync::atomic::Ordering::SeqCst) {
                self.view = View::Chat;
                self.new_thread();
                ctx.memory_mut(|m| m.request_focus(egui::Id::new("composer_input")));
            }
        }
        let tray = self.desktop.as_ref().map_or(false, |d| d.tray_ok);
        if self.settings.close_to_tray && tray && ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            if let Some(h) = self.hwnd {
                crate::sys::hide_window(h);
            }
        }
        let mins = self.settings.unload_after_min as u64;
        if mins > 0 && self.generating.is_none() && self.compaction.is_none() {
            if let Ok(mut l) = self.llama.lock() {
                if let Some(idle) = l.idle_secs() {
                    if idle >= mins * 60 && !self.server.is_running() {
                        l.stop();
                    } else {
                        ctx.request_repaint_after(std::time::Duration::from_secs(30));
                    }
                }
            }
        }
    }

    fn export_markdown(&mut self) {
        let title = self
            .active
            .as_ref()
            .and_then(|id| self.threads.iter().find(|t| &t.id == id))
            .map(|t| t.title.clone())
            .unwrap_or_else(|| "chat".to_string());
        let mut md = format!("# {title}\n\n");
        for m in &self.messages {
            if m.summary {
                md.push_str(&format!("> **Summary of earlier messages**\n>\n> {}\n\n", m.text.replace('\n', "\n> ")));
                continue;
            }
            let who = match m.role {
                Role::User => "You",
                Role::Assistant => "Assistant",
                _ => continue,
            };
            md.push_str(&format!("**{who}:**\n\n{}\n\n", m.text.trim()));
        }
        let fname: String = title
            .chars()
            .map(|c| if c.is_alphanumeric() || c == ' ' || c == '-' { c } else { '_' })
            .collect::<String>()
            .trim()
            .to_string();
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(format!("{}.md", if fname.is_empty() { "chat" } else { &fname }))
            .add_filter("Markdown", &["md"])
            .save_file()
        {
            match std::fs::write(&path, md) {
                Ok(_) => self.show_toast("Chat exported"),
                Err(e) => self.show_toast(format!("Export failed: {e}")),
            }
        }
    }

    /// Start/stop the bundled Fermion server from its provider page.
    fn fermion_card(&mut self, ui: &mut egui::Ui) {
        let is_fermion = self
            .prov_sel
            .as_ref()
            .and_then(|id| self.providers.iter().find(|p| &p.id == id))
            .map_or(false, |p| p.name == "Fermion");
        if !is_fermion {
            return;
        }
        let running = match &mut self.fermion_child {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => false,
        };
        if !running {
            self.fermion_child = None;
        }
        let mut start = false;
        let mut stop = false;
        let mut changed = false;
        th::card(ui, |ui| {
            th::card_header(ui, "Local Fermion server", |_| {});
            ui.label(th::muted(ui, "Command that starts Fermion's OpenAI server on port 8000. luxon stops it when it exits."));
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let w = (ui.available_width() - 90.0).max(160.0);
                changed |= ui
                    .add(
                        egui::TextEdit::singleline(&mut self.settings.fermion_cmd)
                            .hint_text("C:\\fermion\\fermion.bat serve neutrino-2")
                            .desired_width(w),
                    )
                    .changed();
                if running {
                    if th::secondary_button(ui, "Stop").clicked() {
                        stop = true;
                    }
                } else if th::primary_button(ui, !self.settings.fermion_cmd.trim().is_empty(), "Start").clicked() {
                    start = true;
                }
            });
            if running {
                ui.label(th::muted(ui, "Running. The first load takes a minute; press Test connection above once it's up."));
            }
        });
        if changed {
            store::save_settings(&self.settings);
        }
        if stop {
            if let Some(mut c) = self.fermion_child.take() {
                let _ = std::process::Command::new("taskkill")
                    .args(["/F", "/T", "/PID", &c.id().to_string()])
                    .status();
                let _ = c.wait();
            }
        }
        if start {
            let mut cmd = std::process::Command::new("cmd");
            cmd.args(["/C", self.settings.fermion_cmd.trim()]);
            crate::sys::no_window(&mut cmd);
            let log = store::log_dir();
            let _ = std::fs::create_dir_all(&log);
            if let Ok(f) = std::fs::File::create(log.join("fermion.log")) {
                if let Ok(f2) = f.try_clone() {
                    cmd.stdout(f).stderr(f2);
                }
            }
            match cmd.spawn() {
                Ok(c) => {
                    crate::sys::adopt(&c);
                    self.fermion_child = Some(c);
                    self.show_toast("Starting Fermion...");
                }
                Err(e) => self.show_toast(format!("Couldn't start Fermion: {e}")),
            }
        }
    }

    /// Ctrl+K: jump to a chat, switch model, or open a page.
    fn palette(&mut self, ctx: &egui::Context) {
        if !self.palette_open {
            return;
        }
        let q = self.palette_query.trim().to_lowercase();
        let hit = |s: &str| q.is_empty() || s.to_lowercase().contains(&q);
        let mut items: Vec<(PaletteItem, String, &'static str)> = Vec::new();
        for (it, label) in [
            (PaletteItem::NewChat, "New chat"),
            (PaletteItem::Hub, "Open Model Hub"),
            (PaletteItem::Settings, "Open Settings"),
        ] {
            if hit(label) {
                items.push((it, label.to_string(), "Action"));
            }
        }
        for lm in &self.local_models {
            if hit(&lm.name) {
                items.push((PaletteItem::Model("local".into(), lm.path.clone()), lm.name.clone(), "Local model"));
            }
        }
        for p in self.providers.iter().filter(|p| p.active) {
            for m in &p.models {
                if hit(m) || hit(&p.name) {
                    items.push((PaletteItem::Model(p.id.clone(), m.clone()), format!("{m}  \u{00B7} {}", p.name), "Model"));
                }
            }
        }
        for t in &self.threads {
            if hit(&t.title) {
                items.push((PaletteItem::Thread(t.id.clone()), t.title.clone(), "Chat"));
            }
        }
        items.truncate(60);
        let n = items.len();
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown)) && n > 0 {
            self.palette_sel = (self.palette_sel + 1).min(n - 1);
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp)) {
            self.palette_sel = self.palette_sel.saturating_sub(1);
        }
        self.palette_sel = self.palette_sel.min(n.saturating_sub(1));
        let mut chosen: Option<PaletteItem> = None;
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)) {
            chosen = items.get(self.palette_sel).map(|x| x.0.clone());
        }
        let esc = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
        let pal = th::palette(self.settings.theme);
        let frame = egui::Frame::new()
            .fill(pal.surface)
            .stroke(egui::Stroke::new(1.0, pal.border))
            .corner_radius(egui::CornerRadius::same(12))
            .inner_margin(egui::Margin::same(10));
        let sel = self.palette_sel;
        let resp = egui::Modal::new(egui::Id::new("palette")).frame(frame).show(ctx, |ui| {
            ui.set_width(520.0);
            let r = ui.add(
                egui::TextEdit::singleline(&mut self.palette_query)
                    .hint_text("Jump to a chat, model or page...")
                    .desired_width(f32::INFINITY)
                    .margin(egui::Margin::symmetric(10, 8)),
            );
            r.request_focus();
            if r.changed() {
                self.palette_sel = 0;
            }
            ui.add_space(6.0);
            egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                if items.is_empty() {
                    ui.label(th::muted(ui, "Nothing matches"));
                }
                for (i, (it, label, kind)) in items.iter().enumerate() {
                    let row = ui.horizontal(|ui| {
                        let r = ui.selectable_label(i == sel, truncate(label, 60));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(egui::RichText::new(*kind).size(11.0).color(pal.muted));
                        });
                        r
                    });
                    if i == sel {
                        row.inner.scroll_to_me(None);
                    }
                    if row.inner.clicked() {
                        chosen = Some(it.clone());
                    }
                }
            });
        });
        if esc || resp.should_close() {
            self.palette_open = false;
        }
        if let Some(it) = chosen {
            self.palette_open = false;
            match it {
                PaletteItem::NewChat => {
                    self.view = View::Chat;
                    self.new_thread();
                }
                PaletteItem::Hub => {
                    self.view = View::Hub;
                    self.refresh_partials();
                }
                PaletteItem::Settings => self.view = View::Settings,
                PaletteItem::Thread(id) => {
                    self.view = View::Chat;
                    self.select_thread(&id);
                }
                PaletteItem::Model(pid, m) => {
                    self.settings.selected_provider = pid;
                    self.settings.selected_model = m;
                    store::save_settings(&self.settings);
                    self.show_toast("Model switched");
                }
            }
        }
    }
}

impl eframe::App for LuxonApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.now = ctx.input(|i| i.time);
        if !self.theme_applied {
            self.apply_theme(&ctx);
            ctx.set_zoom_factor(self.settings.font_scale.clamp(0.6, 2.0));
            self.theme_applied = true;
        }

        // Global keyboard shortcuts.
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::N)) {
            self.view = View::Chat;
            self.new_thread();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Comma)) {
            self.view = if self.view == View::Settings {
                View::Chat
            } else {
                View::Settings
            };
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::B)) {
            self.sidebar_open = !self.sidebar_open;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::K)) {
            self.palette_open = !self.palette_open;
            self.palette_query.clear();
            self.palette_sel = 0;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::F)) {
            self.sidebar_open = true;
            self.search_open = true;
            self.focus_search = true;
        }
        self.desktop_poll(&ctx);
        self.runtime_poll();
        if !self.add_open
            && !self.palette_open
            && self.view != View::Chat
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
        {
            self.view = View::Chat;
        }

        self.poll_generation(&ctx);
        self.poll_compaction(&ctx);
        self.hub_poll(&ctx);
        self.prov_poll(&ctx);
        if let Ok(mut c) = self.server_cfg.lock() {
            *c = self.engine_config();
        }

        let pal = th::ui_palette(ui);
        self.update_banner(ui);
        if self.sidebar_open {
            egui::Panel::left("sidebar")
                .resizable(true)
                .default_size(244.0)
                .show_separator_line(false)
                .frame(egui::Frame::new().fill(pal.surface).inner_margin(egui::Margin::symmetric(8, 4)))
                .show(ui, |ui| self.sidebar(ui));
        }
        if self.view == View::Chat || !self.sidebar_open {
            egui::Panel::top("header")
                .show_separator_line(false)
                .frame(egui::Frame::new().fill(pal.bg).inner_margin(egui::Margin::symmetric(12, 2)))
                .show(ui, |ui| self.header(ui));
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(pal.bg))
            .show(ui, |ui| match self.view {
                View::Chat => self.chat(ui),
                View::Hub => {
                    egui::Frame::new()
                        .inner_margin(egui::Margin::symmetric(24, 14))
                        .show(ui, |ui| self.hub_view(ui));
                }
                View::Settings => self.settings_page(ui),
            });

        self.add_provider_modal(&ctx);
        self.palette(&ctx);
        self.toast_overlay(&ctx);
    }
}

/// Short display label for a local model path (parent folder or file stem).
fn local_label(path: &str) -> String {
    let p = std::path::Path::new(path);
    p.parent()
        .and_then(|par| par.file_name())
        .and_then(|x| x.to_str())
        // Same rule as store::scan_models: Jan layout = folder is the model,
        // Hub "owner__repo" folders hold several quants, so use the file name.
        .filter(|s| *s != "models" && !s.contains("__"))
        .map(|s| s.to_string())
        .or_else(|| p.file_stem().and_then(|x| x.to_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| path.to_string())
}

/// `file://` URI egui_extras can read. On Windows it must be `file:///C:/...`:
/// `file://C:\\...` is treated as a UNC host and the thumbnail fails to load.
fn file_uri(path: &str) -> String {
    let p = if cfg!(windows) { path.replace('\\', "/") } else { path.to_string() };
    if p.starts_with('/') {
        format!("file://{p}")
    } else {
        format!("file:///{p}")
    }
}

/// Image thumbnails + file chips. Returns the index whose \u{00D7} was clicked.
fn attachment_view(ui: &mut egui::Ui, atts: &[Attachment], thumb: f32, removable: bool) -> Option<usize> {
    let p = th::ui_palette(ui);
    let mut remove = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
        for (i, a) in atts.iter().enumerate() {
            match a.kind {
                AttachKind::Image => {
                    let r = ui.add(
                        // fit_to_exact_size (aspect kept): the default fit scales to the
                        // row height of a horizontal layout, which made thumbs ~20 px.
                        egui::Image::new(file_uri(&a.path))
                            .fit_to_exact_size(egui::vec2(thumb, thumb))
                            .corner_radius(8.0)
                            .sense(egui::Sense::click()),
                    );
                    ui.painter().rect_stroke(
                        r.rect,
                        8.0,
                        egui::Stroke::new(1.0, p.border),
                        egui::StrokeKind::Inside,
                    );
                    let r = r.on_hover_text(&a.name);
                    if removable && r.clicked() {
                        remove = Some(i);
                    }
                }
                AttachKind::File => {
                    egui::Frame::new()
                        .fill(p.raised)
                        .stroke(egui::Stroke::new(1.0, p.border))
                        .corner_radius(egui::CornerRadius::same(8))
                        .inner_margin(egui::Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("\u{1F4C4}").size(14.0));
                                ui.vertical(|ui| {
                                    ui.label(egui::RichText::new(truncate(&a.name, 28)).size(12.5).color(p.text));
                                    let words = a.text.split_whitespace().count();
                                    ui.label(
                                        egui::RichText::new(format!("{} \u{00B7} {words} words", crate::attach::human_size(a.bytes)))
                                            .size(11.0)
                                            .color(p.muted),
                                    );
                                });
                            });
                        });
                }
            }
            if removable && ghost_button(ui, "\u{00D7}", p.muted).on_hover_text("Remove").clicked() {
                remove = Some(i);
            }
        }
    });
    remove
}

/// A small, frameless, muted text button for inline message actions.
fn ghost_button(ui: &mut egui::Ui, label: &str, color: egui::Color32) -> egui::Response {
    ui.add(egui::Button::new(egui::RichText::new(label).size(12.0).color(color)).frame(false))
}


fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_owned()
    } else {
        let t: String = s.chars().take(n).collect();
        format!("{t}...")
    }
}

/// One chat row in the sidebar: title with a hover-revealed delete button.
/// Returns (open, delete).
fn thread_row(ui: &mut egui::Ui, title: &str, selected: bool) -> (bool, bool) {
    let p = th::ui_palette(ui);
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 32.0), egui::Sense::click());
    let hovered = ui.rect_contains_pointer(rect);
    let del_rect = egui::Rect::from_center_size(
        egui::pos2(rect.right() - 18.0, rect.center().y),
        egui::vec2(24.0, 24.0),
    );
    let del_resp = if hovered {
        Some(ui.interact(del_rect, resp.id.with("del"), egui::Sense::click()).on_hover_text("Delete chat"))
    } else {
        None
    };
    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        let fill = if selected {
            p.raised
        } else if hovered {
            p.raised.gamma_multiply(0.6)
        } else {
            egui::Color32::TRANSPARENT
        };
        painter.rect_filled(rect, egui::CornerRadius::same(8), fill);
        let right = if hovered { rect.right() - 34.0 } else { rect.right() - 10.0 };
        let clip = egui::Rect::from_min_max(
            egui::pos2(rect.left() + 10.0, rect.top()),
            egui::pos2(right, rect.bottom()),
        );
        let color = if selected { p.text } else { p.text.gamma_multiply(0.85) };
        let g = painter.layout_no_wrap(title.to_owned(), egui::FontId::proportional(14.0), color);
        painter
            .with_clip_rect(clip)
            .galley(egui::pos2(rect.left() + 10.0, rect.center().y - g.size().y / 2.0), g, color);
        if let Some(d) = &del_resp {
            if d.hovered() {
                painter.rect_filled(del_rect, egui::CornerRadius::same(6), p.border);
            }
            painter.text(
                del_rect.center(),
                egui::Align2::CENTER_CENTER,
                "\u{1F5D1}",
                egui::FontId::proportional(13.0),
                if d.hovered() { p.err } else { p.muted },
            );
        }
    }
    let del = del_resp.map(|r| r.clicked()).unwrap_or(false);
    (resp.clicked() && !del, del)
}

/// Lay out `add` in a horizontally centered column at most `max_w` wide.
fn centered<R>(ui: &mut egui::Ui, max_w: f32, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let avail = ui.available_width();
    let w = avail.min(max_w).max(10.0);
    let pad = ((avail - w) / 2.0).max(0.0);
    let spacing = ui.spacing().item_spacing.x;
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.add_space(pad);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.x = spacing;
            ui.set_width(w);
            add(ui)
        })
        .inner
    })
    .inner
}

/// Settings page title + muted subtitle.
fn page_title(ui: &mut egui::Ui, title: &str, desc: &str) {
    ui.add_space(4.0);
    ui.label(th::strong(title, 22.0));
    if !desc.is_empty() {
        ui.label(th::muted(ui, desc));
    }
    ui.add_space(14.0);
}

/// Small rounded status pill ("In use").
fn pill(ui: &mut egui::Ui, text: &str, color: egui::Color32) {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.18))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(7, 1))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(11.0).color(color));
        });
}

/// Auto-compact when the next request would pass this share of the window.
const COMPACT_AT: f32 = 0.8;
/// Messages kept verbatim when compacting.
const KEEP_RECENT: usize = 4;

/// Rough token count for text (about 3.6 chars per token for English/code).
fn est_text_tokens(s: &str) -> u32 {
    (s.chars().count() as f32 / 3.6).ceil() as u32
}

fn est_tokens(m: &Message) -> u32 {
    est_text_tokens(&m.content_text()) + m.images().len() as u32 * 300 + 6
}

/// Known context windows for cloud models (tokens). Conservative defaults.
fn remote_context(model: &str, base_url: &str) -> u32 {
    let m = model.to_lowercase();
    if base_url.contains(":8000") && (m.contains("neutrino") || m.contains("fermion")) {
        return 32_768;
    }
    if m.contains("gemini") || m.contains("gpt-4.1") {
        1_000_000
    } else if m.contains("claude") {
        200_000
    } else if m.contains("gpt-5") || m.starts_with("o3") || m.starts_with("o4") || m.contains("/o3") {
        200_000
    } else if m.contains("gpt-4o") || m.contains("grok") || m.contains("deepseek") || m.contains("mistral") || m.contains("llama") || m.contains("qwen") {
        128_000
    } else if m.contains("gpt-3.5") {
        16_000
    } else {
        128_000
    }
}

/// Split a reply that inlines its reasoning as `<think>...</think>`.
/// Returns (thinking if the reply started with a think block, answer).
fn split_think(raw: &str) -> (Option<String>, String) {
    let t = raw.trim_start();
    let Some(rest) = t.strip_prefix("<think>") else {
        // A partial "<thi" at the very start: wait for more text.
        if !t.is_empty() && "<think>".starts_with(t) {
            return (None, String::new());
        }
        return (None, raw.to_owned());
    };
    match rest.find("</think>") {
        Some(i) => (Some(rest[..i].trim().to_owned()), rest[i + 8..].trim_start().to_owned()),
        None => (Some(rest.trim_start().to_owned()), String::new()),
    }
}

fn fmt_k(n: u32) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f32 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{}k", n / 1000)
    } else if n >= 1000 {
        format!("{:.1}k", n as f32 / 1000.0)
    } else {
        n.to_string()
    }
}

#[cfg(test)]
mod m9_tests {
    use super::*;

    #[test]
    fn think_split() {
        assert_eq!(split_think("hello"), (None, "hello".to_owned()));
        assert_eq!(split_think("<think>hmm"), (Some("hmm".into()), String::new()));
        assert_eq!(split_think("<think>a b</think>\n\nAnswer"), (Some("a b".into()), "Answer".into()));
        assert_eq!(split_think("<thi"), (None, String::new()));
        assert_eq!(fmt_k(8192), "8.2k");
        assert_eq!(fmt_k(131072), "131k");
        assert_eq!(remote_context("claude-sonnet-4-5", "https://api.anthropic.com/v1"), 200_000);
        assert_eq!(remote_context("neutrino-2", "http://127.0.0.1:8000/v1"), 32_768);
    }
}

fn fmt_secs(s: f32) -> String {
    if s < 60.0 {
        format!("{:.0}s", s.max(1.0))
    } else {
        format!("{}m {:02.0}s", (s / 60.0) as u32, s % 60.0)
    }
}
