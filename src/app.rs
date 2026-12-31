//! The luxon application: a Jan-shaped shell with a thread sidebar, a chat
//! view with streaming replies + a model picker, and a tabbed settings page
//! (incl. remote providers). Engine-agnostic: talks only to the Engine trait
//! and drains a channel of GenEvents.

use eframe::egui;

use std::sync::{Arc, Mutex};

use crate::engine::llamacpp::{LlamaEngine, LlamaManager};
use crate::engine::openai_http::OpenAiHttp;
use crate::engine::{Engine, GenEvent, Generation, MockEngine};
use crate::model::{Assistant, Message, Role, Settings, ThemeMode, Thread};
use std::sync::mpsc::Receiver;

use crate::hub::{self, DownloadJob, HubFile, HubModel};
use crate::providers::Provider;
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

#[derive(PartialEq, Eq, Clone, Copy)]
enum SettingsTab {
    General,
    Logs,
    Providers,
    Models,
    Parameters,
    Assistant,
    Engine,
    Server,
    Tools,
    About,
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
}

impl LuxonApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let settings = store::load_settings();
        crate::theme::install_fonts(&cc.egui_ctx);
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
        };
        app.rag_enabled = !app.settings.embed_provider.is_empty()
            && !app.settings.embed_model.is_empty();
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
            threads: self.settings.threads,
            log_dir: store::log_dir(),
            providers: self.providers.clone(),
            tools: {
                let mut t: Vec<serde_json::Value> = Vec::new();
                if self.mcp_enabled {
                    t.extend(self.mcp.all_tools().iter().map(|x| x.to_openai()));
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
                if self.mcp_enabled || rag_active {
                    Some(crate::rag::make_router(
                        self.mcp.clone(),
                        if rag_active { rag } else { None },
                        self.rag_index.clone(),
                    ))
                } else {
                    None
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
        if self.generating.is_some() {
            return;
        }
        let text = self.input.trim().to_owned();
        if text.is_empty() {
            return;
        }
        self.input.clear();

        // Create a thread on first message.
        if self.active.is_none() {
            let title: String = text.chars().take(40).collect();
            let mut t = Thread::new(title, self.engine_label());
            let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
            t.assistant_id = self.assistants[idx].id.clone();
            let id = t.id.clone();
            store::save_thread(&t);
            self.threads.insert(0, t);
            self.active = Some(id);
            self.messages.clear();
        }

        self.messages.push(Message::new(Role::User, text));
        self.start_generation();
    }

    /// Push a fresh assistant placeholder and kick off streaming on the current
    /// message history. Shared by submit() and regenerate().
    fn start_generation(&mut self) {
        self.gen_error = None;
        self.messages.push(Message::new(Role::Assistant, String::new()));
        self.persist_active();
        let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
        let system = self.assistants[idx]
            .instructions
            .replace("{{current_date}}", "2026-12-31");
        let params = self.assistants[idx].parameters.clone();
        // History excludes the empty placeholder we just pushed.
        let history = self.messages[..self.messages.len() - 1].to_vec();
        let engine = self.current_engine();
        let gen = engine.start(&system, &history, &params);
        self.generating = Some(gen);
        self.gen_status = Some("starting...".to_owned());
    }

    /// Regenerate the last assistant turn: drop trailing assistant messages
    /// back to the last user message, then stream a new reply.
    fn regenerate(&mut self) {
        if self.generating.is_some() {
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
                        if let Some(last) = self.messages.last_mut() {
                            last.text.push_str(&t);
                        }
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
            if let Some(last) = self.messages.last_mut() {
                last.tokens = Some(tokens);
                last.tokens_per_sec = Some(tps);
            }
        }

        if finished {
            self.generating = None;
            self.gen_status = None;
            self.persist_active();
        } else if self.generating.is_some() {
            // keep the UI animating while tokens arrive
            ctx.request_repaint();
        }
    }

    // ---- rendering ----

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.heading("luxon");
            ui.separator();
            let title = self
                .active
                .as_ref()
                .and_then(|id| self.threads.iter().find(|t| &t.id == id))
                .map(|t| t.title.as_str())
                .unwrap_or("new chat");
            ui.label(egui::RichText::new(title).italics());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("settings").clicked() {
                    self.view = if self.view == View::Settings {
                        View::Chat
                    } else {
                        View::Settings
                    };
                }
                if ui.button("hub").clicked() {
                    self.view = if self.view == View::Hub {
                        View::Chat
                    } else {
                        View::Hub
                    };
                }
                self.model_picker(ui);
                self.assistant_picker(ui);
            });
        });
        ui.add_space(4.0);
    }

    fn assistant_picker(&mut self, ui: &mut egui::Ui) {
        let idx = self.active_asst.min(self.assistants.len().saturating_sub(1));
        let name = self.assistants[idx].name.clone();
        let mut pick: Option<usize> = None;
        egui::ComboBox::from_id_salt("header_asst")
            .selected_text(name)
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
        let current = self.engine_label();
        egui::ComboBox::from_id_salt("model_picker")
            .selected_text(current)
            .show_ui(ui, |ui| {
                // Mock engine (always available).
                if ui.selectable_label(false, "mock").clicked() {
                    self.settings.selected_provider.clear();
                    self.settings.selected_model.clear();
                    store::save_settings(&self.settings);
                }
                let mut pick: Option<(String, String)> = None;
                // Local GGUF models (managed llama.cpp).
                if !self.local_models.is_empty() {
                    ui.separator();
                    ui.label(egui::RichText::new("Local (llama.cpp)").strong().weak());
                    for lm in &self.local_models {
                        if ui.selectable_label(false, format!("local:{}", lm.name)).clicked() {
                            pick = Some(("local".to_owned(), lm.path.clone()));
                        }
                    }
                }
                for p in &self.providers {
                    if !p.active {
                        continue;
                    }
                    ui.separator();
                    ui.label(egui::RichText::new(&p.name).strong().weak());
                    for m in &p.models {
                        let label = format!("{}:{}", p.id, m);
                        if ui.selectable_label(false, label).clicked() {
                            pick = Some((p.id.clone(), m.clone()));
                        }
                    }
                }
                if let Some((pid, m)) = pick {
                    self.settings.selected_provider = pid;
                    self.settings.selected_model = m;
                    store::save_settings(&self.settings);
                }
            });
    }

    fn sidebar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        if ui.button("+  New chat").clicked() {
            self.new_thread();
        }
        ui.separator();

        let list: Vec<(String, String)> = self
            .threads
            .iter()
            .map(|t| (t.id.clone(), t.title.clone()))
            .collect();

        let mut to_select: Option<String> = None;
        let mut to_delete: Option<String> = None;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (id, title) in &list {
                    ui.horizontal(|ui| {
                        let selected = self.active.as_deref() == Some(id);
                        if ui.selectable_label(selected, truncate(title, 24)).clicked() {
                            to_select = Some(id.clone());
                        }
                        ui.with_layout(
                            egui::Layout::right_to_left(egui::Align::Center),
                            |ui| {
                                if ui.small_button("x").clicked() {
                                    to_delete = Some(id.clone());
                                }
                            },
                        );
                    });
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

    fn chat(&mut self, ui: &mut egui::Ui) {
        let busy = self.generating.is_some();
        egui::Panel::bottom("composer").show(ui, |ui| {
            ui.add_space(6.0);
            if self.rag_enabled {
                self.attachments_bar(ui);
            }
            let p = if ui.visuals().dark_mode {
                crate::theme::Palette::dark()
            } else {
                crate::theme::Palette::light()
            };
            egui::Frame::new()
                .fill(p.surface)
                .stroke(egui::Stroke::new(1.0, p.border))
                .corner_radius(egui::CornerRadius::same(18))
                .inner_margin(egui::Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let resp = ui.add_sized(
                            [ui.available_width() - 64.0, 24.0],
                            egui::TextEdit::singleline(&mut self.input)
                                .frame(egui::Frame::default())
                                .hint_text(if busy {
                                    "luxon is replying..."
                                } else {
                                    "Message luxon..."
                                })
                                .interactive(!busy),
                        );
                        let clicked =
                            ui.add_enabled(!busy, egui::Button::new("Send")).clicked();
                        let entered = !busy
                            && resp.lost_focus()
                            && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        if clicked || entered {
                            self.submit();
                            resp.request_focus();
                        }
                    });
                });
            ui.add_space(6.0);
        });

        let mut action: Option<MsgAction> = None;
        let mut retry = false;
        egui::CentralPanel::default().show(ui, |ui| {
            if let Some(e) = self.gen_error.clone() {
                ui.add_space(crate::theme::space::S2);
                if crate::theme::error_state(ui, &e, "Retry") {
                    retry = true;
                }
                ui.add_space(crate::theme::space::S2);
            }
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    if self.messages.is_empty() {
                        crate::theme::empty_state(
                            ui,
                            "\u{1F4AC}",
                            "Start a conversation",
                            "Type a message below to begin chatting with your model.",
                        );
                    }
                    let count = self.messages.len();
                    for idx in 0..count {
                        let role = self.messages[idx].role;
                        let is_last = idx + 1 == count;
                        let empty = self.messages[idx].text.is_empty();
                        let p = if ui.visuals().dark_mode {
                            crate::theme::Palette::dark()
                        } else {
                            crate::theme::Palette::light()
                        };
                        let text = self.messages[idx].text.clone();
                        match role {
                            Role::User => {
                                ui.with_layout(egui::Layout::top_down(egui::Align::Max), |ui| {
                                    let max_w = (ui.available_width() * 0.8).max(140.0);
                                    egui::Frame::new()
                                        .fill(p.raised)
                                        .corner_radius(egui::CornerRadius::same(10))
                                        .inner_margin(egui::Margin::symmetric(12, 8))
                                        .show(ui, |ui| {
                                            ui.set_max_width(max_w);
                                            ui.label(egui::RichText::new(&text).color(p.text));
                                        });
                                });
                                if !(empty && busy) {
                                    ui.with_layout(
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
                            Role::System => {
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        egui::RichText::new(&text).small().italics().color(p.muted),
                                    );
                                });
                            }
                            Role::Assistant => {
                                if empty && busy {
                                    let st = self
                                        .gen_status
                                        .clone()
                                        .unwrap_or_else(|| "...".to_owned());
                                    ui.label(egui::RichText::new(st).italics().color(p.muted));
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
                        ui.add_space(crate::theme::space::S4);
                    }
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
        // Progress the download list; refresh local models when one finishes.
        if !self.downloads.is_empty() {
            let before = self.downloads.len();
            let mut any_done = false;
            self.downloads.retain(|d| {
                let done = d.done.load(std::sync::atomic::Ordering::Relaxed);
                if done {
                    any_done = true;
                }
                !done
            });
            if any_done || self.downloads.len() != before {
                self.refresh_local_models();
            }
            if !self.downloads.is_empty() {
                ctx.request_repaint();
            }
        }
    }

    fn hub_download(&mut self, model_id: &str, filename: &str) {
        let dir = store::models_dir(&self.settings.models_dir);
        let job = hub::start_download(model_id, filename, &dir);
        self.downloads.push(job);
        self.hub_status = format!("downloading {filename}...");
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

        // Active downloads.
        if !self.downloads.is_empty() {
            ui.add_space(6.0);
            ui.separator();
            ui.label(egui::RichText::new("Downloads").strong());
            for d in &self.downloads {
                let frac = d.fraction();
                let total = d.total.load(std::sync::atomic::Ordering::Relaxed);
                let got = d.received.load(std::sync::atomic::Ordering::Relaxed);
                let gb = |b: u64| b as f64 / 1_073_741_824.0;
                let text = if total > 0 {
                    format!("{} ({:.2}/{:.2} GB)", d.filename, gb(got), gb(total))
                } else {
                    format!("{} ({:.2} GB)", d.filename, gb(got))
                };
                ui.add(egui::ProgressBar::new(frac).text(text));
            }
        }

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
                    for f in &files {
                        ui.horizontal(|ui| {
                            let gb = f.size as f64 / 1_073_741_824.0;
                            let label = if f.size > 0 {
                                format!("{}  ({:.2} GB)", f.filename, gb)
                            } else {
                                f.filename.clone()
                            };
                            ui.label(label);
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Download").clicked() {
                                        self.hub_download(&id, &f.filename);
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
        egui::Panel::left("settings_tabs")
            .default_size(150.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                ui.selectable_value(&mut self.tab, SettingsTab::General, "General");
                ui.selectable_value(&mut self.tab, SettingsTab::Providers, "Providers");
                ui.selectable_value(&mut self.tab, SettingsTab::Models, "Models");
                ui.selectable_value(&mut self.tab, SettingsTab::Parameters, "Parameters");
                ui.selectable_value(&mut self.tab, SettingsTab::Assistant, "Assistant");
                ui.selectable_value(&mut self.tab, SettingsTab::Engine, "Engine");
                ui.selectable_value(&mut self.tab, SettingsTab::Server, "Server");
                ui.selectable_value(&mut self.tab, SettingsTab::Tools, "Tools (MCP)");
                ui.selectable_value(&mut self.tab, SettingsTab::Logs, "Logs");
                ui.selectable_value(&mut self.tab, SettingsTab::About, "About");
            });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                SettingsTab::General => self.tab_general(ui),
                SettingsTab::Providers => self.tab_providers(ui),
                SettingsTab::Models => self.tab_models(ui),
                SettingsTab::Parameters => self.tab_parameters(ui),
                SettingsTab::Assistant => self.tab_assistant(ui),
                SettingsTab::Engine => self.tab_engine(ui),
                SettingsTab::Server => self.tab_server(ui),
                SettingsTab::Tools => self.tab_tools(ui),
                SettingsTab::Logs => self.tab_logs(ui),
                SettingsTab::About => self.tab_about(ui),
            });
        });
    }

    fn tab_general(&mut self, ui: &mut egui::Ui) {
        ui.heading("General");
        ui.add_space(8.0);
        ui.label("Theme");
        let mut changed = false;
        changed |= ui
            .radio_value(&mut self.settings.theme, ThemeMode::Dark, "Dark")
            .changed();
        changed |= ui
            .radio_value(&mut self.settings.theme, ThemeMode::Light, "Light")
            .changed();
        changed |= ui
            .radio_value(&mut self.settings.theme, ThemeMode::System, "System")
            .changed();

        ui.add_space(12.0);
        ui.label("Appearance");
        changed |= ui
            .add(
                egui::Slider::new(&mut self.settings.font_scale, 0.8..=1.6)
                    .text("font scale"),
            )
            .changed();

        if changed {
            store::save_settings(&self.settings);
            self.theme_applied = false;
        }

        ui.add_space(12.0);
        ui.separator();
        ui.label(egui::RichText::new("Keyboard shortcuts").strong());
        ui.add_space(4.0);
        egui::Grid::new("shortcuts").num_columns(2).spacing([24.0, 4.0]).show(ui, |ui| {
            for (k, d) in [
                ("Ctrl + N", "New chat"),
                ("Ctrl + ,", "Toggle settings"),
                ("Esc", "Back to chat"),
                ("Enter", "Send message"),
            ] {
                ui.monospace(k);
                ui.label(d);
                ui.end_row();
            }
        });

        ui.add_space(12.0);
        ui.label("Data folder");
        ui.monospace(store::data_root().display().to_string());
    }

    fn tab_providers(&mut self, ui: &mut egui::Ui) {
        ui.heading("Model Providers");
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(
                "Enable a provider and paste its API key to chat with its models. \
                 All endpoints are OpenAI-compatible.",
            )
            .weak(),
        );
        ui.add_space(10.0);

        let mut changed = false;
        let mut add_model: Option<(usize, String)> = None;
        for (i, p) in self.providers.iter_mut().enumerate() {
            egui::CollapsingHeader::new(format!("{}  ({})", p.name, p.id))
                .id_salt(format!("prov_{i}"))
                .show(ui, |ui| {
                    changed |= ui.checkbox(&mut p.active, "Enabled").changed();
                    ui.horizontal(|ui| {
                        ui.label("API key");
                        changed |= ui
                            .add(
                                egui::TextEdit::singleline(&mut p.api_key)
                                    .password(true)
                                    .desired_width(320.0)
                                    .hint_text("sk-..."),
                            )
                            .changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Base URL");
                        changed |= ui
                            .add(
                                egui::TextEdit::singleline(&mut p.base_url)
                                    .desired_width(320.0),
                            )
                            .changed();
                    });
                    if !p.explore_url.is_empty() {
                        ui.hyperlink_to("Get API key / browse models", &p.explore_url);
                    }
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new("Models").strong());
                    let mut remove: Option<usize> = None;
                    for (mi, m) in p.models.iter().enumerate() {
                        ui.horizontal(|ui| {
                            ui.monospace(m);
                            if ui.small_button("x").clicked() {
                                remove = Some(mi);
                            }
                        });
                    }
                    if let Some(mi) = remove {
                        p.models.remove(mi);
                        changed = true;
                    }
                    ui.horizontal(|ui| {
                        if ui.button("+ add model").clicked() {
                            add_model = Some((i, String::new()));
                        }
                    });
                });
        }
        if let Some((i, _)) = add_model {
            self.providers[i].models.push("new-model".to_owned());
            changed = true;
        }
        if changed {
            store::save_providers(&self.providers);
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
                let label = format!("{}  ({:.2} GB)", name, gb);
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
        ui.heading("Local Engine");
        ui.add_space(8.0);
        ui.label(
            egui::RichText::new(
                "Local inference (mistral.rs + llama.cpp) lands in M2b/M2c. \
                 These knobs apply to the local GGUF backend.",
            )
            .weak(),
        );
        ui.add_space(8.0);
        let s = &mut self.settings;
        let mut changed = false;
        changed |= ui
            .add(egui::Slider::new(&mut s.ctx_size, 512..=131072).text("context size"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.gpu_layers, -1..=100).text("gpu layers (-1 = all)"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.threads, -1..=64).text("threads (-1 = auto)"))
            .changed();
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
        ui.heading("About luxon");
        ui.add_space(8.0);
        ui.label(format!("version {}", env!("CARGO_PKG_VERSION")));
        ui.label("A tiny native local-LLM chat app. Pure Rust.");
        ui.add_space(6.0);
        ui.hyperlink_to(
            "github.com/nikhilsaps/luxon",
            "https://github.com/nikhilsaps/luxon",
        );
    }
}

impl eframe::App for LuxonApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if !self.theme_applied {
            self.apply_theme(&ctx);
            ctx.set_zoom_factor(self.settings.font_scale.clamp(0.6, 2.0));
            self.theme_applied = true;
        }

        // Global keyboard shortcuts.
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::N)) {
            self.new_thread();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Comma)) {
            self.view = if self.view == View::Settings {
                View::Chat
            } else {
                View::Settings
            };
        }
        if self.view != View::Chat
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
        {
            self.view = View::Chat;
        }

        self.poll_generation(&ctx);
        self.hub_poll(&ctx);
        if let Ok(mut c) = self.server_cfg.lock() {
            *c = self.engine_config();
        }

        egui::Panel::top("header").show(ui, |ui| self.header(ui));
        egui::Panel::left("sidebar")
            .default_size(220.0)
            .show(ui, |ui| self.sidebar(ui));

        egui::CentralPanel::default().show(ui, |ui| match self.view {
            View::Chat => self.chat(ui),
            View::Hub => self.hub_view(ui),
            View::Settings => self.settings_page(ui),
        });
    }
}

/// Short display label for a local model path (parent folder or file stem).
fn local_label(path: &str) -> String {
    let p = std::path::Path::new(path);
    p.parent()
        .and_then(|par| par.file_name())
        .and_then(|x| x.to_str())
        .filter(|s| *s != "models")
        .map(|s| s.to_string())
        .or_else(|| p.file_stem().and_then(|x| x.to_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| path.to_string())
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
