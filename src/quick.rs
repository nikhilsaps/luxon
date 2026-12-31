//! Desktop integration: a global "quick ask" hotkey and a tray icon. Both
//! deliver events on callbacks (no polling); we restore the window natively
//! and set a flag the UI picks up on the next frame.

use eframe::egui;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Default)]
pub struct Flags {
    /// Hotkey / tray "Quick ask": open a fresh chat with the composer focused.
    pub quick: AtomicBool,
}

pub struct Desktop {
    _hotkeys: Option<global_hotkey::GlobalHotKeyManager>,
    _tray: Option<tray_icon::TrayIcon>,
    /// Which shortcut got registered ("" = none).
    pub hotkey_label: String,
    pub hotkey_error: Option<String>,
    pub tray_ok: bool,
    pub flags: Arc<Flags>,
}

fn icon_rgba(size: u32) -> Vec<u8> {
    // Coral disc (luxon accent #F17455) with a soft edge.
    let mut v = Vec::with_capacity((size * size * 4) as usize);
    let c = (size as f32 - 1.0) / 2.0;
    let r = size as f32 / 2.0 - 1.0;
    for y in 0..size {
        for x in 0..size {
            let d = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)).sqrt();
            let a = (r - d + 0.5).clamp(0.0, 1.0);
            // small inner dark dot so it reads at 16px
            let inner = d < r * 0.38;
            let (rr, gg, bb) = if inner { (18, 18, 18) } else { (0xF1, 0x74, 0x55) };
            v.extend_from_slice(&[rr, gg, bb, (a * 255.0) as u8]);
        }
    }
    v
}

pub fn setup(ctx: egui::Context, hwnd: Option<isize>, want_hotkey: bool, want_tray: bool) -> Desktop {
    use global_hotkey::hotkey::{Code, HotKey, Modifiers};
    use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};

    let flags = Arc::new(Flags::default());
    let show = {
        let ctx = ctx.clone();
        move || {
            if let Some(h) = hwnd {
                crate::sys::show_window(h);
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
            ctx.request_repaint();
        }
    };

    let mut hotkey_label = String::new();
    let mut hotkey_error = None;
    let mut hotkeys = None;
    if want_hotkey {
        match GlobalHotKeyManager::new() {
            Ok(m) => {
                let choices = [
                    (HotKey::new(Some(Modifiers::ALT), Code::Space), "Alt+Space"),
                    (HotKey::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::Space), "Ctrl+Shift+Space"),
                ];
                for (hk, label) in choices {
                    if m.register(hk).is_ok() {
                        hotkey_label = label.to_owned();
                        break;
                    }
                }
                if hotkey_label.is_empty() {
                    hotkey_error = Some("Alt+Space and Ctrl+Shift+Space are both taken by another app".into());
                } else {
                    let f = flags.clone();
                    let show = show.clone();
                    GlobalHotKeyEvent::set_event_handler(Some(move |e: GlobalHotKeyEvent| {
                        if e.state == HotKeyState::Pressed {
                            f.quick.store(true, Ordering::SeqCst);
                            show();
                        }
                    }));
                    hotkeys = Some(m);
                }
            }
            Err(e) => hotkey_error = Some(format!("hotkeys unavailable: {e}")),
        }
    }

    let mut tray = None;
    if want_tray {
        use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
        use tray_icon::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
        let menu = Menu::new();
        let open = MenuItem::new("Open luxon", true, None);
        let quick_label = if hotkey_label.is_empty() { "Quick ask".to_owned() } else { format!("Quick ask    {hotkey_label}") };
        let quick = MenuItem::new(quick_label, true, None);
        let quit = MenuItem::new("Quit luxon", true, None);
        let _ = menu.append(&open);
        let _ = menu.append(&quick);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&quit);
        let icon = tray_icon::Icon::from_rgba(icon_rgba(32), 32, 32).ok();
        let mut b = TrayIconBuilder::new().with_menu(Box::new(menu)).with_tooltip("luxon");
        if let Some(i) = icon {
            b = b.with_icon(i);
        }
        if let Ok(t) = b.build() {
            let (open_id, quick_id, quit_id) = (open.id().clone(), quick.id().clone(), quit.id().clone());
            let f = flags.clone();
            let show_m = show.clone();
            MenuEvent::set_event_handler(Some(Arc::new(move |e: MenuEvent| {
                if e.id == quit_id {
                    // The job object takes llama-server / MCP children with us.
                    std::process::exit(0);
                } else if e.id == quick_id {
                    f.quick.store(true, Ordering::SeqCst);
                    show_m();
                } else if e.id == open_id {
                    show_m();
                }
            })));
            let show_t = show.clone();
            TrayIconEvent::set_event_handler(Some(move |e: TrayIconEvent| {
                if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = e {
                    show_t();
                }
            }));
            tray = Some(t);
        }
    }

    Desktop {
        _hotkeys: hotkeys,
        tray_ok: tray.is_some(),
        _tray: tray,
        hotkey_label,
        hotkey_error,
        flags,
    }
}

/// HWND of the main window, from eframe's creation context.
pub fn hwnd_of(cc: &eframe::CreationContext<'_>) -> Option<isize> {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    match cc.window_handle().ok()?.as_raw() {
        RawWindowHandle::Win32(h) => Some(h.hwnd.get()),
        _ => None,
    }
}
