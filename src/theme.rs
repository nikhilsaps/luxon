//! luxon design system — one place for color, spacing, type, and the three
//! shared UI states (empty / loading / error). Keeps the app visually
//! consistent: 8px-ish grid, one indigo accent, soft shadows, 8px radius.

use eframe::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, RichText, Stroke, TextStyle, Ui, Vec2,
};
use crate::model::ThemeMode;

/// 4px base grid. Use these instead of magic numbers for every gap/pad.
pub mod space {
    pub const S1: f32 = 4.0;
    pub const S2: f32 = 8.0;
    pub const S3: f32 = 12.0;
    pub const S4: f32 = 16.0;
    pub const S6: f32 = 24.0;
}

/// Type scale (px). Five steps; `DISPLAY` is for the biggest headings.
pub mod font {
    pub const DISPLAY: f32 = 28.0;
    pub const HEADING: f32 = 20.0;
    pub const BODY: f32 = 15.0;
    pub const SMALL: f32 = 13.0;
    pub const TINY: f32 = 12.0;
}

/// Corner radius used on every framed widget.
pub const RADIUS: u8 = 10;

/// A full color set. Two instances: dark and light.
#[derive(Clone, Copy)]
pub struct Palette {
    pub accent: Color32,
    pub accent_weak: Color32,
    pub bg: Color32,
    pub surface: Color32,
    pub raised: Color32,
    pub border: Color32,
    pub text: Color32,
    pub muted: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub err: Color32,
    pub dark: bool,
}

impl Palette {
    pub const fn dark() -> Self {
        Self {
            accent: Color32::from_rgb(0xf1, 0x74, 0x55),
            accent_weak: Color32::from_rgb(0x3a, 0x26, 0x20),
            bg: Color32::from_rgb(0x12, 0x12, 0x12),
            surface: Color32::from_rgb(0x1a, 0x1a, 0x1a),
            raised: Color32::from_rgb(0x26, 0x26, 0x26),
            border: Color32::from_rgb(0x2b, 0x2b, 0x2b),
            text: Color32::from_rgb(0xfa, 0xfa, 0xfa),
            muted: Color32::from_rgb(0xa1, 0xa1, 0xa1),
            ok: Color32::from_rgb(0x4e, 0xa5, 0x71),
            warn: Color32::from_rgb(0xd9, 0xa4, 0x41),
            err: Color32::from_rgb(0xe5, 0x48, 0x4d),
            dark: true,
        }
    }

    pub const fn light() -> Self {
        Self {
            accent: Color32::from_rgb(0xf1, 0x74, 0x55),
            accent_weak: Color32::from_rgb(0xfd, 0xe8, 0xe2),
            bg: Color32::from_rgb(0xff, 0xff, 0xff),
            surface: Color32::from_rgb(0xff, 0xff, 0xff),
            raised: Color32::from_rgb(0xf5, 0xf5, 0xf5),
            border: Color32::from_rgb(0xe5, 0xe5, 0xe5),
            text: Color32::from_rgb(0x0a, 0x0a, 0x0a),
            muted: Color32::from_rgb(0x73, 0x73, 0x73),
            ok: Color32::from_rgb(0x2e, 0x8b, 0x57),
            warn: Color32::from_rgb(0xb5, 0x7e, 0x1a),
            err: Color32::from_rgb(0xe5, 0x48, 0x4d),
            dark: false,
        }
    }
}

/// The palette the app is currently painted with. We resolve `System` to dark
/// (egui can't reliably read OS theme on all platforms here).
pub fn palette(mode: ThemeMode) -> Palette {
    match mode {
        ThemeMode::Light => Palette::light(),
        ThemeMode::Dark | ThemeMode::System => Palette::dark(),
    }
}

/// Apply the whole design system to an egui context.
pub fn apply(ctx: &egui::Context, mode: ThemeMode) {
    let p = palette(mode);
    ctx.all_styles_mut(|style| style_mutate(style, p));
}

fn style_mutate(style: &mut egui::Style, p: Palette) {

    // --- Type scale -------------------------------------------------------
    let prop = FontFamily::Proportional;
    let mono = FontFamily::Monospace;
    style.text_styles.insert(TextStyle::Heading, FontId::new(font::HEADING, FontFamily::Name("semibold".into())));
    style.text_styles.insert(TextStyle::Body, FontId::new(font::BODY, prop.clone()));
    style.text_styles.insert(TextStyle::Button, FontId::new(font::BODY, prop.clone()));
    style.text_styles.insert(TextStyle::Small, FontId::new(font::SMALL, prop.clone()));
    style.text_styles.insert(TextStyle::Monospace, FontId::new(font::SMALL, mono));
    style.text_styles.insert(
        TextStyle::Name("display".into()),
        FontId::new(font::DISPLAY, FontFamily::Name("semibold".into())),
    );

    // --- Spacing on the grid ---------------------------------------------
    style.spacing.item_spacing = Vec2::new(space::S2, space::S2);
    style.spacing.button_padding = Vec2::new(space::S3, space::S1 + 2.0);
    style.spacing.menu_margin = egui::Margin::same(space::S1 as i8);
    style.spacing.indent = space::S4;
    style.spacing.interact_size.y = 28.0;

    // --- Colors / visuals -------------------------------------------------
    let mut v = if p.dark { egui::Visuals::dark() } else { egui::Visuals::light() };
    let radius = CornerRadius::same(RADIUS);
    let hairline = Stroke::new(1.0, p.border);

    v.override_text_color = Some(p.text);
    v.panel_fill = p.bg;
    v.window_fill = p.surface;
    v.extreme_bg_color = p.bg;
    v.faint_bg_color = p.raised;
    v.window_corner_radius = radius;
    v.window_stroke = hairline;
    v.selection.bg_fill = p.accent.gamma_multiply(0.45);
    v.selection.stroke = Stroke::new(1.0, p.accent);
    v.hyperlink_color = p.accent;
    v.warn_fg_color = p.warn;
    v.error_fg_color = p.err;

    // soft, low-alpha shadows (depth without noise)
    v.window_shadow = egui::epaint::Shadow {
        offset: [0, 6],
        blur: 24,
        spread: 0,
        color: Color32::from_black_alpha(if p.dark { 110 } else { 40 }),
    };
    v.popup_shadow = egui::epaint::Shadow {
        offset: [0, 4],
        blur: 16,
        spread: 0,
        color: Color32::from_black_alpha(if p.dark { 90 } else { 30 }),
    };

    // widget states: consistent radius, hairline borders, accent on focus
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = p.surface;
    w.noninteractive.weak_bg_fill = p.surface;
    w.noninteractive.bg_stroke = hairline;
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.muted);
    w.noninteractive.corner_radius = radius;

    w.inactive.bg_fill = p.raised;
    w.inactive.weak_bg_fill = p.raised;
    w.inactive.bg_stroke = hairline;
    w.inactive.fg_stroke = Stroke::new(1.0, p.text);
    w.inactive.corner_radius = radius;

    w.hovered.bg_fill = p.accent_weak;
    w.hovered.weak_bg_fill = p.accent_weak;
    w.hovered.bg_stroke = Stroke::new(1.0, p.accent.gamma_multiply(0.6));
    w.hovered.fg_stroke = Stroke::new(1.0, p.text);
    w.hovered.corner_radius = radius;

    w.active.bg_fill = p.accent;
    w.active.weak_bg_fill = p.accent;
    w.active.bg_stroke = Stroke::new(1.0, p.accent);
    w.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    w.active.corner_radius = radius;

    w.open.bg_fill = p.raised;
    w.open.weak_bg_fill = p.raised;
    w.open.bg_stroke = hairline;
    w.open.fg_stroke = Stroke::new(1.0, p.text);
    w.open.corner_radius = radius;

    style.visuals = v;
}

/// A big display-size heading (28px).
pub fn display(text: impl Into<String>) -> RichText {
    RichText::new(text.into()).text_style(TextStyle::Name("display".into()))
}

// ---------------------------------------------------------------------------
// Shared states
// ---------------------------------------------------------------------------

/// Centered empty state: a glyph, a title, and a soft hint line.
pub fn empty_state(ui: &mut Ui, icon: &str, title: &str, hint: &str) {
    let p = current_palette(ui);
    ui.vertical_centered(|ui| {
        ui.add_space(space::S6 * 2.0);
        ui.label(RichText::new(icon).size(40.0).color(p.muted));
        ui.add_space(space::S3);
        ui.label(RichText::new(title).heading().color(p.text));
        ui.add_space(space::S1);
        ui.label(RichText::new(hint).color(p.muted));
        ui.add_space(space::S6);
    });
}

/// `n` shimmering placeholder rows. Reserves fixed height so content swapping
/// in later does not shift layout.
pub fn skeleton_rows(ui: &mut Ui, n: usize) {
    let p = current_palette(ui);
    let t = ui.input(|i| i.time);
    ui.ctx().request_repaint(); // keep the shimmer alive
    for row in 0..n {
        let phase = (t * 1.6 + row as f64 * 0.35).sin() * 0.5 + 0.5; // 0..1
        let fill = lerp_color(p.surface, p.raised, phase as f32);
        let (rect, _) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 18.0), egui::Sense::hover());
        ui.painter().rect_filled(rect, CornerRadius::same(RADIUS), fill);
        ui.add_space(space::S2);
    }
}

/// Error panel with a message and a Retry button. Returns true when clicked.
pub fn error_state(ui: &mut Ui, msg: &str, retry_label: &str) -> bool {
    let p = current_palette(ui);
    let mut clicked = false;
    egui::Frame::new()
        .fill(p.err.gamma_multiply(if p.dark { 0.14 } else { 0.10 }))
        .stroke(Stroke::new(1.0, p.err.gamma_multiply(0.6)))
        .corner_radius(CornerRadius::same(RADIUS))
        .inner_margin(egui::Margin::same(space::S4 as i8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("⚠").size(18.0).color(p.err));
                ui.add_space(space::S2);
                ui.vertical(|ui| {
                    ui.label(RichText::new("Something went wrong").strong().color(p.text));
                    ui.add_space(space::S1);
                    ui.label(RichText::new(msg).color(p.muted));
                    if !retry_label.is_empty() {
                        ui.add_space(space::S2);
                        if ui.button(retry_label).clicked() {
                            clicked = true;
                        }
                    }
                });
            });
        });
    clicked
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn current_palette(ui: &Ui) -> Palette {
    if ui.visuals().dark_mode { Palette::dark() } else { Palette::light() }
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t) as u8;
    Color32::from_rgb(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()))
}

/// Install the bundled Inter font as the default proportional face, plus a
/// SemiBold named family for headings/emphasis. Call once at startup, before
/// the first `apply`. egui's emoji fallback is preserved after Inter.
pub fn install_fonts(ctx: &egui::Context) {
    use egui::{FontData, FontDefinitions};
    use std::sync::Arc;
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "Inter".to_owned(),
        Arc::new(FontData::from_static(include_bytes!("../assets/Inter-Regular.ttf"))),
    );
    fonts.font_data.insert(
        "Inter-Medium".to_owned(),
        Arc::new(FontData::from_static(include_bytes!("../assets/Inter-Medium.ttf"))),
    );
    fonts.font_data.insert(
        "Inter-SemiBold".to_owned(),
        Arc::new(FontData::from_static(include_bytes!("../assets/Inter-SemiBold.ttf"))),
    );
    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "Inter".to_owned());
    fonts.families.insert(
        FontFamily::Name("medium".into()),
        vec!["Inter-Medium".to_owned(), "Inter".to_owned()],
    );
    fonts.families.insert(
        FontFamily::Name("semibold".into()),
        vec!["Inter-SemiBold".to_owned(), "Inter".to_owned()],
    );
    ctx.set_fonts(fonts);
}
