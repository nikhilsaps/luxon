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
    // A direct FontId: named text styles are missing from the very first
    // frame's Ui style (the theme is applied during that frame).
    RichText::new(text.into()).font(semibold(font::DISPLAY))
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

// ---------------------------------------------------------------------------
// Jan-style building blocks: cards, rows, toggles, avatars, round buttons
// ---------------------------------------------------------------------------

/// Palette matching the current visuals (dark/light).
pub fn ui_palette(ui: &Ui) -> Palette {
    current_palette(ui)
}

fn semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("semibold".into()))
}

fn medium(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("medium".into()))
}

/// Rich text in the semibold face.
pub fn strong(text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text.into()).font(semibold(size))
}

/// Rich text in the medium face.
pub fn mid(text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text.into()).font(medium(size))
}

/// Muted helper text.
pub fn muted(ui: &Ui, text: impl Into<String>) -> RichText {
    RichText::new(text.into()).size(font::SMALL).color(current_palette(ui).muted)
}

/// A settings card: surface fill, hairline border, rounded, 16px padding.
pub fn card<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let p = current_palette(ui);
    let r = egui::Frame::new()
        .fill(p.surface)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(egui::Margin::same(space::S4 as i8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner;
    ui.add_space(space::S3);
    r
}

/// Card title with optional right-aligned actions.
pub fn card_header(ui: &mut Ui, title: &str, actions: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.label(strong(title, 15.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), actions);
    });
}

/// One settings row: title + muted description on the left, a control on the
/// right (toggle / button / field). Mirrors Jan's CardItem.
pub fn card_item(ui: &mut Ui, title: &str, desc: &str, control: impl FnOnce(&mut Ui)) {
    let p = current_palette(ui);
    ui.add_space(space::S2);
    ui.horizontal(|ui| {
        let left_w = (ui.available_width() * 0.5).max(180.0);
        ui.allocate_ui_with_layout(
            Vec2::new(left_w, 0.0),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.set_max_width(left_w);
                ui.label(mid(title, 14.0).color(p.text));
                if !desc.is_empty() {
                    ui.add(egui::Label::new(RichText::new(desc).size(font::SMALL).color(p.muted)).wrap());
                }
            },
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), control);
    });
    ui.add_space(space::S2);
}

/// Hairline divider between card items.
pub fn divider(ui: &mut Ui) {
    let p = current_palette(ui);
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 1.0), egui::Sense::hover());
    ui.painter().hline(rect.x_range(), rect.center().y, Stroke::new(1.0, p.border));
}

/// iOS-style toggle switch in the accent color. `changed()` on flip.
pub fn toggle(ui: &mut Ui, on: &mut bool) -> egui::Response {
    let p = current_palette(ui);
    let size = Vec2::new(36.0, 20.0);
    let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let t = ui.ctx().animate_bool_responsive(resp.id, *on);
        let off_fill = if p.dark { Color32::from_rgb(0x3f, 0x3f, 0x46) } else { Color32::from_rgb(0xd4, 0xd4, 0xd8) };
        let fill = lerp_color(off_fill, p.accent, t);
        let r = rect.height() / 2.0;
        ui.painter().rect_filled(rect, CornerRadius::same(r as u8), fill);
        let x = egui::lerp((rect.left() + r)..=(rect.right() - r), t);
        ui.painter().circle_filled(egui::pos2(x, rect.center().y), r - 3.0, Color32::WHITE);
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Deterministic avatar color for a name.
fn avatar_color(name: &str) -> Color32 {
    const COLORS: [Color32; 8] = [
        Color32::from_rgb(0x10, 0xa3, 0x7f), // green (OpenAI-ish)
        Color32::from_rgb(0xd9, 0x77, 0x57), // clay (Anthropic-ish)
        Color32::from_rgb(0x63, 0x66, 0xf1), // indigo
        Color32::from_rgb(0xf5, 0x9e, 0x0b), // amber
        Color32::from_rgb(0x0e, 0xa5, 0xe9), // sky
        Color32::from_rgb(0xec, 0x48, 0x99), // pink
        Color32::from_rgb(0x84, 0xcc, 0x16), // lime
        Color32::from_rgb(0x8b, 0x5c, 0xf6), // violet
    ];
    let h = name
        .bytes()
        .fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b.to_ascii_lowercase() as u32));
    COLORS[(h as usize) % COLORS.len()]
}

/// Paint a round letter avatar centered at `c`.
pub fn paint_avatar(painter: &egui::Painter, c: egui::Pos2, size: f32, name: &str) {
    painter.circle_filled(c, size / 2.0, avatar_color(name));
    let initial: String = name
        .chars()
        .find(|ch| ch.is_alphanumeric())
        .map(|ch| ch.to_uppercase().collect())
        .unwrap_or_else(|| "?".into());
    painter.text(c, egui::Align2::CENTER_CENTER, initial, semibold(size * 0.5), Color32::WHITE);
}

/// A standalone avatar widget.
pub fn avatar(ui: &mut Ui, name: &str, size: f32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
    paint_avatar(ui.painter(), rect.center(), size, name);
    resp
}

/// What sits at the left of a nav row.
pub enum Lead<'a> {
    None,
    Icon(&'a str),
    Avatar(&'a str),
}

/// Full-width sidebar/nav row (32px): lead icon/avatar, label, right-aligned
/// muted hint (e.g. a shortcut) or a status dot. Hover + selected fills.
pub fn nav_row(
    ui: &mut Ui,
    lead: Lead,
    label: &str,
    hint: &str,
    dot: Option<Color32>,
    selected: bool,
) -> egui::Response {
    let p = current_palette(ui);
    let (rect, resp) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 32.0), egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        let fill = if selected {
            p.raised
        } else if resp.hovered() {
            p.raised.gamma_multiply(0.6)
        } else {
            Color32::TRANSPARENT
        };
        painter.rect_filled(rect, CornerRadius::same(8), fill);
        let cy = rect.center().y;
        let mut x = rect.left() + 10.0;
        match lead {
            Lead::Icon(icon) => {
                painter.text(
                    egui::pos2(x + 8.0, cy),
                    egui::Align2::CENTER_CENTER,
                    icon,
                    FontId::proportional(14.0),
                    if selected { p.text } else { p.muted },
                );
                x += 26.0;
            }
            Lead::Avatar(name) => {
                paint_avatar(&painter, egui::pos2(x + 9.0, cy), 18.0, name);
                x += 28.0;
            }
            Lead::None => {}
        }
        let mut right = rect.right() - 10.0;
        if let Some(c) = dot {
            painter.circle_filled(egui::pos2(right - 3.0, cy), 3.5, c);
            right -= 14.0;
        }
        if !hint.is_empty() {
            let g = painter.layout_no_wrap(hint.to_owned(), FontId::proportional(font::TINY), p.muted);
            right -= g.size().x;
            painter.galley(egui::pos2(right, cy - g.size().y / 2.0), g, p.muted);
            right -= 8.0;
        }
        let label_rect = egui::Rect::from_min_max(egui::pos2(x, rect.top()), egui::pos2(right, rect.bottom()));
        let g = painter.layout_no_wrap(label.to_owned(), medium(14.0), p.text);
        painter
            .with_clip_rect(label_rect)
            .galley(egui::pos2(x, cy - g.size().y / 2.0), g, p.text);
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Small muted section label ("Chats", "MODEL PROVIDERS").
pub fn section_label(ui: &mut Ui, text: &str) {
    let p = current_palette(ui);
    ui.add_space(space::S2);
    ui.horizontal(|ui| {
        ui.add_space(10.0);
        ui.label(mid(text, font::TINY).color(p.muted));
    });
}

/// Small round status dot.
pub fn dot(ui: &mut Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(10.0, 10.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.0, color);
}

/// Frameless square icon button (28px) with hover fill and a tooltip.
pub fn icon_button(ui: &mut Ui, glyph: &str, tip: &str) -> egui::Response {
    let p = current_palette(ui);
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(28.0), egui::Sense::click());
    if ui.is_rect_visible(rect) {
        if resp.hovered() {
            ui.painter().rect_filled(rect, CornerRadius::same(8), p.raised);
        }
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            glyph,
            FontId::proportional(14.0),
            if resp.hovered() { p.text } else { p.muted },
        );
    }
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    if tip.is_empty() { resp } else { resp.on_hover_text(tip) }
}

/// Round outlined "+" style button used in the composer.
pub fn round_button(ui: &mut Ui, glyph: &str, active: bool, tip: &str) -> egui::Response {
    let p = current_palette(ui);
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(32.0), egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let c = rect.center();
        let fill = if active { p.accent_weak } else if resp.hovered() { p.raised } else { Color32::TRANSPARENT };
        ui.painter().circle(c, 15.5, fill, Stroke::new(1.0, p.border));
        ui.painter().text(
            c,
            egui::Align2::CENTER_CENTER,
            glyph,
            FontId::proportional(16.0),
            if active { p.accent } else { p.muted },
        );
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip)
}

/// Coral round send button with a painted up-arrow; a stop square while busy.
pub fn send_button(ui: &mut Ui, enabled: bool, busy: bool) -> egui::Response {
    let p = current_palette(ui);
    let sense = if enabled || busy { egui::Sense::click() } else { egui::Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(32.0), sense);
    if ui.is_rect_visible(rect) {
        let c = rect.center();
        let live = enabled || busy;
        let fill = if !live {
            p.raised
        } else if resp.hovered() {
            lerp_color(p.accent, Color32::WHITE, 0.15)
        } else {
            p.accent
        };
        ui.painter().circle_filled(c, 16.0, fill);
        let ink = if live { Color32::WHITE } else { p.muted };
        if busy {
            ui.painter().rect_filled(
                egui::Rect::from_center_size(c, Vec2::splat(10.0)),
                CornerRadius::same(2),
                ink,
            );
        } else {
            let s = Stroke::new(2.0, ink);
            let v = |x: f32, y: f32| c + Vec2::new(x, y);
            ui.painter().line_segment([v(0.0, 6.5), v(0.0, -6.5)], s);
            ui.painter().line_segment([v(-5.0, -1.5), v(0.0, -6.5)], s);
            ui.painter().line_segment([v(5.0, -1.5), v(0.0, -6.5)], s);
        }
    }
    let resp = if enabled || busy { resp.on_hover_cursor(egui::CursorIcon::PointingHand) } else { resp };
    resp.on_hover_text(if busy { "Stop" } else { "Send (Enter)" })
}

/// Accent-filled primary button.
pub fn primary_button(ui: &mut Ui, enabled: bool, label: &str) -> egui::Response {
    let p = current_palette(ui);
    let fill = if enabled { p.accent } else { p.accent.gamma_multiply(0.35) };
    ui.add_enabled(
        enabled,
        egui::Button::new(mid(label, 14.0).color(Color32::WHITE))
            .fill(fill)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(80.0, 32.0)),
    )
}

/// Outline secondary button.
pub fn secondary_button(ui: &mut Ui, label: &str) -> egui::Response {
    let p = current_palette(ui);
    ui.add(
        egui::Button::new(mid(label, 14.0).color(p.text))
            .fill(Color32::TRANSPARENT)
            .stroke(Stroke::new(1.0, p.border))
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(0.0, 32.0)),
    )
}

/// Red destructive button.
pub fn danger_button(ui: &mut Ui, label: &str) -> egui::Response {
    let p = current_palette(ui);
    ui.add(
        egui::Button::new(mid(label, 14.0).color(Color32::WHITE))
            .fill(p.err)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(0.0, 32.0)),
    )
}
