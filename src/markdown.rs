//! A tiny, dependency-free markdown renderer for egui. Covers the subset chat
//! models actually emit: fenced code blocks (with a copy button + language
//! label), inline `code`, **bold**, *italic*, headings, and bullet lists.
//! Deliberately small: luxon's whole point is tiny + fast, so no pulldown-cmark
//! / syntect pulled in.

use eframe::egui;

/// Render `text` as markdown into `ui`.
pub fn render(ui: &mut egui::Ui, text: &str) {
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        // Text before the fence.
        let before = &rest[..start];
        render_prose(ui, before);

        let after = &rest[start + 3..];
        // Language token up to the first newline.
        let (lang, body_and_rest) = match after.find('\n') {
            Some(nl) => (after[..nl].trim(), &after[nl + 1..]),
            None => ("", after),
        };
        match body_and_rest.find("```") {
            Some(end) => {
                let code = &body_and_rest[..end];
                render_code_block(ui, lang, code);
                rest = &body_and_rest[end + 3..];
            }
            None => {
                // Unterminated fence: render the remainder as code.
                render_code_block(ui, lang, body_and_rest);
                rest = "";
            }
        }
    }
    render_prose(ui, rest);
}

fn render_code_block(ui: &mut egui::Ui, lang: &str, code: &str) {
    let code = code.strip_suffix('\n').unwrap_or(code);
    egui::Frame::group(ui.style())
        .fill(ui.visuals().extreme_bg_color)
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if !lang.is_empty() {
                    ui.label(egui::RichText::new(lang).small().weak().monospace());
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Copy").clicked() {
                        ui.ctx().copy_text(code.to_owned());
                    }
                });
            });
            ui.add(
                egui::Label::new(
                    egui::RichText::new(code).monospace().color(
                        ui.visuals().strong_text_color(),
                    ),
                )
                .wrap(),
            );
        });
}

/// Render non-code markdown: headings, bullets, blank-line spacing + inline.
fn render_prose(ui: &mut egui::Ui, text: &str) {
    if text.trim().is_empty() {
        return;
    }
    for raw_line in text.split('\n') {
        let line = raw_line.trim_end();
        if line.trim().is_empty() {
            ui.add_space(4.0);
            continue;
        }
        if let Some(h) = line.strip_prefix("### ") {
            ui.label(egui::RichText::new(h).strong().size(15.0));
        } else if let Some(h) = line.strip_prefix("## ") {
            ui.label(egui::RichText::new(h).strong().size(17.0));
        } else if let Some(h) = line.strip_prefix("# ") {
            ui.label(egui::RichText::new(h).strong().size(19.0));
        } else if let Some(item) = bullet(line) {
            ui.horizontal_wrapped(|ui| {
                ui.label("  \u{2022} ");
                inline(ui, item);
            });
        } else {
            ui.horizontal_wrapped(|ui| inline(ui, line));
        }
    }
}

fn bullet(line: &str) -> Option<&str> {
    let t = line.trim_start();
    for p in ["- ", "* ", "+ "] {
        if let Some(r) = t.strip_prefix(p) {
            return Some(r);
        }
    }
    None
}

/// Render inline spans: `code`, **bold**, *italic*, plain.
fn inline(ui: &mut egui::Ui, text: &str) {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut plain = String::new();

    let flush = |ui: &mut egui::Ui, plain: &mut String| {
        if !plain.is_empty() {
            ui.label(std::mem::take(plain));
        }
    };

    while i < bytes.len() {
        // inline code
        if bytes[i] == b'`' {
            if let Some(close) = text[i + 1..].find('`') {
                flush(ui, &mut plain);
                let code = &text[i + 1..i + 1 + close];
                ui.label(
                    egui::RichText::new(code)
                        .monospace()
                        .background_color(ui.visuals().extreme_bg_color),
                );
                i = i + 1 + close + 1;
                continue;
            }
        }
        // bold **
        if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            if let Some(close) = text[i + 2..].find("**") {
                flush(ui, &mut plain);
                let b = &text[i + 2..i + 2 + close];
                ui.label(egui::RichText::new(b).strong());
                i = i + 2 + close + 2;
                continue;
            }
        }
        // italic *
        if bytes[i] == b'*' {
            if let Some(close) = text[i + 1..].find('*') {
                flush(ui, &mut plain);
                let it = &text[i + 1..i + 1 + close];
                ui.label(egui::RichText::new(it).italics());
                i = i + 1 + close + 1;
                continue;
            }
        }
        // accumulate one char (respecting UTF-8 boundaries)
        let ch_len = utf8_len(bytes[i]);
        plain.push_str(&text[i..i + ch_len]);
        i += ch_len;
    }
    flush(ui, &mut plain);
}

fn utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b >> 5 == 0b110 {
        2
    } else if b >> 4 == 0b1110 {
        3
    } else if b >> 3 == 0b11110 {
        4
    } else {
        1
    }
}
