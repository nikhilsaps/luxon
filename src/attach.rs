//! Chat attachments. Images are downscaled to a JPEG copy in
//! `data/attachments/` and sent to vision models as base64 image parts.
//! Files (text, code, PDF) have their text pulled out and inlined into the
//! prompt, so they work with every model, vision or not.

use crate::model::{AttachKind, Attachment};
use base64::Engine as _;
use std::path::{Path, PathBuf};

/// Longest side of an image sent to the model. Vision encoders resize to
/// well under this anyway; smaller = faster uploads and fewer tokens.
pub const MAX_IMAGE_SIDE: u32 = 1024;
/// Cap on inlined file text (characters), so one log file can't eat the context.
pub const MAX_FILE_CHARS: usize = 100_000;

pub const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "gif", "bmp"];
pub const DOC_EXTS: &[&str] = &[
    "txt", "md", "markdown", "pdf", "csv", "tsv", "json", "jsonl", "log", "xml", "html", "htm",
    "yaml", "yml", "toml", "ini", "cfg", "conf", "rs", "py", "go", "js", "ts", "tsx", "jsx", "c",
    "h", "cpp", "hpp", "cs", "java", "kt", "swift", "rb", "php", "lua", "sh", "ps1", "bat", "sql",
    "css", "scss", "vue", "svelte",
];

fn ext_of(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default()
}

pub fn is_image(path: &Path) -> bool {
    IMAGE_EXTS.contains(&ext_of(path).as_str())
}

/// Where image copies live.
pub fn attachments_dir() -> PathBuf {
    crate::store::data_root().join("attachments")
}

/// Turn a picked / dropped path into an Attachment.
pub fn load(path: &Path) -> Result<Attachment, String> {
    load_into(path, &attachments_dir())
}

pub fn load_into(path: &Path, image_dir: &Path) -> Result<Attachment, String> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());
    let bytes = std::fs::metadata(path).map(|m| m.len()).map_err(|e| format!("{name}: {e}"))?;
    if is_image(path) {
        let img = image::open(path).map_err(|e| format!("{name}: can't read image ({e})"))?;
        let img = if img.width() > MAX_IMAGE_SIDE || img.height() > MAX_IMAGE_SIDE {
            img.resize(MAX_IMAGE_SIDE, MAX_IMAGE_SIDE, image::imageops::FilterType::Triangle)
        } else {
            img
        };
        let rgb = image::DynamicImage::ImageRgb8(img.to_rgb8());
        std::fs::create_dir_all(image_dir).map_err(|e| format!("attachments folder: {e}"))?;
        let out = image_dir.join(format!("{}.jpg", uuid::Uuid::new_v4().simple()));
        rgb.save_with_format(&out, image::ImageFormat::Jpeg)
            .map_err(|e| format!("{name}: can't save copy ({e})"))?;
        return Ok(Attachment {
            kind: AttachKind::Image,
            name,
            path: out.to_string_lossy().to_string(),
            mime: "image/jpeg".to_owned(),
            text: String::new(),
            bytes,
        });
    }
    let text = extract_text(path).map_err(|e| format!("{name}: {e}"))?;
    Ok(Attachment {
        kind: AttachKind::File,
        name,
        path: path.to_string_lossy().to_string(),
        mime: String::new(),
        text: cap_chars(&text, MAX_FILE_CHARS),
        bytes,
    })
}

/// Plain text out of a file: PDF via pdf-extract, anything else as UTF-8
/// (lossy). Binary files are refused instead of sending garbage.
pub fn extract_text(path: &Path) -> Result<String, String> {
    if ext_of(path) == "pdf" {
        let p = path.to_path_buf();
        // pdf-extract can panic on odd PDFs; keep that from killing the UI.
        let r = std::panic::catch_unwind(move || pdf_extract::extract_text(&p));
        return match r {
            Ok(Ok(t)) if !t.trim().is_empty() => Ok(t),
            Ok(Ok(_)) => Err("no text found in this PDF (scanned pages?)".into()),
            Ok(Err(e)) => Err(format!("can't read PDF ({e})")),
            Err(_) => Err("can't read this PDF".into()),
        };
    }
    let raw = std::fs::read(path).map_err(|e| e.to_string())?;
    let head = &raw[..raw.len().min(8192)];
    let nuls = head.iter().filter(|b| **b == 0).count();
    if nuls > 0 && !looks_utf16(head) {
        return Err("binary file; attach text, code, PDF or an image".into());
    }
    if looks_utf16(head) {
        let units: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return Ok(String::from_utf16_lossy(&units).trim_start_matches('\u{FEFF}').to_owned());
    }
    Ok(String::from_utf8_lossy(&raw).trim_start_matches('\u{FEFF}').to_owned())
}

/// UTF-16 LE with BOM (PowerShell's default for `>` redirects).
fn looks_utf16(head: &[u8]) -> bool {
    head.len() >= 2 && head[0] == 0xFF && head[1] == 0xFE
}

fn cap_chars(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => format!("{}\n[... truncated, {} characters total]", &s[..i], s.chars().count()),
        None => s.to_owned(),
    }
}

/// base64 of an image attachment's stored copy.
pub fn image_b64(a: &Attachment) -> Option<String> {
    let raw = std::fs::read(&a.path).ok()?;
    Some(base64::engine::general_purpose::STANDARD.encode(raw))
}

/// `data:image/jpeg;base64,...` for OpenAI-style image_url parts.
pub fn data_url(a: &Attachment) -> Option<String> {
    let mime = if a.mime.is_empty() { "image/jpeg" } else { a.mime.as_str() };
    image_b64(a).map(|b| format!("data:{mime};base64,{b}"))
}

/// Human size: "12 KB", "3.4 MB".
pub fn human_size(b: u64) -> String {
    if b >= 1 << 20 {
        format!("{:.1} MB", b as f64 / 1_048_576.0)
    } else {
        format!("{} KB", (b / 1024).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("luxon-attach-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    #[test]
    fn text_file_is_inlined_and_capped() {
        let p = tmp("notes.md");
        std::fs::write(&p, "hello luxon").unwrap();
        let a = load_into(&p, &p.parent().unwrap().join("img")).unwrap();
        assert_eq!(a.kind, AttachKind::File);
        assert_eq!(a.text, "hello luxon");
        let mut m = crate::model::Message::new(crate::model::Role::User, "summarise");
        m.attachments.push(a);
        let c = m.content_text();
        assert!(c.starts_with("summarise\n\n[Attached file: notes.md]"), "{c}");
        assert!(c.contains("hello luxon"));
        let long = "x".repeat(10);
        assert!(cap_chars(&long, 4).starts_with("xxxx\n[... truncated"));
    }

    #[test]
    fn binary_file_is_refused() {
        let p = tmp("blob.bin");
        std::fs::write(&p, [0u8, 1, 2, 0, 0, 3]).unwrap();
        assert!(extract_text(&p).is_err());
    }

    #[test]
    fn big_image_is_downscaled_to_jpeg() {
        let p = tmp("big.png");
        let img = image::RgbImage::from_pixel(2048, 1024, image::Rgb([200, 30, 30]));
        img.save(&p).unwrap();
        let a = load_into(&p, &p.parent().unwrap().join("img")).unwrap();
        assert_eq!(a.kind, AttachKind::Image);
        assert!(a.path.ends_with(".jpg"));
        let back = image::open(&a.path).unwrap();
        assert_eq!((back.width(), back.height()), (1024, 512));
        assert!(data_url(&a).unwrap().starts_with("data:image/jpeg;base64,"));
    }
}
