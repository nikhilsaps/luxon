//! Minimal GGUF header reader: just enough metadata to know a model's trained
//! context length and how much memory its KV cache needs per token, so luxon
//! can show a context meter, "fits your GPU" badges and a max-context button.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct GgufInfo {
    pub arch: String,
    pub name: String,
    /// Context length the model was trained for (0 = unknown).
    pub ctx_train: u32,
    pub layers: u32,
    pub kv_heads: u32,
    pub key_len: u32,
    pub value_len: u32,
    /// Sliding-window size (0 = none). Gemma 2/3 etc.
    pub sliding_window: u32,
    pub file_bytes: u64,
}

#[derive(Clone, Debug)]
enum V {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    Arr(Vec<V>),
    Skip,
}

impl V {
    fn as_u32(&self) -> Option<u32> {
        match self {
            V::U(x) => Some(*x as u32),
            V::I(x) => Some(*x as u32),
            V::F(x) => Some(*x as u32),
            // Per-layer arrays (e.g. head_count_kv): take the max.
            V::Arr(a) => a.iter().filter_map(|v| v.as_u32()).max(),
            _ => None,
        }
    }
}

fn rd<const N: usize, R: Read>(r: &mut R) -> std::io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn u32_<R: Read>(r: &mut R) -> std::io::Result<u32> {
    Ok(u32::from_le_bytes(rd::<4, _>(r)?))
}
fn u64_<R: Read>(r: &mut R) -> std::io::Result<u64> {
    Ok(u64::from_le_bytes(rd::<8, _>(r)?))
}
fn str_<R: Read + Seek>(r: &mut R) -> std::io::Result<String> {
    let n = u64_(r)?;
    if n > 1 << 20 {
        return Err(std::io::Error::other("string too long"));
    }
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

fn elem_size(t: u32) -> Option<i64> {
    Some(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return None,
    })
}

fn val<R: Read + Seek>(r: &mut R, t: u32, keep: bool) -> std::io::Result<V> {
    Ok(match t {
        0 => V::U(rd::<1, _>(r)?[0] as u64),
        1 => V::I(rd::<1, _>(r)?[0] as i8 as i64),
        2 => V::U(u16::from_le_bytes(rd::<2, _>(r)?) as u64),
        3 => V::I(i16::from_le_bytes(rd::<2, _>(r)?) as i64),
        4 => V::U(u32_(r)? as u64),
        5 => V::I(i32::from_le_bytes(rd::<4, _>(r)?) as i64),
        6 => V::F(f32::from_le_bytes(rd::<4, _>(r)?) as f64),
        7 => V::B(rd::<1, _>(r)?[0] != 0),
        8 => {
            let s = str_(r)?;
            if keep { V::S(s) } else { V::Skip }
        }
        9 => {
            let it = u32_(r)?;
            let n = u64_(r)?;
            if let (Some(sz), false) = (elem_size(it), keep && n <= 512) {
                r.seek(SeekFrom::Current(sz * n as i64))?;
                V::Skip
            } else {
                let mut a = Vec::new();
                for _ in 0..n {
                    a.push(val(r, it, keep && n <= 512)?);
                }
                if keep { V::Arr(a) } else { V::Skip }
            }
        }
        10 => V::U(u64_(r)?),
        11 => V::I(i64::from_le_bytes(rd::<8, _>(r)?)),
        12 => V::F(f64::from_le_bytes(rd::<8, _>(r)?)),
        _ => return Err(std::io::Error::other("bad gguf type")),
    })
}

/// Read a GGUF file's header. Cheap: stops after the metadata section.
pub fn read(path: &Path) -> Option<GgufInfo> {
    let f = std::fs::File::open(path).ok()?;
    let file_bytes = f.metadata().ok()?.len();
    let mut r = std::io::BufReader::new(f);
    if &rd::<4, _>(&mut r).ok()? != b"GGUF" {
        return None;
    }
    let _ver = u32_(&mut r).ok()?;
    let _tensors = u64_(&mut r).ok()?;
    let nkv = u64_(&mut r).ok()?;
    let mut kv: HashMap<String, V> = HashMap::new();
    for _ in 0..nkv {
        let k = str_(&mut r).ok()?;
        let t = u32_(&mut r).ok()?;
        // Keep everything except giant arrays (tokenizer vocab).
        let keep = !k.starts_with("tokenizer.");
        let v = val(&mut r, t, keep).ok()?;
        if keep {
            kv.insert(k, v);
        }
    }
    let arch = match kv.get("general.architecture") {
        Some(V::S(s)) => s.clone(),
        _ => String::new(),
    };
    let get = |k: &str| kv.get(&format!("{arch}.{k}")).and_then(|v| v.as_u32());
    let heads = get("attention.head_count").unwrap_or(0);
    let embd = get("embedding_length").unwrap_or(0);
    let head_dim = if heads > 0 { embd / heads } else { 0 };
    let _ = V::B(false);
    Some(GgufInfo {
        name: match kv.get("general.name") {
            Some(V::S(s)) => s.clone(),
            _ => String::new(),
        },
        ctx_train: get("context_length").unwrap_or(0),
        layers: get("block_count").unwrap_or(0),
        kv_heads: get("attention.head_count_kv").unwrap_or(heads),
        key_len: get("attention.key_length").unwrap_or(head_dim),
        value_len: get("attention.value_length").unwrap_or(head_dim),
        sliding_window: get("attention.sliding_window").unwrap_or(0),
        arch,
        file_bytes,
    })
}

/// Bytes per element of a KV cache type (llama.cpp -ctk/-ctv).
pub fn kv_type_bytes(kind: &str) -> f64 {
    match kind {
        "q8_0" => 34.0 / 32.0,
        "q4_0" => 18.0 / 32.0,
        "f32" => 4.0,
        _ => 2.0,
    }
}

impl GgufInfo {
    /// How many layers keep the full context. Sliding-window archs keep most
    /// layers at the window size (llama.cpp's SWA cache): Gemma 3 uses 5 local
    /// : 1 global, Gemma 2 alternates 1:1.
    fn full_layers(&self) -> f64 {
        if self.sliding_window == 0 {
            return self.layers as f64;
        }
        match self.arch.as_str() {
            "gemma3" | "gemma3n" => (self.layers as f64 / 6.0).ceil(),
            "gemma2" | "cohere2" => (self.layers as f64 / 2.0).ceil(),
            _ => self.layers as f64,
        }
    }

    /// KV cache bytes for a given context size and cache type.
    pub fn kv_bytes(&self, ctx: u32, kind: &str) -> u64 {
        let per_layer_tok = self.kv_heads as f64 * (self.key_len + self.value_len) as f64 * kv_type_bytes(kind);
        let full = self.full_layers();
        let swa_layers = self.layers as f64 - full;
        let swa_ctx = (self.sliding_window as f64).min(ctx as f64);
        (per_layer_tok * (full * ctx as f64 + swa_layers * swa_ctx)) as u64
    }

    /// Largest context (multiple of 1024, <= trained ctx) whose model + KV +
    /// overhead fits in `budget_bytes`.
    pub fn max_ctx_for(&self, budget_bytes: u64, extra_bytes: u64, kind: &str) -> u32 {
        let overhead: u64 = 700 * 1024 * 1024 + extra_bytes; // compute buffers + projector
        let need_fixed = self.file_bytes + overhead;
        if budget_bytes <= need_fixed {
            return 0;
        }
        let cap = if self.ctx_train > 0 { self.ctx_train } else { 131072 };
        let mut lo = 0u32;
        let mut hi = cap / 1024;
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if need_fixed + self.kv_bytes(mid * 1024, kind) <= budget_bytes {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo * 1024
    }
}

/// Whether a model fits fully on the GPU, partly (some layers on CPU), or not
/// reasonably at all.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fit {
    Fits,
    Partial,
    TooBig,
}

impl Fit {
    pub fn label(&self) -> &'static str {
        match self {
            Fit::Fits => "Fits GPU",
            Fit::Partial => "Partly on GPU",
            Fit::TooBig => "Too big",
        }
    }
}

/// Fit verdict from a file size alone (before download): weights + ~1 GB for
/// an 8K KV cache and buffers vs VRAM, with system RAM as the spill-over.
pub fn fit_by_size(model_bytes: u64, vram_bytes: u64) -> Fit {
    let need = model_bytes + 1_000_000_000;
    if need <= vram_bytes {
        Fit::Fits
    } else if model_bytes <= vram_bytes * 3 {
        Fit::Partial
    } else {
        Fit::TooBig
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen3_4b() -> GgufInfo {
        GgufInfo { arch: "qwen3".into(), ctx_train: 262144, layers: 36, kv_heads: 8, key_len: 128, value_len: 128, file_bytes: 2_990_000_000, ..Default::default() }
    }

    #[test]
    fn kv_math_matches_hand_numbers() {
        let q = qwen3_4b();
        // 36 * 8 * 256 * 2 bytes = 147456 B/token; 8K = 1.125 GiB
        assert_eq!(q.kv_bytes(1, "f16"), 147456);
        assert_eq!(q.kv_bytes(8192, "f16"), 147456 * 8192);
        assert!(q.kv_bytes(8192, "q8_0") < q.kv_bytes(8192, "f16") * 6 / 10);
        let g = GgufInfo { arch: "gemma3".into(), ctx_train: 131072, layers: 34, kv_heads: 4, key_len: 256, value_len: 256, sliding_window: 1024, file_bytes: 2_490_000_000, ..Default::default() };
        // 6 global layers keep full ctx.
        let per = 4.0 * 512.0 * 2.0;
        let want = (per * (6.0 * 131072.0 + 28.0 * 1024.0)) as u64;
        assert_eq!(g.kv_bytes(131072, "f16"), want);
    }

    #[test]
    fn max_ctx_fits_budget() {
        let q = qwen3_4b();
        let budget = 7_500_000_000u64;
        let c = q.max_ctx_for(budget, 0, "f16");
        assert!(c > 16384 && c < 40000, "{c}");
        assert!(q.max_ctx_for(budget, 0, "q8_0") > c);
        assert_eq!(c % 1024, 0);
        assert_eq!(q.max_ctx_for(1_000_000_000, 0, "f16"), 0);
    }

    #[test]
    fn fit_verdicts() {
        let v = 8_000_000_000;
        assert_eq!(fit_by_size(2_500_000_000, v), Fit::Fits);
        assert_eq!(fit_by_size(12_000_000_000, v), Fit::Partial);
        assert_eq!(fit_by_size(40_000_000_000, v), Fit::TooBig);
    }

    /// LX_MODEL=path.gguf cargo test gguf_real -- --ignored --nocapture
    #[test]
    #[ignore]
    fn gguf_real() {
        let p = std::env::var("LX_MODEL").expect("LX_MODEL");
        let i = read(Path::new(&p)).expect("read gguf");
        eprintln!("{i:?}");
        eprintln!("kv 8K f16 = {} MiB", i.kv_bytes(8192, "f16") / 1048576);
        eprintln!("max ctx in 7.5GB f16 = {}", i.max_ctx_for(7_500_000_000, 0, "f16"));
        assert!(i.ctx_train > 0 && i.layers > 0);
    }
}
