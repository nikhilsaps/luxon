//! Small Windows helpers over raw FFI (no extra crates):
//! - a process-wide Job Object so child processes (llama-server, MCP servers,
//!   Fermion) die with luxon, even on a force-kill;
//! - DPAPI encryption for API keys at rest;
//! - show / hide / focus the main window from tray and hotkey handlers;
//! - NVIDIA VRAM query via nvidia-smi.

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    pub type Handle = *mut c_void;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimit {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        min_ws: usize,
        max_ws: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        a: u64,
        b: u64,
        c: u64,
        d: u64,
        e: u64,
        f: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimit {
        basic: BasicLimit,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory: usize,
        peak_job_memory: usize,
    }

    #[repr(C)]
    pub struct Blob {
        pub len: u32,
        pub data: *mut u8,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attr: *const c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, class: i32, info: *const c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
        pub fn LocalFree(mem: *mut c_void) -> *mut c_void;
    }

    #[link(name = "crypt32")]
    extern "system" {
        pub fn CryptProtectData(
            input: *const Blob,
            desc: *const u16,
            entropy: *const Blob,
            reserved: *const c_void,
            prompt: *const c_void,
            flags: u32,
            out: *mut Blob,
        ) -> i32;
        pub fn CryptUnprotectData(
            input: *const Blob,
            desc: *mut *mut u16,
            entropy: *const Blob,
            reserved: *const c_void,
            prompt: *const c_void,
            flags: u32,
            out: *mut Blob,
        ) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        pub fn ShowWindow(hwnd: isize, cmd: i32) -> i32;
        pub fn SetForegroundWindow(hwnd: isize) -> i32;
        pub fn IsWindowVisible(hwnd: isize) -> i32;
    }

    const JOB_EXTENDED_LIMIT_INFO: i32 = 9;
    const KILL_ON_JOB_CLOSE: u32 = 0x2000;

    /// The job handle, created once and never closed: when luxon exits (or
    /// is killed) Windows closes it and kills every process inside.
    pub fn job() -> Option<usize> {
        static JOB: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        *JOB.get_or_init(|| unsafe {
            let h = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if h.is_null() {
                return None;
            }
            let mut info = ExtendedLimit::default();
            info.basic.limit_flags = KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                h,
                JOB_EXTENDED_LIMIT_INFO,
                &info as *const _ as *const c_void,
                std::mem::size_of::<ExtendedLimit>() as u32,
            );
            if ok == 0 {
                return None;
            }
            Some(h as usize)
        })
    }

    pub fn assign(process: Handle) -> bool {
        match job() {
            Some(j) => unsafe { AssignProcessToJobObject(j as Handle, process) != 0 },
            None => false,
        }
    }
}

/// Put a spawned child in luxon's kill-on-close job. Returns true on success.
pub fn adopt(child: &std::process::Child) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        win::assign(child.as_raw_handle() as win::Handle)
    }
    #[cfg(not(windows))]
    {
        let _ = child;
        false
    }
}

const DPAPI_PREFIX: &str = "dpapi:";

/// Encrypt a secret for the current Windows user (DPAPI). Empty stays empty.
/// Falls back to the plain value if encryption is unavailable.
pub fn protect(plain: &str) -> String {
    if plain.is_empty() || plain.starts_with(DPAPI_PREFIX) {
        return plain.to_owned();
    }
    #[cfg(windows)]
    unsafe {
        use base64::Engine as _;
        let mut bytes = plain.as_bytes().to_vec();
        let input = win::Blob { len: bytes.len() as u32, data: bytes.as_mut_ptr() };
        let mut out = win::Blob { len: 0, data: std::ptr::null_mut() };
        // CRYPTPROTECT_UI_FORBIDDEN = 1
        let ok = win::CryptProtectData(&input, std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), 1, &mut out);
        if ok == 0 || out.data.is_null() {
            return plain.to_owned();
        }
        let enc = std::slice::from_raw_parts(out.data, out.len as usize).to_vec();
        win::LocalFree(out.data as *mut _);
        return format!("{DPAPI_PREFIX}{}", base64::engine::general_purpose::STANDARD.encode(enc));
    }
    #[allow(unreachable_code)]
    plain.to_owned()
}

/// Decrypt a value written by `protect`. Plain (legacy) values pass through.
pub fn unprotect(stored: &str) -> String {
    let Some(b64) = stored.strip_prefix(DPAPI_PREFIX) else {
        return stored.to_owned();
    };
    #[cfg(windows)]
    unsafe {
        use base64::Engine as _;
        let Ok(mut bytes) = base64::engine::general_purpose::STANDARD.decode(b64) else {
            return String::new();
        };
        let input = win::Blob { len: bytes.len() as u32, data: bytes.as_mut_ptr() };
        let mut out = win::Blob { len: 0, data: std::ptr::null_mut() };
        let ok = win::CryptUnprotectData(&input, std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), std::ptr::null(), 1, &mut out);
        if ok == 0 || out.data.is_null() {
            return String::new();
        }
        let dec = std::slice::from_raw_parts(out.data, out.len as usize).to_vec();
        win::LocalFree(out.data as *mut _);
        return String::from_utf8(dec).unwrap_or_default();
    }
    #[allow(unreachable_code)]
    String::new()
}

pub fn is_protected(s: &str) -> bool {
    s.starts_with(DPAPI_PREFIX)
}

/// Show + restore + focus a native window (works when hidden or minimized).
pub fn show_window(hwnd: isize) {
    #[cfg(windows)]
    unsafe {
        const SW_RESTORE: i32 = 9;
        const SW_SHOW: i32 = 5;
        win::ShowWindow(hwnd, SW_SHOW);
        win::ShowWindow(hwnd, SW_RESTORE);
        win::SetForegroundWindow(hwnd);
    }
    #[cfg(not(windows))]
    let _ = hwnd;
}

pub fn hide_window(hwnd: isize) {
    #[cfg(windows)]
    unsafe {
        win::ShowWindow(hwnd, 0);
    }
    #[cfg(not(windows))]
    let _ = hwnd;
}

pub fn window_visible(hwnd: isize) -> bool {
    #[cfg(windows)]
    unsafe {
        return win::IsWindowVisible(hwnd) != 0;
    }
    #[allow(unreachable_code)]
    true
}

/// GPU summary from nvidia-smi: (name, total MiB, used MiB). None = no NVIDIA.
#[derive(Clone, Debug)]
pub struct Gpu {
    pub name: String,
    pub total_mb: u64,
    pub used_mb: u64,
}

pub fn nvidia_gpu() -> Option<Gpu> {
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args(["--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"]);
    no_window(&mut cmd);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let line = s.lines().next()?;
    let parts: Vec<&str> = line.split(',').map(|x| x.trim()).collect();
    if parts.len() < 3 {
        return None;
    }
    Some(Gpu {
        name: parts[0].to_owned(),
        total_mb: parts[1].parse().ok()?,
        used_mb: parts[2].parse().ok()?,
    })
}

#[cfg(windows)]
pub fn no_window(cmd: &mut std::process::Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
pub fn no_window(_cmd: &mut std::process::Command) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpapi_roundtrip() {
        let enc = protect("sk-test-123");
        if cfg!(windows) {
            assert!(is_protected(&enc));
            assert!(!enc.contains("sk-test"));
        }
        assert_eq!(unprotect(&enc), "sk-test-123");
        assert_eq!(unprotect("plain-legacy"), "plain-legacy");
        assert_eq!(protect(""), "");
    }

    #[test]
    fn job_adopts_child() {
        if !cfg!(windows) {
            return;
        }
        let mut c = std::process::Command::new("cmd")
            .args(["/C", "ping -n 3 127.0.0.1 >NUL"])
            .spawn()
            .unwrap();
        assert!(adopt(&c));
        let _ = c.kill();
        let _ = c.wait();
    }

    /// Run by a script that hard-kills this test process, then checks the
    /// printed child PID is gone (kill-on-close job).
    #[test]
    #[ignore]
    fn orphan_real() {
        let c = std::process::Command::new("ping").args(["-n", "120", "127.0.0.1"]).spawn().unwrap();
        assert!(adopt(&c));
        let _ = std::fs::write(std::env::temp_dir().join("lx_orphan_pid.txt"), c.id().to_string());
        std::thread::sleep(std::time::Duration::from_secs(60));
    }
}
