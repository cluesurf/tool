// Handing an address to the platform for a Rust program (device-layer-0014), docked by ../open.tree as
// `<global:native-open>`. Enforces an explicit URI scheme allowlist (`https`, `http`, `mailto`),
// passes `--` before the address on macOS (`open`) and Linux (`xdg-open`), and uses Win32
// `ShellExecuteW` on Windows (never `rundll32`). There is no share sheet on a desktop, so sharing
// answers `unavailable`.
mod native_open {
    use std::process::{Command, Stdio};

    #[cfg(windows)]
    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            hwnd: *mut std::ffi::c_void,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> isize;
    }

    fn is_allowed_address(raw: &str) -> bool {
        if raw.is_empty() || raw.len() > 8192 {
            return false;
        }
        if raw.starts_with('-') || raw.chars().any(|c| c.is_control()) {
            return false;
        }
        if raw != raw.trim() {
            return false;
        }
        let Some((scheme_raw, rest)) = raw.split_once(':') else {
            return false;
        };
        if rest.is_empty() {
            return false;
        }
        let scheme = scheme_raw.to_ascii_lowercase();
        match scheme.as_str() {
            "https" | "http" => {
                if !rest.starts_with("//") {
                    return false;
                }
                let after_slashes = &rest[2..];
                let authority = after_slashes
                    .split(['/', '?', '#'])
                    .next()
                    .unwrap_or("");
                !authority.is_empty() && !authority.contains('\\') && !authority.chars().any(|c| c.is_whitespace())
            }
            "mailto" => !rest.chars().any(|c| c.is_whitespace()),
            _ => false,
        }
    }

    #[cfg(windows)]
    fn open_windows_address(address: &str) -> bool {
        let verb: Vec<u16> = "open\0".encode_utf16().collect();
        let target: Vec<u16> = address.encode_utf16().chain(std::iter::once(0)).collect();
        let result = unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                verb.as_ptr(),
                target.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                1,
            )
        };
        result > 32
    }

    // opened, or unavailable when nothing handles the address (or it fails the scheme allowlist)
    pub fn address(address: String) -> String {
        if !is_allowed_address(&address) {
            return "unavailable".to_string();
        }
        #[cfg(windows)]
        {
            return if open_windows_address(&address) {
                "opened".to_string()
            } else {
                "unavailable".to_string()
            };
        }
        #[cfg(not(windows))]
        {
            let ran = if cfg!(target_os = "macos") {
                Command::new("open")
                    .args(["--", &address])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
            } else {
                Command::new("xdg-open")
                    .args(["--", &address])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
            };
            if ran.map(|status| status.success()).unwrap_or(false) {
                "opened".to_string()
            } else {
                "unavailable".to_string()
            }
        }
    }
}
