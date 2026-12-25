// minimal-shim-ok: Thin 3-OS Rust keychain CLI wrapper (macOS security, Linux secret-tool, Windows Credential Manager) with stdin-only secret transfer.
mod secret_vault {
    use std::io::{ErrorKind, Write};
    use std::process::{Command, Output, Stdio};

    fn run_cli(cmd: &str, args: &[&str], stdin_data: Option<&str>, envs: &[(&str, &str)]) -> Result<Output, String> {
        let mut command = Command::new(cmd);
        command.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
        command.stdin(if stdin_data.is_some() { Stdio::piped() } else { Stdio::null() });
        for (k, v) in envs { command.env(k, v); }
        let mut child = match command.spawn() {
            Ok(c) => c,
            Err(e) if e.kind() == ErrorKind::NotFound => return Err(format!("unsupported:{} binary unavailable", cmd)),
            Err(e) => return Err(format!("backend-failure:{}", e)),
        };
        if let Some(payload) = stdin_data {
            if let Some(mut pipe) = child.stdin.take() {
                if let Err(e) = pipe.write_all(payload.as_bytes()) { return Err(format!("backend-failure:{}", e)); }
            }
        }
        child.wait_with_output().map_err(|e| format!("backend-failure:{}", e))
    }

    fn classify_err(out: &Output, tool: &str) -> String {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let low = err.to_lowercase();
        if low.contains("not allowed") || low.contains("denied") || low.contains("locked") {
            return format!("permission-denied:{}", if err.is_empty() { "keychain denied" } else { &err });
        }
        if low.contains("dbus") || low.contains("cannot autolaunch") || low.contains("not recognized") {
            return format!("unsupported:{}", if err.is_empty() { "daemon unavailable" } else { &err });
        }
        format!("backend-failure:{}", if err.is_empty() { format!("{} failed", tool) } else { err })
    }

    pub fn get_secret(service: String, account: String) -> String {
        #[cfg(target_os = "macos")]
        {
            match run_cli("security", &["find-generic-password", "-s", &service, "-a", &account, "-w"], None, &[]) {
                Ok(o) if o.status.success() => format!("value:{}", String::from_utf8_lossy(&o.stdout).trim_end_matches(&['\r', '\n'][..])),
                Ok(o) if o.status.code() == Some(44) => "absent".to_string(),
                Ok(o) => classify_err(&o, "security"),
                Err(e) => e,
            }
        }
        #[cfg(target_os = "linux")]
        {
            match run_cli("secret-tool", &["lookup", "service", &service, "account", &account], None, &[]) {
                Ok(o) if o.status.success() => format!("value:{}", String::from_utf8_lossy(&o.stdout).trim_end_matches(&['\r', '\n'][..])),
                Ok(o) if o.status.code() == Some(1) && o.stderr.is_empty() => "absent".to_string(),
                Ok(o) => classify_err(&o, "secret-tool"),
                Err(e) => e,
            }
        }
        #[cfg(target_os = "windows")]
        {
            let s = "(Get-StoredCredential -Target ($env:FATE_VAULT_SERVICE + \":\" + $env:FATE_VAULT_ACCOUNT)).GetNetworkCredential().Password";
            match run_cli("powershell", &["-NoProfile", "-NonInteractive", "-Command", s], None, &[("FATE_VAULT_SERVICE", &service), ("FATE_VAULT_ACCOUNT", &account)]) {
                Ok(o) if o.status.success() => format!("value:{}", String::from_utf8_lossy(&o.stdout).trim_end_matches(&['\r', '\n'][..])),
                Ok(o) => classify_err(&o, "powershell"),
                Err(e) => e,
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        { let _ = (service, account); "unsupported:no OS keychain driver".to_string() }
    }

    pub fn set_secret(service: String, account: String, secret: String) -> String {
        #[cfg(target_os = "macos")]
        {
            let mut hex = String::with_capacity(secret.len() * 2);
            for b in secret.as_bytes() { hex.push_str(&format!("{:02x}", b)); }
            let esc = |s: &str| format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""));
            let flag = if hex.is_empty() { "-w \"\"".to_string() } else { format!("-X {}", hex) };
            let line = format!("add-generic-password -U -s {} -a {} {}\n", esc(&service), esc(&account), flag);
            match run_cli("security", &["-i"], Some(&line), &[]) {
                Ok(o) if o.status.success() && !String::from_utf8_lossy(&o.stderr).contains("SecKeychain") => "saved".to_string(),
                Ok(o) => classify_err(&o, "security"),
                Err(e) => e,
            }
        }
        #[cfg(target_os = "linux")]
        {
            let label = format!("--label={}", service);
            match run_cli("secret-tool", &["store", &label, "service", &service, "account", &account], Some(&secret), &[]) {
                Ok(o) if o.status.success() => "saved".to_string(),
                Ok(o) => classify_err(&o, "secret-tool"),
                Err(e) => e,
            }
        }
        #[cfg(target_os = "windows")]
        {
            let s = "$b = [Console]::In.ReadToEnd(); New-StoredCredential -Target ($env:FATE_VAULT_SERVICE + \":\" + $env:FATE_VAULT_ACCOUNT) -UserName $env:FATE_VAULT_ACCOUNT -Password $b -Persist LocalMachine | Out-Null";
            match run_cli("powershell", &["-NoProfile", "-NonInteractive", "-Command", s], Some(&secret), &[("FATE_VAULT_SERVICE", &service), ("FATE_VAULT_ACCOUNT", &account)]) {
                Ok(o) if o.status.success() => "saved".to_string(),
                Ok(o) => classify_err(&o, "powershell"),
                Err(e) => e,
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        { let _ = (service, account, secret); "unsupported:no OS keychain driver".to_string() }
    }

    pub fn remove_secret(service: String, account: String) -> String {
        #[cfg(target_os = "macos")]
        {
            match run_cli("security", &["delete-generic-password", "-s", &service, "-a", &account], None, &[]) {
                Ok(o) if o.status.success() => "removed".to_string(),
                Ok(o) if o.status.code() == Some(44) => "absent".to_string(),
                Ok(o) => classify_err(&o, "security"),
                Err(e) => e,
            }
        }
        #[cfg(target_os = "linux")]
        {
            match run_cli("secret-tool", &["clear", "service", &service, "account", &account], None, &[]) {
                Ok(o) if o.status.success() => "removed".to_string(),
                Ok(o) => classify_err(&o, "secret-tool"),
                Err(e) => e,
            }
        }
        #[cfg(target_os = "windows")]
        {
            let s = "Remove-StoredCredential -Target ($env:FATE_VAULT_SERVICE + \":\" + $env:FATE_VAULT_ACCOUNT)";
            match run_cli("powershell", &["-NoProfile", "-NonInteractive", "-Command", s], None, &[("FATE_VAULT_SERVICE", &service), ("FATE_VAULT_ACCOUNT", &account)]) {
                Ok(o) if o.status.success() => "removed".to_string(),
                Ok(o) => classify_err(&o, "powershell"),
                Err(e) => e,
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        { let _ = (service, account); "unsupported:no OS keychain driver".to_string() }
    }
}
