// A file the person picks, for a Rust program (term-device-layer-0001), docked by ../files.tree as
// `<global:native-files>`. No crate: the platform's own open dialog through the tool every desktop of its kind has,
// `zenity --file-selection` (GTK) or `kdialog --getopenfilename` (KDE) on Linux, an OpenFileDialog from PowerShell on
// Windows, and `choose file` through `osascript` on a Mac. What the person chose is copied into a folder of the app's
// own under the temporary directory, its last part the name the person saw, so the app reads a file of its own and
// never a location it was lent, as on Apple.
mod native_files {
    use std::path::Path;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static PICKED: AtomicUsize = AtomicUsize::new(0);

    // the dialog, from Windows PowerShell; the filter through the environment, so no text is read as script
    const DIALOG: &str = "Add-Type -AssemblyName System.Windows.Forms; \
        $dialog = New-Object System.Windows.Forms.OpenFileDialog; \
        $dialog.Filter = $env:TERM_PICK_FILTER; \
        if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Out.Write($dialog.FileName) } else { exit 1 }";

    const AUDIO: [&str; 8] = ["wav", "mp3", "m4a", "aac", "flac", "ogg", "aif", "aiff"];

    // the extensions a kind offers, none for anything
    fn extensions(kind: &str) -> Vec<&'static str> {
        match kind {
            "audio" => AUDIO.to_vec(),
            "json" => vec!["json"],
            _ => vec![],
        }
    }

    // what one dialog said: the path chosen, a cancel, or no such tool
    enum Asked {
        Chose(String),
        Cancelled,
        Missing,
    }

    fn ask(command: &mut Command) -> Asked {
        match command.stdin(Stdio::null()).stderr(Stdio::null()).output() {
            Ok(output) if output.status.success() => {
                let path = String::from_utf8_lossy(&output.stdout).trim_end_matches(['\r', '\n']).to_string();
                if path.is_empty() { Asked::Cancelled } else { Asked::Chose(path) }
            }
            Ok(_) => Asked::Cancelled,
            Err(_) => Asked::Missing,
        }
    }

    fn dialog(kind: &str) -> Asked {
        let offered = extensions(kind);
        if cfg!(windows) {
            let filter = if offered.is_empty() {
                "All files|*.*".to_string()
            } else {
                let patterns = offered.iter().map(|one| format!("*.{}", one)).collect::<Vec<_>>().join(";");
                format!("{}|{}", kind, patterns)
            };
            return ask(Command::new("powershell").args(["-NoProfile", "-NonInteractive", "-STA", "-Command", DIALOG]).env("TERM_PICK_FILTER", filter));
        }
        if cfg!(target_os = "macos") {
            // the types as uniform type identifiers, the kinds macOS filters by
            let script = match kind {
                "audio" => "POSIX path of (choose file of type {\"public.audio\"})",
                "json" => "POSIX path of (choose file of type {\"public.json\"})",
                _ => "POSIX path of (choose file)",
            };
            return ask(Command::new("osascript").args(["-e", script]));
        }
        let mut zenity = Command::new("zenity");
        zenity.arg("--file-selection");
        if !offered.is_empty() {
            let patterns = offered.iter().map(|one| format!("*.{}", one)).collect::<Vec<_>>().join(" ");
            zenity.arg(format!("--file-filter={} | {}", kind, patterns));
        }
        match ask(&mut zenity) {
            Asked::Missing => {
                let filter = offered.iter().map(|one| format!("*.{}", one)).collect::<Vec<_>>().join(" ");
                ask(Command::new("kdialog").args(["--getopenfilename", ".", &filter]))
            }
            answered => answered,
        }
    }

    fn random_temp_token() -> String {
        let mut raw = [0u8; 16];
        let mut filled = false;
        #[cfg(unix)]
        {
            use std::io::Read;
            if let Ok(mut urandom) = std::fs::File::open("/dev/urandom") {
                if urandom.read_exact(&mut raw).is_ok() {
                    filled = true;
                }
            }
        }
        if !filled {
            use std::collections::hash_map::RandomState;
            use std::hash::{BuildHasher, Hasher};
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let seq = PICKED.fetch_add(1, Ordering::SeqCst) as u64;
            let pid = std::process::id() as u64;
            let mut h1 = RandomState::new().build_hasher();
            h1.write_u128(nanos);
            h1.write_u64(pid);
            h1.write_u64(seq);
            let mut h2 = RandomState::new().build_hasher();
            h2.write_u64(seq.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            h2.write_u128(nanos.rotate_left(37));
            raw[..8].copy_from_slice(&h1.finish().to_le_bytes());
            raw[8..].copy_from_slice(&h2.finish().to_le_bytes());
        }
        let mut hex = String::with_capacity(32);
        for b in raw {
            hex.push_str(&format!("{:02x}", b));
        }
        hex
    }

    fn create_private_temp_dir() -> std::io::Result<std::path::PathBuf> {
        let base = std::env::temp_dir();
        for _ in 0..16 {
            let candidate = base.join(format!("fate-picked-{}", random_temp_token()));
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&candidate) {
                Ok(()) => return Ok(candidate),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique private temp directory",
        ))
    }

    fn is_safe_single_filename(name: &std::ffi::OsStr) -> bool {
        let path = Path::new(name);
        let mut comps = path.components();
        matches!(
            (comps.next(), comps.next()),
            (Some(std::path::Component::Normal(_)), None)
        )
    }

    // `file <path>` (the copy), cancelled, or unavailable where no dialog could be put up or the choice was not a file
    pub fn pick(kind: String) -> String {
        match dialog(&kind) {
            Asked::Missing => "unavailable".to_string(),
            Asked::Cancelled => "cancelled".to_string(),
            Asked::Chose(path) => {
                let source = Path::new(&path);
                let name = match source.file_name() {
                    Some(name) if source.is_file() && is_safe_single_filename(name) => name.to_owned(),
                    _ => return "unavailable".to_string(),
                };
                let folder = match create_private_temp_dir() {
                    Ok(dir) => dir,
                    Err(_) => return "unavailable".to_string(),
                };
                let copy = folder.join(name);
                let copied = (|| -> std::io::Result<()> {
                    let mut src_file = std::fs::File::open(source)?;
                    let mut opts = std::fs::OpenOptions::new();
                    opts.write(true).create_new(true);
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::OpenOptionsExt;
                        opts.mode(0o600);
                    }
                    let mut dst_file = opts.open(&copy)?;
                    std::io::copy(&mut src_file, &mut dst_file)?;
                    Ok(())
                })();
                match copied {
                    Ok(()) => format!("file {}", copy.display()),
                    Err(_) => "unavailable".to_string(),
                }
            }
        }
    }
}
