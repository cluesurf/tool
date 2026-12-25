use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn locate_slangc() -> PathBuf {
    if let Ok(explicit) = env::var("SLANGC") {
        let candidate = PathBuf::from(explicit);
        if candidate.is_file() {
            return candidate;
        }
    }
    if let Ok(home) = env::var("HOME") {
        let local_candidate = PathBuf::from(home).join(".local/slang/bin/slangc");
        if local_candidate.is_file() {
            return local_candidate;
        }
    }
    PathBuf::from("slangc")
}

fn locate_term_binary() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("FATE_BIN").or_else(|_| env::var("TERM_BIN")) {
        let candidate = PathBuf::from(explicit);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Ok(home) = env::var("HOME") {
        let local_fate = PathBuf::from(&home).join(".base/@fate/code/call/fate");
        if local_fate.is_file() {
            return Some(local_fate);
        }
        let local_candidate = PathBuf::from(home).join(".base/@term/code/call/term");
        if local_candidate.is_file() {
            return Some(local_candidate);
        }
    }
    None
}

fn emit_slang_from_pure_term(graphics_deck_root: &Path, slang_out_directory: &Path) {
    fs::create_dir_all(slang_out_directory).expect("Create generated slang directory");

    let term_line_js = env::var("FATE_LINE_JS").or_else(|_| env::var("TERM_LINE_JS"))
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let candidates = [
                graphics_deck_root.join("../../../fate/host/line.js"),
                graphics_deck_root.join("../../../../fate/host/line.js"),
                graphics_deck_root.join("../../../deck/fate/host/line.js"),
                graphics_deck_root.join("../../../../deck/fate/host/line.js"),
            ];
            candidates.into_iter().find_map(|p| p.canonicalize().ok())
        });

    if let Some(tool_root) = graphics_deck_root.parent().and_then(|p| p.parent()) {
        let local_link = graphics_deck_root.join("link");
        let root_link = tool_root.join("link");
        if root_link.is_dir() {
            let _ = fs::create_dir_all(&local_link);
            for scope in ["@tool", "@fate", "@term"] {
                let dst = local_link.join(scope);
                let src = root_link.join(scope);
                if !dst.exists() && src.exists() {
                    #[cfg(unix)]
                    let _ = std::os::unix::fs::symlink(&src, &dst);
                }
            }
        }
        // Fallback for clean checkouts/build Macs without root `link/`: link sibling decks directly
        let tool_scope = local_link.join("@tool");
        if !tool_scope.join("grammar").exists() {
            let _ = fs::create_dir_all(&tool_scope);
            for sibling in ["grammar", "display", "storage"] {
                let src = tool_root.join("deck").join(sibling);
                let dst = tool_scope.join(sibling);
                if src.is_dir() && !dst.exists() {
                    #[cfg(unix)]
                    let _ = std::os::unix::fs::symlink(&src, &dst);
                }
            }
        }
    }

    let (run_dir, emit_target) = (graphics_deck_root.to_path_buf(), "code/shader/engine/emit.fate");

    let output = if let Some(ref line_js) = term_line_js {
        Command::new("node")
            .arg(line_js)
            .arg("run")
            .arg(emit_target)
            .current_dir(&run_dir)
            .env("SHADER_OUTPUT_DIRECTORY", slang_out_directory)
            .output()
            .expect("Execute pure-Term shader emitter via host/line.js")
    } else {
        let term_bin = locate_term_binary().unwrap_or_else(|| PathBuf::from("term"));
        Command::new(&term_bin)
            .arg("run")
            .arg("--environment")
            .arg("node")
            .arg(emit_target)
            .current_dir(&run_dir)
            .env("SHADER_OUTPUT_DIRECTORY", slang_out_directory)
            .output()
            .unwrap_or_else(|error| {
                panic!(
                    "Execute pure-Term shader emitter via {}: {error}",
                    term_bin.display()
                )
            })
    };

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!("Pure-Term shader emission failed:\n{stdout}\n{stderr}");
    }
}

fn compile_slang_to_wgsl(
    slangc: &Path,
    slang_directory: &Path,
    output_directory: &Path,
    stem: &str,
) {
    let source_path = slang_directory.join(format!("{stem}.slang"));
    let output_path = output_directory.join(format!("{stem}.wgsl"));

    let output = Command::new(slangc)
        .arg(&source_path)
        .arg("-I")
        .arg(slang_directory)
        .arg("-target")
        .arg("wgsl")
        .arg("-matrix-layout-column-major")
        .arg("-o")
        .arg(&output_path)
        .output()
        .unwrap_or_else(|error| {
            panic!(
                "Failed to execute Khronos slangc at {}: {error}",
                slangc.display()
            )
        });

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        panic!(
            "Khronos slangc failed compiling Term-generated {}:\n{}\n{}",
            source_path.display(),
            stdout,
            stderr
        );
    }
}

fn main() {
    let manifest_directory = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let graphics_deck_root = manifest_directory
        .join("../../..")
        .canonicalize()
        .expect("Resolve deck/graphics root");
    let output_directory = PathBuf::from(env::var("OUT_DIR").unwrap());
    let slang_directory = output_directory.join("generated-slang");
    let slangc = locate_slangc();

    println!("cargo:rerun-if-env-changed=SLANGC");
    println!("cargo:rerun-if-env-changed=FATE_BIN");
    for file in [
        "ast.fate",
        "common.fate",
        "openpbr.fate",
        "shadows.fate",
        "ibl-bake.fate",
        "sky.fate",
        "scene.fate",
        "composite.fate",
        "emit.fate",
    ] {
        let watched = graphics_deck_root
            .join("code/shader/engine")
            .join(file);
        println!("cargo:rerun-if-changed={}", watched.display());
    }

    emit_slang_from_pure_term(&graphics_deck_root, &slang_directory);

    for stem in ["ibl_bake", "sky", "scene", "composite"] {
        compile_slang_to_wgsl(&slangc, &slang_directory, &output_directory, stem);
    }
}
