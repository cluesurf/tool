use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn locate_slangc() -> PathBuf {
    if let Ok(explicit) = env::var("SLANGC") {
        let candidate = PathBuf::from(explicit);
        if candidate.is_file() { return candidate; }
    }
    if let Ok(home) = env::var("HOME") {
        let local_candidate = PathBuf::from(home).join(".local/slang/bin/slangc");
        if local_candidate.is_file() { return local_candidate; }
    }
    PathBuf::from("slangc")
}

fn locate_term_binary() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("FATE_BIN").or_else(|_| env::var("TERM_BIN")) {
        let candidate = PathBuf::from(explicit);
        if candidate.is_file() { return Some(candidate); }
    }
    if let Ok(home) = env::var("HOME") {
        let local_fate = PathBuf::from(&home).join(".base/@fate/code/call/fate");
        if local_fate.is_file() { return Some(local_fate); }
        let local_candidate = PathBuf::from(home).join(".base/@term/code/call/term");
        if local_candidate.is_file() { return Some(local_candidate); }
    }
    None
}

fn emit_slang_from_pure_term(graphics_deck_root: &Path, slang_out_directory: &Path, rust_out_path: &Path) {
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
                let (dst, src) = (local_link.join(scope), root_link.join(scope));
                #[cfg(unix)]
                if !dst.exists() && src.exists() { let _ = std::os::unix::fs::symlink(&src, &dst); }
            }
        }
        let tool_scope = local_link.join("@tool");
        if !tool_scope.join("grammar").exists() {
            let _ = fs::create_dir_all(&tool_scope);
            for sibling in ["grammar", "display", "storage"] {
                let (src, dst) = (tool_root.join("deck").join(sibling), tool_scope.join(sibling));
                #[cfg(unix)]
                if src.is_dir() && !dst.exists() { let _ = std::os::unix::fs::symlink(&src, &dst); }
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
            .env("FATE_RUST_OUTPUT", rust_out_path)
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
            .env("FATE_RUST_OUTPUT", rust_out_path)
            .output()
            .unwrap_or_else(|error| panic!("Execute pure-Fate emitter via {}: {error}", term_bin.display()))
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
        .unwrap_or_else(|error| panic!("Failed to execute Khronos slangc at {}: {error}", slangc.display()));

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        panic!("Khronos slangc failed compiling Term-generated {}:\n{}\n{}", source_path.display(), stdout, stderr);
    }
}

fn main() {
    let manifest_directory = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let graphics_deck_root = manifest_directory.join("../../..").canonicalize().expect("Resolve deck/graphics root");
    let output_directory = PathBuf::from(env::var("OUT_DIR").unwrap());
    let slang_directory = output_directory.join("generated-slang");
    let slangc = locate_slangc();

    println!("cargo:rerun-if-env-changed=SLANGC");
    println!("cargo:rerun-if-env-changed=FATE_BIN");
    for rel in [
        "code/shader/engine/ast.fate", "code/shader/engine/common.fate", "code/shader/engine/openpbr.fate", "code/shader/engine/shadows.fate",
        "code/shader/engine/ibl-bake.fate", "code/shader/engine/sky.fate", "code/shader/engine/scene.fate", "code/shader/engine/composite.fate",
        "code/shader/engine/reference-path-tracer-types.fate", "code/shader/engine/reference-path-tracer.fate",
        "code/shader/engine/world-path-tracer-types.fate", "code/shader/engine/world-path-tracer-media.fate", "code/shader/engine/world-path-tracer.fate",
        "code/shader/engine/hybrid-gbuffer.fate", "code/shader/engine/hybrid-restir.fate", "code/shader/engine/hybrid-svgf.fate", "code/shader/engine/meshlet-cull.fate", "code/shader/engine/visibility-buffer.fate", "code/shader/engine/temporal-upscaler.fate", "code/shader/engine/restir-pt.fate", "code/shader/engine/volumetric-fog.fate", "code/shader/engine/camera-post.fate", "code/shader/engine/tree64-agg.fate", "code/shader/engine/horizon-shadow.fate", "code/shader/engine/pick-probe.fate", "code/shader/engine/impostor.fate", "code/shader/engine/emit.fate",
        "code/engine/asset-resolver.fate", "code/engine/camera-controller.fate", "code/engine/engine-cli.fate", "code/engine/live-daemon-core.fate", "code/engine/shot-planner.fate", "code/engine/cinema-planner.fate", "code/render/world-lights.fate", "code/render/world-terrain.fate", "code/render/camera-math.fate", "code/render/shasta-massif.fate", "code/render/mesh-tangents.fate", "code/render/visual-metrics.fate", "code/render/scene-protocol.fate", "code/render/pipeline-governor.fate", "code/render/temporal-upscale-plan.fate", "code/render/world-manifest-math.fate", "code/render/world-mesh-builders.fate", "code/render/asset-processor.fate", "code/render/ibl-prefilter.fate", "code/render/hud-layout.fate", "code/render/bvh-pack.fate", "code/render/pathtrace-driver.fate", "code/render/renderer-3d-plan.fate", "code/render/hybrid-driver.fate", "code/render/temporal-denoise.fate", "code/render/exr-writer.fate", "code/render/unified-physics-step.fate", "code/render/agx-ocio.fate", "code/render/oidn-policy.fate", "code/render/scene-telemetry.fate", "code/render/struct-parity-gate.fate", "code/render/octahedral-impostor.fate",
        "code/render/texture-pack.fate", "code/render/hdr-denoise.fate", "code/render/world-bvh.fate", "code/render/world-culling.fate", "code/render/meshlet-builder.fate", "code/render/tree64-baker.fate", "code/render/clearing-film-driver.fate", "code/render/pbr-displacement-sampler.fate", "code/render/horizon-map.fate", "code/render/rtin-meshlet.fate", "code/render/object-weathering-bake.fate", "code/render/metal-rt-plan.fate", "code/render/sobol-blue-noise.fate", "code/render/world-engine-export.fate", "code/lab/lab-normals.fate", "code/lab/lab-volume.fate", "code/lab/lab-registry.fate", "code/lab/multiscale-zoom-lab.fate", "code/lab/biome-savanna-lab.fate", "code/lab/biome-cathedral-lab.fate", "code/lab/biome-coastal-lab.fate", "code/lab/biome-canyon-lab.fate", "code/lab/hero-forest-floor-1m.fate", "code/lab/hero-ponderosa-tree.fate", "code/lab/hero-volcanic-boulder.fate", "code/lab/physical-surfaces-showcase.fate",
    ] {
        println!("cargo:rerun-if-changed={}", graphics_deck_root.join(rel).display());
    }

    emit_slang_from_pure_term(&graphics_deck_root, &slang_directory, &output_directory.join("fate_world_engine.rs"));

    for stem in ["ibl_bake", "sky", "scene", "composite", "reference_path_tracer", "world_path_tracer", "hybrid_gbuffer", "hybrid_restir", "hybrid_svgf_temporal", "hybrid_svgf_atrous", "meshlet_cull", "visibility_buffer", "temporal_upscaler", "restir_pt", "volumetric_fog", "camera_post", "tree64_agg", "horizon_shadow", "pick_probe", "impostor"] {
        compile_slang_to_wgsl(&slangc, &slang_directory, &output_directory, stem);
    }
}
