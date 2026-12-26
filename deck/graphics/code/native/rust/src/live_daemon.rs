use anyhow::{Context, Result};
use glam::Vec3;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use crate::bvh::PRIM_TYPE_SPHERE;
use crate::hybrid_realtime::{compute_temporal_flicker, HybridRealtimeRenderer};
use crate::path_tracer::{
    build_preset_scene, load_physical_scene_json, probe_oidn_runtime_library, save_hdr_and_png,
    GpuSceneBuffers, PathTracerEngine, PhysicalSceneData,
};

#[derive(Deserialize)]
struct DaemonRequest {
    command: String,
    #[serde(default)] scene: Option<String>,
    #[serde(default)] width: Option<u32>,
    #[serde(default)] height: Option<u32>,
    #[serde(default)] origin: Option<[f32; 3]>,
    #[serde(default)] target: Option<Value>,
    #[serde(default)] up: Option<[f32; 3]>,
    #[serde(default)] fov_degrees: Option<f32>,
    #[serde(default)] aperture: Option<f32>,
    #[serde(default)] focus_distance: Option<f32>,
    #[serde(default)] index: Option<usize>,
    #[serde(default)] object_id: Option<u32>,
    #[serde(default)] property: Option<String>,
    #[serde(default)] value: Option<Value>,
    #[serde(default)] output: Option<String>,
    #[serde(default)] output_dir: Option<String>,
    #[serde(default)] samples: Option<u32>,
    #[serde(default)] mode: Option<String>,
    #[serde(default)] region: Option<[u32; 4]>,
    #[serde(default)] dirty_only: Option<bool>,
    #[serde(default)] frames: Option<u32>,
    #[serde(default)] camera_delta: Option<[f32; 3]>,
    #[serde(default)] pixel: Option<[u32; 2]>,
    #[serde(default)] crop: Option<[u32; 4]>,
}

struct ActiveSession {
    scene: PhysicalSceneData,
    gpu_scene: GpuSceneBuffers,
    accum_buffer: wgpu::Buffer,
    realtime: HybridRealtimeRenderer,
    width: u32,
    height: u32,
    dirty_region: [u32; 4],
    has_full_accum: bool,
    undo_stack: Vec<PhysicalSceneData>,
}

fn to_daemon_rect(r: [u32; 4]) -> crate::DaemonRect {
    crate::DaemonRect { minimum_x: r[0] as i64, minimum_y: r[1] as i64, maximum_x: r[2] as i64, maximum_y: r[3] as i64 }
}

fn from_daemon_rect(r: crate::DaemonRect) -> [u32; 4] {
    [r.minimum_x.max(0) as u32, r.minimum_y.max(0) as u32, r.maximum_x.max(0) as u32, r.maximum_y.max(0) as u32]
}

fn project_aabb_to_screen_rect(
    scene: &PhysicalSceneData,
    bmin: [f32; 3],
    bmax: [f32; 3],
    width: u32,
    height: u32,
) -> [u32; 4] {
    let vp_cols: Vec<f64> = scene.camera.view_projection(width, height).to_cols_array().iter().map(|&v| v as f64).collect();
    let rect = crate::project_world_dirty_rect(
        &vp_cols, bmin[0] as f64, bmin[1] as f64, bmin[2] as f64,
        bmax[0] as f64, bmax[1] as f64, bmax[2] as f64, width as i64, height as i64, 20,
    );
    if !rect.visible || rect.width <= 0 || rect.height <= 0 {
        [0, 0, width, height]
    } else {
        [rect.x as u32, rect.y as u32, (rect.x + rect.width) as u32, (rect.y + rect.height) as u32]
    }
}

fn parse_f32(val: &Value) -> Result<f32> {
    val.as_f64().map(|v| v as f32).ok_or_else(|| anyhow::anyhow!("Expected numeric f32 value"))
}

fn parse_vec3(val: &Value) -> Result<[f32; 3]> {
    let arr = val.as_array().ok_or_else(|| anyhow::anyhow!("Expected 3-element float array"))?;
    if arr.len() != 3 { anyhow::bail!("Expected 3-element float array, got {}", arr.len()); }
    Ok([parse_f32(&arr[0])?, parse_f32(&arr[1])?, parse_f32(&arr[2])?])
}

pub fn run_live_daemon(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<()> {
    let engine = PathTracerEngine::new(device);
    let mut session: Option<ActiveSession> = None;
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    let emit = |out: &mut io::Stdout, val: Value| -> Result<()> {
        writeln!(out, "{}", serde_json::to_string(&val)?)?;
        out.flush()?;
        Ok(())
    };

    emit(&mut stdout, json!({
        "ok": true, "daemon": "cluesurf-graphics-engine", "protocol": "retina-jsonl-v1",
        "commands": ["open", "list", "look", "set", "undo", "render", "strip", "pick", "audit", "crop", "close", "ping"]
    }))?;

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                emit(&mut stdout, json!({ "ok": false, "error": format!("stdin error: {e}") }))?;
                break;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let req: DaemonRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                emit(&mut stdout, json!({ "ok": false, "error": format!("Invalid JSON command: {e}") }))?;
                continue;
            }
        };

        let result: Result<(Value, bool)> = (|| -> Result<(Value, bool)> {
            match crate::parse_daemon_command_code(&req.command) {
                1 => {
                    let scene_spec = req.scene.as_deref().unwrap_or("preset:cornell-box");
                    let width = req.width.unwrap_or(640).max(16);
                    let height = req.height.unwrap_or(480).max(16);
                    let start = Instant::now();
                    let scene = if let Some(preset) = scene_spec.strip_prefix("preset:") {
                        build_preset_scene(preset)?
                    } else {
                        load_physical_scene_json(std::path::Path::new(scene_spec))?
                    };
                    let gpu_scene = GpuSceneBuffers::upload(device, queue, &scene);
                    let accum_buffer = engine.create_accum_buffer(device, width, height);
                    let realtime = HybridRealtimeRenderer::new(device, width, height);
                    let build_ms = start.elapsed().as_secs_f32() * 1000.0;
                    let resp = json!({
                        "ok": true, "scene": scene.scene_name, "width": width, "height": height,
                        "objects": scene.objects.len(), "materials": scene.materials.len(),
                        "triangles": scene.triangles.len(), "analytic_prims": scene.analytic_prims.len(),
                        "bvh_nodes": gpu_scene.bvh_node_count, "lights": gpu_scene.num_lights, "build_ms": build_ms
                    });
                    session = Some(ActiveSession {
                        scene, gpu_scene, accum_buffer, realtime, width, height,
                        dirty_region: [0, 0, width, height], has_full_accum: false, undo_stack: Vec::new(),
                    });
                    Ok((resp, false))
                }
                2 => {
                    let s = session.as_ref().ok_or_else(|| anyhow::anyhow!("No open scene. Call 'open' first."))?;
                    let mats: Vec<Value> = s.scene.materials.iter().enumerate().map(|(i, m)| {
                        let text = crate::format_material_summary_json(
                            i as i64,
                            m.base_color_roughness[0] as f64, m.base_color_roughness[1] as f64, m.base_color_roughness[2] as f64,
                            m.base_color_roughness[3] as f64, m.emission_metallic[3] as f64,
                            m.optics[0] as f64, m.optics[1] as f64,
                            m.environment_state[0] as f64, m.environment_state[1] as f64, m.environment_state[2] as f64,
                            m.emission_metallic[0] as f64, m.emission_metallic[1] as f64, m.emission_metallic[2] as f64,
                        );
                        serde_json::from_str::<Value>(&text)
                    }).collect::<std::result::Result<Vec<_>, _>>()?;
                    Ok((json!({
                        "ok": true, "scene": s.scene.scene_name, "width": s.width, "height": s.height,
                        "camera": s.scene.camera, "environment": s.scene.environment, "objects": s.scene.objects,
                        "materials": mats, "bvh_nodes": s.gpu_scene.bvh_node_count,
                        "dirty_region": s.dirty_region, "undo_depth": s.undo_stack.len()
                    }), false))
                }
                3 => {
                    let s = session.as_mut().ok_or_else(|| anyhow::anyhow!("No open scene. Call 'open' first."))?;
                    s.undo_stack.push(s.scene.clone());
                    if let Some(o) = req.origin { s.scene.camera.origin = o; }
                    if let Some(ref tv) = req.target { if let Ok(t) = parse_vec3(tv) { s.scene.camera.target = t; } }
                    if let Some(up) = req.up { s.scene.camera.up = up; }
                    if let Some(fov) = req.fov_degrees { s.scene.camera.fov_degrees = fov.clamp(5.0, 140.0); }
                    if let Some(ap) = req.aperture { s.scene.camera.aperture = ap.max(0.0); }
                    if let Some(fd) = req.focus_distance { s.scene.camera.focus_distance = fd.max(0.05); }
                    s.dirty_region = [0, 0, s.width, s.height];
                    s.has_full_accum = false;
                    Ok((json!({ "ok": true, "camera": s.scene.camera, "undo_depth": s.undo_stack.len() }), false))
                }
                4 => {
                    let s = session.as_mut().ok_or_else(|| anyhow::anyhow!("No open scene. Call 'open' first."))?;
                    let target_kind = req.target.as_ref().and_then(|v| v.as_str())
                        .ok_or_else(|| anyhow::anyhow!("'set' requires string 'target' (material|object|environment)"))?;
                    let prop = req.property.as_deref().ok_or_else(|| anyhow::anyhow!("'set' requires 'property'"))?;
                    let val = req.value.as_ref().ok_or_else(|| anyhow::anyhow!("'set' requires 'value'"))?;
                    s.undo_stack.push(s.scene.clone());
                    let edit_start = Instant::now();
                    let mut bvh_rebuilt = false;

                    match target_kind {
                        "material" => {
                            let idx = req.index.unwrap_or(0);
                            if idx >= s.scene.materials.len() { anyhow::bail!("Material index {idx} out of range"); }
                            let mat = &mut s.scene.materials[idx];
                            let mut affects_global_light = false;
                            match crate::parse_material_property_code(prop) {
                                1 => mat.base_color_roughness[..3].copy_from_slice(&parse_vec3(val)?),
                                2 => mat.base_color_roughness[3] = parse_f32(val)?.clamp(0.01, 1.0),
                                3 => mat.emission_metallic[3] = parse_f32(val)?.clamp(0.0, 1.0),
                                4 => mat.optics[0] = parse_f32(val)?.max(1.0),
                                5 => mat.optics[1] = parse_f32(val)?.clamp(0.0, 1.0),
                                6 => mat.environment_state[0] = parse_f32(val)?.clamp(0.0, 1.0),
                                7 => mat.environment_state[1] = parse_f32(val)?.clamp(0.0, 1.0),
                                8 => mat.environment_state[2] = parse_f32(val)?.clamp(0.0, 1.0),
                                9 => { mat.emission_metallic[..3].copy_from_slice(&parse_vec3(val)?); affects_global_light = true; }
                                10 => mat.optics[2] = parse_f32(val)?.clamp(0.0, 1.0),
                                11 => mat.optics[3] = parse_f32(val)?.clamp(0.0, 1.0),
                                12 => mat.flags_and_extra[3] = parse_f32(val)?.max(0.0),
                                _ => anyhow::bail!("Unknown material property '{prop}'"),
                            }
                            if affects_global_light {
                                s.scene.rebuild_emissive_lights();
                                s.gpu_scene = GpuSceneBuffers::upload(device, queue, &s.scene);
                                s.dirty_region = [0, 0, s.width, s.height];
                                bvh_rebuilt = true;
                            } else {
                                s.gpu_scene.update_materials(queue, &s.scene.materials);
                                let mut rect: Option<[u32; 4]> = None;
                                for obj in &s.scene.objects {
                                    if obj.material_index as usize == idx {
                                        let r = project_aabb_to_screen_rect(&s.scene, obj.bounds_min, obj.bounds_max, s.width, s.height);
                                        rect = Some(match rect {
                                            Some(prev) => from_daemon_rect(crate::union_daemon_rect(&to_daemon_rect(prev), &to_daemon_rect(r))),
                                            None => r,
                                        });
                                    }
                                }
                                s.dirty_region = rect.unwrap_or([0, 0, s.width, s.height]);
                            }
                        }
                        "object" => {
                            let oid = req.object_id
                                .or_else(|| req.index.and_then(|i| s.scene.objects.get(i).map(|o| o.identity)))
                                .ok_or_else(|| anyhow::anyhow!("Specify 'object_id' or 'index'"))?;
                            let obj_idx = s.scene.objects.iter().position(|o| o.identity == oid)
                                .ok_or_else(|| anyhow::anyhow!("Object identity {oid} not found"))?;
                            let (old_min, old_max) = (s.scene.objects[obj_idx].bounds_min, s.scene.objects[obj_idx].bounds_max);
                            let delta = match prop {
                                "delta" | "translate" => Vec3::from_array(parse_vec3(val)?),
                                "position" => Vec3::from_array(parse_vec3(val)?) - Vec3::from_array(s.scene.objects[obj_idx].position),
                                other => anyhow::bail!("Unknown object property '{other}'"),
                            };
                            for tri in &mut s.scene.triangles {
                                if tri.object_id == oid {
                                    tri.v0 = (Vec3::from_array(tri.v0) + delta).to_array();
                                    tri.v1 = (Vec3::from_array(tri.v1) + delta).to_array();
                                    tri.v2 = (Vec3::from_array(tri.v2) + delta).to_array();
                                }
                            }
                            for prim in &mut s.scene.analytic_prims {
                                if prim.object_id == oid {
                                    prim.p0 = (Vec3::from_array(prim.p0) + delta).to_array();
                                    prim.p1 = if prim.prim_type != PRIM_TYPE_SPHERE { (Vec3::from_array(prim.p1) + delta).to_array() } else { prim.p0 };
                                }
                            }
                            let obj = &mut s.scene.objects[obj_idx];
                            obj.position = (Vec3::from_array(obj.position) + delta).to_array();
                            obj.bounds_min = (Vec3::from_array(obj.bounds_min) + delta).to_array();
                            obj.bounds_max = (Vec3::from_array(obj.bounds_max) + delta).to_array();
                            let (new_min, new_max) = (obj.bounds_min, obj.bounds_max);
                            s.scene.rebuild_emissive_lights();
                            s.gpu_scene = GpuSceneBuffers::upload(device, queue, &s.scene);
                            bvh_rebuilt = true;
                            let r_old = project_aabb_to_screen_rect(&s.scene, old_min, old_max, s.width, s.height);
                            let r_new = project_aabb_to_screen_rect(&s.scene, new_min, new_max, s.width, s.height);
                            s.dirty_region = from_daemon_rect(crate::union_daemon_rect(&to_daemon_rect(r_old), &to_daemon_rect(r_new)));
                        }
                        "environment" => {
                            match prop {
                                "sky_color" => s.scene.environment.sky_color = parse_vec3(val)?,
                                "ground_color" => s.scene.environment.ground_color = parse_vec3(val)?,
                                "sun_direction" => s.scene.environment.sun_direction = parse_vec3(val)?,
                                "sun_color" => s.scene.environment.sun_color = parse_vec3(val)?,
                                "exposure" => s.scene.environment.exposure = parse_f32(val)?.max(0.01),
                                "is_uniform_furnace" => s.scene.environment.is_uniform_furnace = val.as_bool().unwrap_or(false),
                                other => anyhow::bail!("Unknown environment property '{other}'"),
                            }
                            s.dirty_region = [0, 0, s.width, s.height];
                            s.has_full_accum = false;
                        }
                        other => anyhow::bail!("Unknown set target '{other}'"),
                    }
                    Ok((json!({
                        "ok": true, "bvh_rebuilt": bvh_rebuilt,
                        "edit_ms": edit_start.elapsed().as_secs_f32() * 1000.0,
                        "dirty_region": s.dirty_region, "undo_depth": s.undo_stack.len()
                    }), false))
                }
                7 => {
                    let s = session.as_mut().ok_or_else(|| anyhow::anyhow!("No open scene. Call 'open' first."))?;
                    s.scene = s.undo_stack.pop().ok_or_else(|| anyhow::anyhow!("Undo stack is empty"))?;
                    s.gpu_scene = GpuSceneBuffers::upload(device, queue, &s.scene);
                    s.dirty_region = [0, 0, s.width, s.height];
                    s.has_full_accum = false;
                    Ok((json!({ "ok": true, "undo_depth": s.undo_stack.len(), "dirty_region": s.dirty_region }), false))
                }
                5 => {
                    let s = session.as_mut().ok_or_else(|| anyhow::anyhow!("No open scene. Call 'open' first."))?;
                    let out_png = PathBuf::from(req.output.as_deref().ok_or_else(|| anyhow::anyhow!("'render' requires 'output' path"))?);
                    let out_hdr = out_png.with_extension("hdr");
                    let mode = req.mode.as_deref().unwrap_or("reference");
                    let samples = req.samples.unwrap_or(32).max(1);

                    if mode == "realtime" {
                        let mut last_ms = 0.0;
                        for f in 0..4u32 {
                            last_ms = s.realtime.render_frame(device, queue, &s.scene, &s.gpu_scene, f, f == 0)?;
                        }
                        let linear = s.realtime.readback_output_linear(device, queue)?;
                        let metrics = save_hdr_and_png(
                            &linear, s.width, s.height, s.scene.environment.exposure, &out_png, &out_hdr,
                            &s.scene.scene_name, "realtime", 1, last_ms, s.gpu_scene.bvh_node_count,
                            s.scene.triangles.len(), s.scene.analytic_prims.len(),
                        )?;
                        return Ok((json!({
                            "ok": true, "output_png": out_png.display().to_string(),
                            "output_hdr": out_hdr.display().to_string(), "metrics": metrics
                        }), false));
                    }

                    let use_dirty = req.dirty_only.unwrap_or(false) && s.has_full_accum;
                    let raw_region = if let Some(r) = req.region { r } else if use_dirty { s.dirty_region } else { [0, 0, s.width, s.height] };
                    let region = from_daemon_rect(crate::clamp_daemon_region(
                        raw_region[0] as i64, raw_region[1] as i64, raw_region[2] as i64, raw_region[3] as i64,
                        s.width as i64, s.height as i64,
                    ));
                    let max_bounces = if mode == "cinema" { 12 } else { 10 };
                    let gpu_ms = engine.render_into_accum(
                        device, queue, &s.scene, &s.gpu_scene, &s.accum_buffer,
                        s.width, s.height, samples, max_bounces, region, true,
                    )?;
                    if region == [0, 0, s.width, s.height] { s.has_full_accum = true; }
                    let linear = engine.readback_accum_linear(device, queue, &s.accum_buffer, s.width, s.height)?;
                    let metrics = save_hdr_and_png(
                        &linear, s.width, s.height, s.scene.environment.exposure, &out_png, &out_hdr,
                        &s.scene.scene_name, mode, samples, gpu_ms, s.gpu_scene.bvh_node_count,
                        s.scene.triangles.len(), s.scene.analytic_prims.len(),
                    )?;
                    let region_pixels = ((region[2].saturating_sub(region[0])) as f32) * ((region[3].saturating_sub(region[1])) as f32);
                    let total_pixels = ((s.width as f32) * (s.height as f32)).max(1.0);
                    Ok((json!({
                        "ok": true, "output_png": out_png.display().to_string(),
                        "output_hdr": out_hdr.display().to_string(), "region": region,
                        "dirty_pixel_fraction": region_pixels / total_pixels, "metrics": metrics
                    }), false))
                }
                6 => {
                    let s = session.as_mut().ok_or_else(|| anyhow::anyhow!("No open scene. Call 'open' first."))?;
                    let out_dir = PathBuf::from(req.output_dir.as_deref().ok_or_else(|| anyhow::anyhow!("'strip' requires 'output_dir'"))?);
                    std::fs::create_dir_all(&out_dir)?;
                    let n_frames = req.frames.unwrap_or(5).max(3);
                    let samples = req.samples.unwrap_or(16).max(1);
                    let mode = req.mode.as_deref().unwrap_or("reference");
                    let delta = req.camera_delta.unwrap_or([0.04, 0.0, 0.0]);
                    let orig_origin = s.scene.camera.origin;
                    let mut linear_frames = Vec::with_capacity(n_frames as usize);
                    let mut frame_times_ms = Vec::with_capacity(n_frames as usize);

                    for f in 0..n_frames {
                        s.scene.camera.origin = [
                            orig_origin[0] + delta[0] * (f as f32),
                            orig_origin[1] + delta[1] * (f as f32),
                            orig_origin[2] + delta[2] * (f as f32),
                        ];
                        let (ms, linear) = if mode == "realtime" {
                            let ms = s.realtime.render_frame(device, queue, &s.scene, &s.gpu_scene, f, f == 0)?;
                            (ms, s.realtime.readback_output_linear(device, queue)?)
                        } else {
                            let ms = engine.render_into_accum(
                                device, queue, &s.scene, &s.gpu_scene, &s.accum_buffer,
                                s.width, s.height, samples, 8, [0, 0, s.width, s.height], true,
                            )?;
                            (ms, engine.readback_accum_linear(device, queue, &s.accum_buffer, s.width, s.height)?)
                        };
                        let png_p = out_dir.join(format!("frame-{f:03}.png"));
                        let hdr_p = out_dir.join(format!("frame-{f:03}.hdr"));
                        let _ = save_hdr_and_png(
                            &linear, s.width, s.height, s.scene.environment.exposure, &png_p, &hdr_p,
                            &s.scene.scene_name, mode, samples, ms, s.gpu_scene.bvh_node_count,
                            s.scene.triangles.len(), s.scene.analytic_prims.len(),
                        )?;
                        frame_times_ms.push(ms);
                        linear_frames.push(linear);
                    }
                    s.scene.camera.origin = orig_origin;
                    let flicker = compute_temporal_flicker(&linear_frames, s.scene.environment.exposure);
                    Ok((json!({
                        "ok": true, "output_dir": out_dir.display().to_string(), "frames": n_frames,
                        "mode": mode, "frame_times_ms": frame_times_ms, "temporal_flicker": flicker
                    }), false))
                }
                8 => {
                    session = None;
                    Ok((json!({ "ok": true, "closed": true }), true))
                }
                9 => Ok((json!({ "ok": true, "pong": true }), false)),
                10 => {
                    let s = session.as_ref().ok_or_else(|| anyhow::anyhow!("No open scene. Call 'open' first."))?;
                    let [px, py] = req.pixel.unwrap_or([s.width / 2, s.height / 2]);
                    let t0 = Instant::now();
                    let pick_json = engine.pick_pixel(device, queue, &s.scene, &s.gpu_scene, s.width, s.height, px, py)?;
                    let pick_ms = t0.elapsed().as_secs_f32() * 1000.0;
                    let val: Value = serde_json::from_str(&pick_json).context("Parsing pure-Fate pick-probe JSON")?;
                    Ok((json!({ "ok": true, "pick": val, "pick_ms": pick_ms }), false))
                }
                11 => {
                    let s = session.as_ref().ok_or_else(|| anyhow::anyhow!("No open scene. Call 'open' first."))?;
                    let bounds: Vec<crate::SceneObjectBounds> = s.scene.objects.iter().map(|obj| {
                        crate::SceneObjectBounds {
                            name: obj.name.clone(),
                            minimum_x: obj.bounds_min[0] as f64,
                            minimum_y: obj.bounds_min[1] as f64,
                            minimum_z: obj.bounds_min[2] as f64,
                            maximum_x: obj.bounds_max[0] as f64,
                            maximum_y: obj.bounds_max[1] as f64,
                            maximum_z: obj.bounds_max[2] as f64,
                            ground_y: 0.0,
                            expect_grounded: false,
                        }
                    }).collect();
                    let mut vx = Vec::new();
                    let mut vy = Vec::new();
                    let mut vz = Vec::new();
                    let mut indices = Vec::with_capacity(s.scene.triangles.len() * 3);
                    let mut vertex_map: std::collections::HashMap<[u32; 3], i64> = std::collections::HashMap::new();
                    for tri in &s.scene.triangles {
                        for v in [tri.v0, tri.v1, tri.v2] {
                            let key = [
                                (if v[0] == 0.0 { 0.0_f32 } else { v[0] }).to_bits(),
                                (if v[1] == 0.0 { 0.0_f32 } else { v[1] }).to_bits(),
                                (if v[2] == 0.0 { 0.0_f32 } else { v[2] }).to_bits(),
                            ];
                            let idx = *vertex_map.entry(key).or_insert_with(|| {
                                let id = vx.len() as i64;
                                vx.push(v[0] as f64);
                                vy.push(v[1] as f64);
                                vz.push(v[2] as f64);
                                id
                            });
                            indices.push(idx);
                        }
                    }
                    let contact = crate::host_audit_scene_contact_gaps(&bounds);
                    let mesh = crate::host_audit_mesh_watertightness(&vx, &vy, &vz, &indices);
                    Ok((json!({
                        "ok": true,
                        "checked_objects": contact.checked_objects,
                        "almost_touch_count": contact.almost_touch_count,
                        "floating_count": contact.floating_count,
                        "sunken_count": contact.sunken_count,
                        "watertight": mesh.watertight,
                        "open_edge_count": mesh.open_edge_count,
                        "has_open_location": mesh.has_open_location,
                        "open_at": [mesh.leak_x, mesh.leak_y, mesh.leak_z],
                        "oidn_library": probe_oidn_runtime_library()
                    }), false))
                }
                12 => {
                    let s = session.as_mut().ok_or_else(|| anyhow::anyhow!("No open scene. Call 'open' first."))?;
                    let c = req.crop.ok_or_else(|| anyhow::anyhow!("'crop' requires 'crop': [x, y, width, height]"))?;
                    let roi = crate::host_compute_roi_crop_dispatch(
                        c[0] as i64, c[1] as i64, c[2] as i64, c[3] as i64,
                        s.width as i64, s.height as i64, 8,
                    );
                    if !roi.valid {
                        anyhow::bail!("Invalid crop rectangle {:?} for viewport {}x{}", c, s.width, s.height);
                    }
                    let dispatch_region = [
                        roi.dispatch_x as u32,
                        roi.dispatch_y as u32,
                        (roi.dispatch_x + roi.dispatch_width) as u32,
                        (roi.dispatch_y + roi.dispatch_height) as u32,
                    ];
                    let samples = req.samples.unwrap_or(32).max(1);
                    let mode = req.mode.as_deref().unwrap_or("reference");
                    let max_bounces = if mode == "cinema" { 12 } else { 10 };
                    let gpu_ms = engine.render_into_accum(
                        device, queue, &s.scene, &s.gpu_scene, &s.accum_buffer,
                        s.width, s.height, samples, max_bounces, dispatch_region, true,
                    )?;
                    let mut resp = json!({
                        "ok": true,
                        "crop": [roi.crop_x, roi.crop_y, roi.crop_width, roi.crop_height],
                        "dispatch": [roi.dispatch_x, roi.dispatch_y, roi.dispatch_width, roi.dispatch_height],
                        "halo": [roi.halo_left, roi.halo_top, roi.halo_right, roi.halo_bottom],
                        "gpu_ms": gpu_ms
                    });
                    if let Some(ref out_str) = req.output {
                        let out_png = PathBuf::from(out_str);
                        let out_hdr = out_png.with_extension("hdr");
                        let full_linear = engine.readback_accum_linear(device, queue, &s.accum_buffer, s.width, s.height)?;
                        let (cx, cy, cw, ch) = (roi.crop_x as u32, roi.crop_y as u32, roi.crop_width as u32, roi.crop_height as u32);
                        let mut cropped_linear = Vec::with_capacity((cw as usize) * (ch as usize));
                        for row in cy..(cy + ch) {
                            let row_start = (row as usize) * (s.width as usize) + (cx as usize);
                            cropped_linear.extend_from_slice(&full_linear[row_start..row_start + (cw as usize)]);
                        }
                        let metrics = save_hdr_and_png(
                            &cropped_linear, cw, ch, s.scene.environment.exposure, &out_png, &out_hdr,
                            &s.scene.scene_name, mode, samples, gpu_ms, s.gpu_scene.bvh_node_count,
                            s.scene.triangles.len(), s.scene.analytic_prims.len(),
                        )?;
                        resp["output_png"] = json!(out_png.display().to_string());
                        resp["output_hdr"] = json!(out_hdr.display().to_string());
                        resp["metrics"] = json!(metrics);
                    }
                    Ok((resp, false))
                }
                _ => anyhow::bail!("Unknown daemon command '{}'", req.command),
            }
        })();

        match result {
            Ok((val, should_exit)) => {
                emit(&mut stdout, val).context("Writing daemon response")?;
                if should_exit { break; }
            }
            Err(err) => {
                emit(&mut stdout, json!({ "ok": false, "error": format!("{err:#}") }))?;
            }
        }
    }
    Ok(())
}
