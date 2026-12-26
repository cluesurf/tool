use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

use crate::path_tracer::{
    acescg_tonemap_srgb, build_cornell_box_scene, readback_vec4_buffer, save_hdr_and_png,
    GpuSceneBuffers, PathTracerEngine, PhysicalSceneData,
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct HybridUniforms {
    cam_origin_fov: [f32; 4],
    cam_forward_aspect: [f32; 4],
    cam_right_pad: [f32; 4],
    cam_up_pad: [f32; 4],
    prev_view_proj: [[f32; 4]; 4],
    viewport_frame: [u32; 4], // x = width, y = height, z = frame_index, w = reset_history
    counts_flags: [u32; 4],   // x = num_lights, y = env_flags, z = pad, w = pad
    sky_color_sun_rad: [f32; 4],
    ground_color_pad: [f32; 4],
    sun_dir_enabled: [f32; 4],
    sun_color_exposure: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct AtrousUniforms {
    width: u32, height: u32, step_size: u32, remodulate_flag: u32,
    phi_color: f32, phi_normal: f32, phi_depth: f32, pad1: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct TsrUniforms {
    render_and_output_size: [u32; 4],
    jitter_and_blend: [f32; 4],
    disocclusion_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<HybridUniforms>() == 224);
const _: () = assert!(std::mem::size_of::<AtrousUniforms>() == 32);
const _: () = assert!(std::mem::size_of::<TsrUniforms>() == 48);

const HYBRID_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/hybrid_gbuffer.wgsl"));
const RESTIR_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/hybrid_restir.wgsl"));
const SVGF_TEMPORAL_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/hybrid_svgf_temporal.wgsl"));
const SVGF_ATROUS_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/hybrid_svgf_atrous.wgsl"));
const TSR_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/temporal_upscaler.wgsl"));
const NEXTGEN_WGSL_MODULES: [(&str, &str); 6] = [
    ("meshlet_cull", include_str!(concat!(env!("OUT_DIR"), "/meshlet_cull.wgsl"))),
    ("visibility_buffer", include_str!(concat!(env!("OUT_DIR"), "/visibility_buffer.wgsl"))),
    ("restir_pt", include_str!(concat!(env!("OUT_DIR"), "/restir_pt.wgsl"))),
    ("volumetric_fog", include_str!(concat!(env!("OUT_DIR"), "/volumetric_fog.wgsl"))),
    ("camera_post", include_str!(concat!(env!("OUT_DIR"), "/camera_post.wgsl"))),
    ("tree64_agg", include_str!(concat!(env!("OUT_DIR"), "/tree64_agg.wgsl"))),
];

pub struct HybridRealtimeRenderer {
    width: u32, height: u32, render_width: u32, render_height: u32, use_tsr: bool,
    gbuffer_bgl: wgpu::BindGroupLayout, gbuffer_pipeline: wgpu::ComputePipeline,
    restir_bgl: wgpu::BindGroupLayout, restir_pipeline: wgpu::ComputePipeline,
    temporal_bgl: wgpu::BindGroupLayout, temporal_pipeline: wgpu::ComputePipeline,
    atrous_bgl: wgpu::BindGroupLayout, atrous_pipeline: wgpu::ComputePipeline,
    tsr_bgl: wgpu::BindGroupLayout, tsr_pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer, atrous_uniform_bufs: [wgpu::Buffer; 3], tsr_uniform_buf: wgpu::Buffer,
    gbuf_a: wgpu::Buffer, gbuf_b: wgpu::Buffer, restir_buf: wgpu::Buffer,
    history_a: wgpu::Buffer, history_b: wgpu::Buffer, moments_a: wgpu::Buffer, moments_b: wgpu::Buffer,
    atrous_ping: wgpu::Buffer, atrous_pong: wgpu::Buffer, tsr_a: wgpu::Buffer, tsr_b: wgpu::Buffer,
    prev_view_proj: [[f32; 4]; 4], ping_toggle: bool,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
    }
}

fn make_compute_stage(device: &wgpu::Device, tag: &str, wgsl: &str, entry_point: &str, entries: &[wgpu::BindGroupLayoutEntry]) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(tag), source: wgpu::ShaderSource::Wgsl(wgsl.into()) });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(tag), entries });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(tag), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(tag), layout: Some(&pl), module: &shader, entry_point: Some(entry_point), compilation_options: Default::default(), cache: None,
    });
    (bgl, pipeline)
}

fn make_buf_bg(device: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
}

fn dispatch_compute(encoder: &mut wgpu::CommandEncoder, label: &str, pipeline: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, wg_x: u32, wg_y: u32) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(wg_x, wg_y, 1);
}

impl HybridRealtimeRenderer {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let use_tsr = width > 1280;
        let (render_width, render_height) = if use_tsr {
            let dims = crate::select_render_dimensions(width as i64, height as i64, 0.67);
            (dims.internal_width as u32, dims.internal_height as u32)
        } else { (width, height) };
        let render_pixels = (render_width as u64) * (render_height as u64);
        let out_pixels = if use_tsr { (width as u64) * (height as u64) } else { 1 };

        for (label, wgsl) in NEXTGEN_WGSL_MODULES {
            let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) });
        }
        let (gbuffer_bgl, gbuffer_pipeline) = make_compute_stage(device, "rt.gbuffer", HYBRID_WGSL, "cs_gbuffer_visibility", &[uniform_entry(0), storage_entry(1, true), storage_entry(2, true), storage_entry(3, true), storage_entry(4, true), storage_entry(5, true), storage_entry(6, false)]);
        let (restir_bgl, restir_pipeline) = make_compute_stage(device, "rt.restir", RESTIR_WGSL, "cs_restir_di_gi", &[uniform_entry(0), storage_entry(1, true), storage_entry(2, true), storage_entry(3, true), storage_entry(4, true), storage_entry(5, true), storage_entry(6, true), storage_entry(7, true), storage_entry(8, false)]);
        let (temporal_bgl, temporal_pipeline) = make_compute_stage(device, "rt.svgf_temporal", SVGF_TEMPORAL_WGSL, "cs_svgf_temporal", &[uniform_entry(0), storage_entry(1, true), storage_entry(2, true), storage_entry(3, false), storage_entry(4, true), storage_entry(5, true), storage_entry(6, false), storage_entry(7, false)]);
        let (atrous_bgl, atrous_pipeline) = make_compute_stage(device, "rt.svgf_atrous", SVGF_ATROUS_WGSL, "cs_svgf_atrous", &[uniform_entry(0), storage_entry(1, true), storage_entry(2, true), storage_entry(3, true), storage_entry(4, false)]);
        let (tsr_bgl, tsr_pipeline) = make_compute_stage(device, "rt.tsr_resolve", TSR_WGSL, "cs_tsr_resolve", &[uniform_entry(0), storage_entry(1, true), storage_entry(2, true), storage_entry(3, true), storage_entry(4, true), storage_entry(5, false)]);

        let make_storage = |label: &str, bytes: u64| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let make_uniform = |label: &str, bytes: u64| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size: bytes, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let atrous_size = std::mem::size_of::<AtrousUniforms>() as u64;

        Self {
            width, height, render_width, render_height, use_tsr,
            gbuffer_bgl, gbuffer_pipeline, restir_bgl, restir_pipeline, temporal_bgl, temporal_pipeline, atrous_bgl, atrous_pipeline, tsr_bgl, tsr_pipeline,
            uniform_buf: make_uniform("rt.uniforms", std::mem::size_of::<HybridUniforms>() as u64),
            atrous_uniform_bufs: [make_uniform("rt.atrous_u0", atrous_size), make_uniform("rt.atrous_u1", atrous_size), make_uniform("rt.atrous_u2", atrous_size)],
            tsr_uniform_buf: make_uniform("rt.tsr_u", std::mem::size_of::<TsrUniforms>() as u64),
            gbuf_a: make_storage("rt.gbuf_a", render_pixels * 64), gbuf_b: make_storage("rt.gbuf_b", render_pixels * 64),
            restir_buf: make_storage("rt.restir", render_pixels * 48),
            history_a: make_storage("rt.history_a", render_pixels * 16), history_b: make_storage("rt.history_b", render_pixels * 16),
            moments_a: make_storage("rt.moments_a", render_pixels * 16), moments_b: make_storage("rt.moments_b", render_pixels * 16),
            atrous_ping: make_storage("rt.atrous_ping", render_pixels * 16), atrous_pong: make_storage("rt.atrous_pong", render_pixels * 16),
            tsr_a: make_storage("rt.tsr_a", out_pixels * 16), tsr_b: make_storage("rt.tsr_b", out_pixels * 16),
            prev_view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(), ping_toggle: false,
        }
    }

    pub fn render_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &PhysicalSceneData, gpu_scene: &GpuSceneBuffers, frame_index: u32, reset_history: bool) -> Result<f32> {
        let (origin, forward, right, up) = scene.camera.basis();
        let tan_fov = (scene.camera.fov_degrees.to_radians() * 0.5).tan();
        let aspect = (self.render_width as f32) / (self.render_height as f32);
        let curr_vp = scene.camera.view_projection(self.render_width, self.render_height);
        if reset_history { self.prev_view_proj = curr_vp.to_cols_array_2d(); }
        let sun_dir = Vec3::from_array(scene.environment.sun_direction).normalize_or_zero();
        let sun_enabled = if !scene.environment.is_uniform_furnace && (scene.environment.sun_color[0] + scene.environment.sun_color[1] + scene.environment.sun_color[2]) > 1e-4 { 1.0 } else { 0.0 };

        let uniforms = HybridUniforms {
            cam_origin_fov: [origin.x, origin.y, origin.z, tan_fov], cam_forward_aspect: [forward.x, forward.y, forward.z, aspect],
            cam_right_pad: [right.x, right.y, right.z, 0.0], cam_up_pad: [up.x, up.y, up.z, 0.0],
            prev_view_proj: self.prev_view_proj,
            viewport_frame: [self.render_width, self.render_height, frame_index, if reset_history { 1 } else { 0 }],
            counts_flags: [gpu_scene.num_lights, if scene.environment.is_uniform_furnace { 1 } else { 0 }, 0, 0],
            sky_color_sun_rad: [scene.environment.sky_color[0], scene.environment.sky_color[1], scene.environment.sky_color[2], scene.environment.sun_angular_radius_deg.to_radians().cos()],
            ground_color_pad: [scene.environment.ground_color[0], scene.environment.ground_color[1], scene.environment.ground_color[2], 0.0],
            sun_dir_enabled: [sun_dir.x, sun_dir.y, sun_dir.z, sun_enabled],
            sun_color_exposure: [scene.environment.sun_color[0], scene.environment.sun_color[1], scene.environment.sun_color[2], scene.environment.exposure],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let (gbuf_curr, gbuf_prev) = if self.ping_toggle { (&self.gbuf_b, &self.gbuf_a) } else { (&self.gbuf_a, &self.gbuf_b) };
        let (hist_in, hist_out) = if self.ping_toggle { (&self.history_a, &self.history_b) } else { (&self.history_b, &self.history_a) };
        let (mom_in, mom_out) = if self.ping_toggle { (&self.moments_a, &self.moments_b) } else { (&self.moments_b, &self.moments_a) };
        let (tsr_in, tsr_out) = if self.ping_toggle { (&self.tsr_a, &self.tsr_b) } else { (&self.tsr_b, &self.tsr_a) };

        let gbuf_bg = make_buf_bg(device, "rt.gbuf_bg", &self.gbuffer_bgl, &[&self.uniform_buf, &gpu_scene.bvh_nodes_buf, &gpu_scene.prim_refs_buf, &gpu_scene.triangles_buf, &gpu_scene.analytic_prims_buf, &gpu_scene.materials_buf, gbuf_curr]);
        let restir_bg = make_buf_bg(device, "rt.restir_bg", &self.restir_bgl, &[&self.uniform_buf, &gpu_scene.bvh_nodes_buf, &gpu_scene.prim_refs_buf, &gpu_scene.triangles_buf, &gpu_scene.analytic_prims_buf, &gpu_scene.materials_buf, &gpu_scene.lights_buf, gbuf_curr, &self.restir_buf]);
        let temporal_bg = make_buf_bg(device, "rt.temporal_bg", &self.temporal_bgl, &[&self.uniform_buf, gbuf_curr, gbuf_prev, &self.restir_buf, hist_in, mom_in, hist_out, mom_out]);

        let steps = [(0usize, 1u32, 0u32, hist_out, &self.atrous_ping), (1usize, 2u32, 0u32, &self.atrous_ping, &self.atrous_pong), (2usize, 4u32, 1u32, &self.atrous_pong, &self.atrous_ping)];
        let mut atrous_bgs = Vec::with_capacity(3);
        for (pass_idx, step_size, remodulate_flag, src_buf, dst_buf) in steps {
            let au = AtrousUniforms { width: self.render_width, height: self.render_height, step_size, remodulate_flag, phi_color: 3.5, phi_normal: 64.0, phi_depth: 0.06, pad1: 0.0 };
            queue.write_buffer(&self.atrous_uniform_bufs[pass_idx], 0, bytemuck::bytes_of(&au));
            atrous_bgs.push(make_buf_bg(device, "rt.atrous_bg", &self.atrous_bgl, &[&self.atrous_uniform_bufs[pass_idx], gbuf_curr, mom_out, src_buf, dst_buf]));
        }
        let tsr_bg = if self.use_tsr {
            let jitter = crate::compute_halton_jitter(frame_index as i64, 1.0);
            let tu = TsrUniforms {
                render_and_output_size: [self.render_width, self.render_height, self.width, self.height],
                jitter_and_blend: [jitter.offset_x as f32, jitter.offset_y as f32, 0.14, 1.35],
                disocclusion_params: [0.08, if reset_history { 1.0 } else { 0.0 }, 0.0, 0.0],
            };
            queue.write_buffer(&self.tsr_uniform_buf, 0, bytemuck::bytes_of(&tu));
            Some(make_buf_bg(device, "rt.tsr_bg", &self.tsr_bgl, &[&self.tsr_uniform_buf, &self.atrous_ping, gbuf_curr, tsr_in, gbuf_prev, tsr_out]))
        } else { None };

        let (wg_x, wg_y) = (self.render_width.div_ceil(8), self.render_height.div_ceil(8));
        let start = Instant::now();
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rt.frame_passes") });
            dispatch_compute(&mut encoder, "rt.gbuffer_pass", &self.gbuffer_pipeline, &gbuf_bg, wg_x, wg_y);
            dispatch_compute(&mut encoder, "rt.restir_pass", &self.restir_pipeline, &restir_bg, wg_x, wg_y);
            dispatch_compute(&mut encoder, "rt.svgf_temporal_pass", &self.temporal_pipeline, &temporal_bg, wg_x, wg_y);
            for bg in &atrous_bgs { dispatch_compute(&mut encoder, "rt.atrous_pass", &self.atrous_pipeline, bg, wg_x, wg_y); }
            if let Some(ref bg) = tsr_bg {
                dispatch_compute(&mut encoder, "rt.tsr_pass", &self.tsr_pipeline, bg, self.width.div_ceil(8), self.height.div_ceil(8));
            }
            queue.submit(Some(encoder.finish()));
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;
        self.prev_view_proj = curr_vp.to_cols_array_2d();
        self.ping_toggle = !self.ping_toggle;
        Ok(elapsed_ms)
    }

    pub fn readback_output_linear(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<[f32; 4]>> {
        let out_buf = if self.use_tsr {
            if self.ping_toggle { &self.tsr_a } else { &self.tsr_b }
        } else { &self.atrous_ping };
        readback_vec4_buffer(device, queue, out_buf, (self.width as usize) * (self.height as usize))
    }
}

/// Compute exact second-difference temporal flicker metric across >= 3 linear frames:
/// `mean(|I[t-1] - 2*I[t] + I[t+1]|) / sqrt(6)` on tone-mapped [0..1] sRGB luminance.
pub fn compute_temporal_flicker(frames_linear: &[Vec<[f32; 4]>], exposure: f32) -> f32 {
    if frames_linear.len() < 3 {
        return 0.0;
    }
    let to_rgb = |frame: &[[f32; 4]]| -> Vec<f64> {
        let mut out = Vec::with_capacity(frame.len() * 3);
        for px in frame {
            let s = acescg_tonemap_srgb(Vec3::new(px[0], px[1], px[2]), exposure);
            out.push(s[0] as f64 / 255.0); out.push(s[1] as f64 / 255.0); out.push(s[2] as f64 / 255.0);
        }
        out
    };
    let rgbs: Vec<Vec<f64>> = frames_linear.iter().map(|f| to_rgb(f)).collect();
    let mut sum = 0.0f64;
    for t in 1..(rgbs.len() - 1) {
        sum += crate::compute_temporal_flicker_metric(&rgbs[t - 1], &rgbs[t], &rgbs[t + 1]);
    }
    (sum / ((rgbs.len() - 2).max(1) as f64)) as f32
}

pub fn compute_rms_and_psnr(reference_linear: &[[f32; 4]], candidate_linear: &[[f32; 4]], exposure: f32) -> (f32, f32) {
    let n = reference_linear.len().min(candidate_linear.len());
    if n == 0 { return (0.0, 100.0); }
    let (mut ref_rgb, mut cand_rgb) = (Vec::with_capacity(n * 3), Vec::with_capacity(n * 3));
    for i in 0..n {
        let a = acescg_tonemap_srgb(Vec3::new(reference_linear[i][0], reference_linear[i][1], reference_linear[i][2]), exposure);
        let b = acescg_tonemap_srgb(Vec3::new(candidate_linear[i][0], candidate_linear[i][1], candidate_linear[i][2]), exposure);
        for c in 0..3 { ref_rgb.push(a[c] as f64 / 255.0); cand_rgb.push(b[c] as f64 / 255.0); }
    }
    let m = crate::compute_image_rms_psnr(&ref_rgb, &cand_rgb);
    (m.rms as f32, m.psnr_db as f32)
}

#[derive(Serialize)]
struct RealtimeBenchmarkMetrics {
    scene_name: String,
    width: u32,
    height: u32,
    target_budget_ms: f32,
    frame_times_ms: Vec<f32>,
    mean_frame_ms: f32,
    median_frame_ms: f32,
    p95_frame_ms: f32,
    fps_estimate: f32,
    meets_60fps_budget: bool,
    reference_samples: u32,
    rms_vs_reference: f32,
    psnr_db_vs_reference: f32,
    temporal_flicker: f32,
}

pub fn run_realtime_benchmark(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    output_dir: &Path,
    width: u32,
    height: u32,
) -> Result<()> {
    std::fs::create_dir_all(output_dir)?;
    let scene = build_cornell_box_scene();
    let gpu_scene = GpuSceneBuffers::upload(device, queue, &scene);

    // 1. Render 128-spp Reference ground truth for objective RMS / PSNR error measurement
    let pt = PathTracerEngine::new(device);
    let accum = pt.create_accum_buffer(device, width, height);
    let ref_samples = 128u32;
    let ref_ms = pt.render_into_accum(
        device, queue, &scene, &gpu_scene, &accum, width, height, ref_samples, 10, [0, 0, width, height], true,
    )?;
    let ref_linear = pt.readback_accum_linear(device, queue, &accum, width, height)?;
    let _ = save_hdr_and_png(
        &ref_linear, width, height, scene.environment.exposure,
        &output_dir.join("reference-ground-truth.png"), &output_dir.join("reference-ground-truth.hdr"),
        &scene.scene_name, "reference", ref_samples, ref_ms,
        gpu_scene.bvh_node_count, scene.triangles.len(), scene.analytic_prims.len(),
    )?;

    // 2. Warmup + time 10 frames of Real-Time Hybrid (G-buffer + ReSTIR DI + SVGF) on GPU
    let mut rt = HybridRealtimeRenderer::new(device, width, height);
    let _ = rt.render_frame(device, queue, &scene, &gpu_scene, 0, true)?;

    let mut frame_times_ms = Vec::with_capacity(10);
    for frame_idx in 1..=10u32 {
        frame_times_ms.push(rt.render_frame(device, queue, &scene, &gpu_scene, frame_idx, false)?);
    }
    let rt_linear = rt.readback_output_linear(device, queue)?;

    // 3. Measure temporal stability across 5 smooth camera pan frames driven by pure-Fate trajectory
    let mut pan_frames = Vec::with_capacity(5);
    let mut pan_scene = scene.clone();
    for f in 0..5i64 {
        let step = crate::compute_hybrid_benchmark_camera(
            scene.camera.origin[0] as f64, scene.camera.origin[1] as f64, scene.camera.origin[2] as f64,
            scene.camera.target[0] as f64, scene.camera.target[1] as f64, scene.camera.target[2] as f64,
            f, 5,
        );
        pan_scene.camera.origin = [step.camera_origin_x as f32, step.camera_origin_y as f32, step.camera_origin_z as f32];
        pan_scene.camera.target = [step.camera_target_x as f32, step.camera_target_y as f32, step.camera_target_z as f32];
        let _ = rt.render_frame(device, queue, &pan_scene, &gpu_scene, step.frame_index as u32, step.reset_history)?;
        pan_frames.push(rt.readback_output_linear(device, queue)?);
    }

    // 4. Aggregate timing, ACES-tonemapped RMS/PSNR, and temporal flicker in pure Fate
    let flat_f64 = |buf: &[[f32; 4]]| -> Vec<f64> {
        buf.iter().flat_map(|px| px.iter().map(|&c| c as f64)).collect()
    };
    let times_f64: Vec<f64> = frame_times_ms.iter().map(|&t| t as f64).collect();
    let ref_f64 = flat_f64(&ref_linear);
    let rt_f64 = flat_f64(&rt_linear);
    let p0_f64 = flat_f64(&pan_frames[1]);
    let p1_f64 = flat_f64(&pan_frames[2]);
    let p2_f64 = flat_f64(&pan_frames[3]);
    let summary = crate::summarize_hybrid_benchmark(
        &times_f64, &ref_f64, &rt_f64, &p0_f64, &p1_f64, &p2_f64, width as i64, height as i64,
    );
    let mut sorted = frame_times_ms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p95_ms = sorted[(sorted.len() - 1).min(((sorted.len() as f32) * 0.95) as usize)];

    let _ = save_hdr_and_png(
        &rt_linear, width, height, scene.environment.exposure,
        &output_dir.join("realtime-frame-10.png"), &output_dir.join("realtime-frame-10.hdr"),
        &scene.scene_name, "realtime", 1, summary.mean_milliseconds as f32,
        gpu_scene.bvh_node_count, scene.triangles.len(), scene.analytic_prims.len(),
    )?;

    let report = RealtimeBenchmarkMetrics {
        scene_name: scene.scene_name,
        width,
        height,
        target_budget_ms: 16.67,
        frame_times_ms,
        mean_frame_ms: summary.mean_milliseconds as f32,
        median_frame_ms: summary.median_milliseconds as f32,
        p95_frame_ms: p95_ms,
        fps_estimate: summary.frames_per_second as f32,
        meets_60fps_budget: summary.passed_60fps,
        reference_samples: ref_samples,
        rms_vs_reference: summary.rms_error as f32,
        psnr_db_vs_reference: summary.psnr_decibels as f32,
        temporal_flicker: summary.temporal_flicker as f32,
    };

    let metrics_path = output_dir.join("realtime-metrics.json");
    std::fs::write(&metrics_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "benchmark-realtime {}x{} | median={:.2} ms ({:.1} FPS) | RMS={:.4} | PSNR={:.2} dB | flicker={:.5} -> {}",
        width, height, report.median_frame_ms, report.fps_estimate,
        report.rms_vs_reference, report.psnr_db_vs_reference, report.temporal_flicker,
        metrics_path.display()
    );
    Ok(())
}
