#![allow(dead_code, unused_variables, unused_mut, unused_parens, non_snake_case)]
include!(concat!(env!("OUT_DIR"), "/fate_world_engine.rs"));

mod assets;
mod audit;
mod bvh;
mod hybrid_realtime;
mod ibl;
mod live_daemon;
mod path_tracer;
mod reference_lab;
mod render_graph;
mod renderer_2d;
mod renderer_3d;
mod video;
mod world;

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use assets::DefaultTextures;
use ibl::{build_ibl_from_hdri, IblResources};
use render_graph::{FrameBudgetGovernor, RenderGraphTargets};
use renderer_2d::{HudTelemetry, VelloOverlayRenderer};
use renderer_3d::Renderer3d;
use world::{WorldManifest, WorldScene};

fn opt_path(value: &str) -> Option<PathBuf> {
    (!value.is_empty()).then(|| PathBuf::from(value))
}

pub(crate) fn resolve_asset_path(raw: &str) -> Result<PathBuf> {
    if raw.starts_with("land://") {
        let cache = std::env::var("CLUESURF_LAND_CACHE").unwrap_or_else(|_| ".base/land".to_string());
        let nas = std::env::var("CLUESURF_NAS_BAKED_WORLDS").unwrap_or_else(|_| "/Volumes/Data/datasets/baked-worlds".to_string());
        let r2 = std::env::var("CLUESURF_LAND_R2_ORIGIN").unwrap_or_else(|_| "https://land.term.surf".to_string());
        let hf = std::env::var("CLUESURF_LAND_HF_ORIGIN").unwrap_or_else(|_| "https://huggingface.co/datasets/cluesurf".to_string());
        let plan = resolve_land_uri_plan(raw.to_string(), "", cache, nas, r2, hf);
        if !plan.error_message.is_empty() { anyhow::bail!("{}", plan.error_message); }
        for path in [&plan.local_cache_path, &plan.nas_override_path] {
            if !path.is_empty() && Path::new(path).exists() { return Ok(PathBuf::from(path)); }
        }
        anyhow::bail!("Land asset '{raw}' not cached locally ({}) or on NAS ({})", plan.local_cache_path, plan.nas_override_path);
    }
    let direct = Path::new(raw);
    if direct.exists() { return Ok(direct.to_path_buf()); }
    let asset_root = std::env::var("CLUESURF_SHASTA_ASSET_DIR").ok().map(PathBuf::from).filter(|p| p.exists())
        .or_else(|| std::env::var("HOME").ok().map(|h| PathBuf::from(h).join("Desktop/term/shasta-assets")).filter(|p| p.exists()));
    if let Some(root) = asset_root {
        for cand in build_asset_path_candidates(raw.to_string(), root.to_string_lossy().into_owned()).borrow().iter() {
            if Path::new(cand).exists() { return Ok(PathBuf::from(cand)); }
        }
    }
    Ok(direct.to_path_buf())
}

fn create_headless_device() -> Result<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .context("Requesting high-performance Metal/Vulkan GPU adapter")?;

    let adapter_limits = adapter.limits();
    let required_limits = wgpu::Limits {
        max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
        max_buffer_size: adapter_limits.max_buffer_size,
        max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d,
        max_texture_array_layers: adapter_limits.max_texture_array_layers,
        ..wgpu::Limits::default()
    };

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cluesurf.engine.device"),
        required_features: wgpu::Features::empty(),
        required_limits,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .context("Creating wgpu device")?;
    Ok((device, queue))
}

struct InteractiveApp {
    manifest: WorldManifest,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    targets: Option<RenderGraphTargets>,
    renderer_3d: Option<Renderer3d>,
    renderer_2d: Option<VelloOverlayRenderer>,
    ibl: Option<IblResources>,
    scene: Option<WorldScene>,
    camera: InteractiveCamera,
    presets: Vec<CameraPreset>,
    governor: FrameBudgetGovernor,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    hud_enabled: bool,
    start_time: Instant,
    last_frame_time: Instant,
}

impl InteractiveApp {
    fn new(manifest: WorldManifest, hud_enabled: bool) -> Self {
        let presets = manifest.camera_presets();
        let camera = make_camera_from_preset(presets[0].clone());
        let now = Instant::now();
        Self {
            hud_enabled, manifest, window: None, surface: None, surface_config: None, device: None, queue: None,
            targets: None, renderer_3d: None, renderer_2d: None, ibl: None, scene: None, camera, presets,
            governor: FrameBudgetGovernor::new(), dragging: false, last_cursor: None, start_time: now, last_frame_time: now,
        }
    }

    fn init_gpu(&mut self, window: Arc<Window>) -> Result<()> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .context("Requesting window-compatible GPU adapter")?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cluesurf.engine.window_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .unwrap_or(caps.formats[0]);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let targets = RenderGraphTargets::new(&device, surface_config.width, surface_config.height);
        let renderer_3d = Renderer3d::new(&device, format);
        let font_path = resolve_asset_path(&self.manifest.crowmark_font_path)?;
        let hdri_path = resolve_asset_path(&self.manifest.lighting.hdri_path)?;
        let renderer_2d = VelloOverlayRenderer::new(&device, &font_path)?;
        let defaults = DefaultTextures::new(&device, &queue);
        let ibl = build_ibl_from_hdri(&device, &queue, &hdri_path)?;
        let scene = WorldScene::from_manifest(&device, &queue, &renderer_3d.material_bgl, &defaults, &self.manifest)?;

        self.window = Some(window.clone());
        self.surface = Some(surface);
        self.surface_config = Some(surface_config);
        self.device = Some(device);
        self.queue = Some(queue);
        self.targets = Some(targets);
        self.renderer_3d = Some(renderer_3d);
        self.renderer_2d = Some(renderer_2d);
        self.ibl = Some(ibl);
        self.scene = Some(scene);
        println!("Native Metal window ready: {}x{} ({:?})", size.width, size.height, format);
        window.request_redraw();
        Ok(())
    }
}

impl ApplicationHandler for InteractiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attrs = Window::default_attributes()
                .with_title("ClueSurf Unified Graphics Engine (Fate -> Slang -> wgpu + Vello)")
                .with_inner_size(LogicalSize::new(1280.0, 720.0));
            let window = Arc::new(event_loop.create_window(attrs).expect("Create native Metal window"));
            self.init_gpu(window).expect("Initialize GPU engine");
        } else if let Some(ref window) = self.window {
            window.request_redraw();
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref window) = self.window { window.request_redraw(); }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let (Some(surface), Some(cfg), Some(device)) = (self.surface.as_ref(), self.surface_config.as_mut(), self.device.as_ref()) {
                    if new_size.width > 0 && new_size.height > 0 {
                        cfg.width = new_size.width;
                        cfg.height = new_size.height;
                        surface.configure(device, cfg);
                        self.targets = Some(RenderGraphTargets::new(device, cfg.width, cfg.height));
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } if button == MouseButton::Left => {
                self.dragging = state == ElementState::Pressed;
                if !self.dragging { self.last_cursor = None; }
            }
            WindowEvent::CursorMoved { position, .. } if self.dragging => {
                if let Some((lx, ly)) = self.last_cursor {
                    self.camera = camera_rotate(self.camera.clone(), position.x - lx, position.y - ly);
                }
                self.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y * 0.04,
                };
                self.camera = camera_zoom(self.camera.clone(), scroll);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape if pressed => event_loop.exit(),
                        KeyCode::KeyW | KeyCode::ArrowUp => self.camera.move_forward = pressed,
                        KeyCode::KeyS | KeyCode::ArrowDown => self.camera.move_backward = pressed,
                        KeyCode::KeyA | KeyCode::ArrowLeft => self.camera.move_left = pressed,
                        KeyCode::KeyD | KeyCode::ArrowRight => self.camera.move_right = pressed,
                        KeyCode::KeyE => self.camera.move_up = pressed,
                        KeyCode::KeyQ => self.camera.move_down = pressed,
                        KeyCode::ShiftLeft | KeyCode::ShiftRight => self.camera.sprint = pressed,
                        KeyCode::KeyH if pressed => self.hud_enabled = !self.hud_enabled,
                        KeyCode::Digit1 if pressed => self.camera = make_camera_from_preset(self.presets[0].clone()),
                        KeyCode::Digit2 if pressed => self.camera = make_camera_from_preset(self.presets[1].clone()),
                        KeyCode::Digit3 if pressed => self.camera = make_camera_from_preset(self.presets[2].clone()),
                        KeyCode::Digit4 if pressed => self.camera = make_camera_from_preset(self.presets[3].clone()),
                        KeyCode::Digit5 if pressed => self.camera = make_camera_from_preset(self.presets[4].clone()),
                        KeyCode::Digit6 if pressed => self.camera = make_camera_from_preset(self.presets[5].clone()),
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame_time).as_secs_f32().clamp(0.001, 0.1);
                self.last_frame_time = now;
                self.governor.record_frame_seconds(dt);
                let (px, pz) = (self.camera.position_x, self.camera.position_z);
                let ground_y = self.manifest.terrain_height(px as f32, pz as f32) as f64;
                self.camera = camera_step_movement(self.camera.clone(), dt as f64, ground_y);
                if self.camera.position_x != px || self.camera.position_z != pz {
                    let min_y = (self.manifest.terrain_height(self.camera.position_x as f32, self.camera.position_z as f32) + 0.14) as f64;
                    self.camera.position_y = self.camera.position_y.max(min_y);
                }

                if let (Some(surface), Some(device), Some(queue), Some(targets), Some(renderer_3d), Some(renderer_2d), Some(ibl), Some(scene)) = (
                    self.surface.as_ref(), self.device.as_ref(), self.queue.as_ref(), self.targets.as_ref(),
                    self.renderer_3d.as_ref(), self.renderer_2d.as_mut(), self.ibl.as_ref(), self.scene.as_ref(),
                ) {
                    let frame = match surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(tex) | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
                        wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                            if let Some(cfg) = self.surface_config.as_ref() { surface.configure(device, cfg); }
                            return;
                        }
                        _ => return,
                    };
                    let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                    if self.hud_enabled {
                        let telemetry = HudTelemetry {
                            preset_name: &self.camera.active_preset_name,
                            fps: self.governor.smoothed_fps(),
                            frame_ms: self.governor.smoothed_frame_ms(),
                            width: targets.width,
                            height: targets.height,
                            yaw_radians: self.camera.yaw as f32,
                        };
                        let _ = renderer_2d.render(device, queue, &targets.overlay_2d_view, &telemetry);
                    }
                    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("interactive.frame_encoder") });
                    renderer_3d.encode_frame(device, queue, &mut encoder, targets, &view, ibl, scene, &self.camera, self.start_time.elapsed().as_secs_f32(), self.hud_enabled);
                    queue.submit(Some(encoder.finish()));
                    queue.present(frame);
                }
                if let Some(ref window) = self.window { window.request_redraw(); }
            }
            _ => {}
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let options = parse_engine_cli_options(&args);
    let samples = options.samples as u32;
    let width = options.width as u32;
    let height = options.height as u32;
    let fps = options.frames_per_second as u32;
    let seconds = options.seconds as f32;

    if options.live_daemon {
        let (device, queue) = create_headless_device()?;
        return live_daemon::run_live_daemon(&device, &queue);
    }
    if let Some(ref lab_dir) = opt_path(&options.reference_lab_directory) {
        let (device, queue) = create_headless_device()?;
        let (w, h) = (if options.width_explicit { width } else { 640 }, if options.height_explicit { height } else { 480 });
        let filter = (!options.scene_filter.is_empty()).then_some(options.scene_filter.as_slice());
        return path_tracer::run_reference_lab(&device, &queue, lab_dir, w, h, samples, filter, options.spectral);
    }
    if let Some(ref scene_path) = opt_path(&options.render_scene_path) {
        let (device, queue) = create_headless_device()?;
        let (w, h) = (if options.width_explicit { width } else { 800 }, if options.height_explicit { height } else { 600 });
        let out_png = opt_path(&options.output_path).unwrap_or_else(|| PathBuf::from("render-output.png"));
        return path_tracer::render_scene_file(&device, &queue, scene_path, &out_png, w, h, samples, &options.render_mode, options.spectral);
    }
    if let Some(ref bench_dir) = opt_path(&options.benchmark_realtime_directory) {
        let (device, queue) = create_headless_device()?;
        let (w, h) = (if options.width_explicit { width } else { 640 }, if options.height_explicit { height } else { 360 });
        return hybrid_realtime::run_realtime_benchmark(&device, &queue, bench_dir, w, h);
    }

    let manifest = WorldManifest::load(Path::new(&options.world_manifest_path))?;
    let presets = manifest.camera_presets();
    let keyframes = manifest.camera_keyframes();

    if let Some(ref pt_dir) = opt_path(&options.pathtrace_world_directory) {
        let (device, queue) = create_headless_device()?;
        let (w, h) = (if options.width_explicit { width } else { 960 }, if options.height_explicit { height } else { 540 });
        return path_tracer::run_world_pathtrace_suite(&device, &queue, &manifest, &presets, &keyframes, pt_dir, w, h, samples, None);
    }
    if let Some(ref vid_dir) = opt_path(&options.pathtrace_video_directory) {
        let (device, queue) = create_headless_device()?;
        let (w, h) = (if options.width_explicit { width } else { 960 }, if options.height_explicit { height } else { 540 });
        return path_tracer::run_world_pathtrace_suite(&device, &queue, &manifest, &presets, &keyframes, vid_dir, w, h, samples, Some((fps, seconds)));
    }

    let audit_directory = opt_path(&options.audit_directory);
    let record_video_path = opt_path(&options.record_video_path);
    if audit_directory.is_some() || record_video_path.is_some() {
        let (device, queue) = create_headless_device()?;
        let renderer_3d = Renderer3d::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let font_path = resolve_asset_path(&manifest.crowmark_font_path)?;
        let hdri_path = resolve_asset_path(&manifest.lighting.hdri_path)?;
        let mut renderer_2d = VelloOverlayRenderer::new(&device, &font_path)?;
        let defaults = DefaultTextures::new(&device, &queue);
        let ibl = build_ibl_from_hdri(&device, &queue, &hdri_path)?;
        let scene = WorldScene::from_manifest(&device, &queue, &renderer_3d.material_bgl, &defaults, &manifest)?;

        if let Some(ref audit_dir) = audit_directory {
            audit::run_visual_audit(&device, &queue, &renderer_3d, &mut renderer_2d, &ibl, &scene, &presets, &keyframes, audit_dir, width, height)?;
        }
        if let Some(ref video_path) = record_video_path {
            video::record_cinema_video(&device, &queue, &renderer_3d, &mut renderer_2d, &ibl, &scene, &keyframes, video_path, width, height, fps, seconds, options.hud_enabled)?;
        }
        return Ok(());
    }

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = InteractiveApp::new(manifest, options.hud_enabled);
    event_loop.run_app(&mut app)?;
    Ok(())
}
