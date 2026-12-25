mod assets;
mod audit;
mod bvh;
mod camera;
mod hybrid_realtime;
mod ibl;
mod land_resolver;
mod live_daemon;
mod path_tracer;
mod reference_lab;
mod render_graph;
mod renderer_2d;
mod renderer_3d;
mod video;
mod world;
mod world_path_tracer;

use anyhow::{Context, Result};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use assets::DefaultTextures;
use camera::{CameraPreset, InteractiveCamera};
use ibl::{build_ibl_from_hdri, IblResources};
use render_graph::{FrameBudgetGovernor, RenderGraphTargets};
use renderer_2d::{HudTelemetry, VelloOverlayRenderer};
use renderer_3d::Renderer3d;
use world::{WorldManifest, WorldScene};

struct CliOptions {
    world_manifest_path: PathBuf,
    audit_directory: Option<PathBuf>,
    pathtrace_world_directory: Option<PathBuf>,
    record_video_path: Option<PathBuf>,
    reference_lab_directory: Option<PathBuf>,
    render_scene_path: Option<PathBuf>,
    output_path: Option<PathBuf>,
    benchmark_realtime_directory: Option<PathBuf>,
    scene_filter: Vec<String>,
    spectral: bool,
    live_daemon: bool,
    render_mode: String,
    samples: u32,
    width: u32,
    height: u32,
    width_explicit: bool,
    height_explicit: bool,
    frames_per_second: u32,
    seconds: f32,
    hud_enabled: bool,
}

fn parse_cli_options() -> CliOptions {
    let mut options = CliOptions {
        world_manifest_path: PathBuf::from("tmp/mount-shasta-world.json"),
        audit_directory: None,
        pathtrace_world_directory: None,
        record_video_path: None,
        reference_lab_directory: None,
        render_scene_path: None,
        output_path: None,
        benchmark_realtime_directory: None,
        scene_filter: Vec::new(),
        spectral: false,
        live_daemon: false,
        render_mode: "reference".to_string(),
        samples: 64,
        width: 1600,
        height: 900,
        width_explicit: false,
        height_explicit: false,
        frames_per_second: 60,
        seconds: 20.0,
        hud_enabled: true,
    };

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--world" if i + 1 < args.len() => {
                options.world_manifest_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--audit" if i + 1 < args.len() => {
                options.audit_directory = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--pathtrace-world" if i + 1 < args.len() => {
                options.pathtrace_world_directory = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--record-video" if i + 1 < args.len() => {
                options.record_video_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--reference-lab" if i + 1 < args.len() => {
                options.reference_lab_directory = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--render-scene" if i + 1 < args.len() => {
                options.render_scene_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--output" if i + 1 < args.len() => {
                options.output_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--benchmark-realtime" if i + 1 < args.len() => {
                options.benchmark_realtime_directory = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--scene" if i + 1 < args.len() => {
                options.scene_filter.push(args[i + 1].trim().to_string());
                i += 2;
            }
            "--scenes" if i + 1 < args.len() => {
                for part in args[i + 1].split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        options.scene_filter.push(trimmed.to_string());
                    }
                }
                i += 2;
            }
            "--spectral" => {
                options.spectral = true;
                i += 1;
            }
            "--live-daemon" => {
                options.live_daemon = true;
                i += 1;
            }
            "--mode" if i + 1 < args.len() => {
                options.render_mode = args[i + 1].clone();
                i += 2;
            }
            "--samples" if i + 1 < args.len() => {
                options.samples = args[i + 1].parse().unwrap_or(64).max(1);
                i += 2;
            }
            "--width" if i + 1 < args.len() => {
                options.width = args[i + 1].parse().unwrap_or(1600).max(16);
                options.width_explicit = true;
                i += 2;
            }
            "--height" if i + 1 < args.len() => {
                options.height = args[i + 1].parse().unwrap_or(900).max(16);
                options.height_explicit = true;
                i += 2;
            }
            "--frames-per-second" if i + 1 < args.len() => {
                options.frames_per_second = args[i + 1].parse().unwrap_or(60);
                i += 2;
            }
            "--seconds" if i + 1 < args.len() => {
                options.seconds = args[i + 1].parse().unwrap_or(20.0);
                i += 2;
            }
            "--no-hud" => {
                options.hud_enabled = false;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    options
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
        let camera = InteractiveCamera::from_preset(&presets[0]);
        let now = Instant::now();
        Self {
            hud_enabled,
            manifest,
            window: None,
            surface: None,
            surface_config: None,
            device: None,
            queue: None,
            targets: None,
            renderer_3d: None,
            renderer_2d: None,
            ibl: None,
            scene: None,
            camera,
            presets,
            governor: FrameBudgetGovernor::new(),
            dragging: false,
            last_cursor: None,
            start_time: now,
            last_frame_time: now,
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
        // Use non-sRGB swapchain format because our AgX composite outputs exact sRGB + Vello sRGB overlay
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| {
                matches!(
                    f,
                    wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
                )
            })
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
        let font_path = land_resolver::resolve_asset_path(&self.manifest.crowmark_font_path)?;
        let hdri_path = land_resolver::resolve_asset_path(&self.manifest.lighting.hdri_path)?;
        let renderer_2d = VelloOverlayRenderer::new(&device, &font_path)?;
        let defaults = DefaultTextures::new(&device, &queue);
        let ibl = build_ibl_from_hdri(&device, &queue, &hdri_path)?;
        let scene = WorldScene::from_manifest(
            &device,
            &queue,
            &renderer_3d.material_bgl,
            &defaults,
            &self.manifest,
        )?;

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
        println!(
            "Native Metal window ready: {}x{} ({:?})",
            size.width, size.height, format
        );
        window.request_redraw();
        Ok(())
    }
}

impl ApplicationHandler for InteractiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attrs = Window::default_attributes()
                .with_title("ClueSurf Unified Graphics Engine (Term -> Slang -> wgpu + Vello)")
                .with_inner_size(LogicalSize::new(1280.0, 720.0));
            let window = Arc::new(
                event_loop
                    .create_window(attrs)
                    .expect("Create native Metal window"),
            );
            self.init_gpu(window).expect("Initialize GPU engine");
        } else if let Some(ref window) = self.window {
            window.request_redraw();
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref window) = self.window {
            window.request_redraw();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let (Some(surface), Some(cfg), Some(device)) = (
                    self.surface.as_ref(),
                    self.surface_config.as_mut(),
                    self.device.as_ref(),
                ) {
                    if new_size.width > 0 && new_size.height > 0 {
                        cfg.width = new_size.width;
                        cfg.height = new_size.height;
                        surface.configure(device, cfg);
                        self.targets = Some(RenderGraphTargets::new(device, cfg.width, cfg.height));
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left {
                    self.dragging = state == ElementState::Pressed;
                    if !self.dragging {
                        self.last_cursor = None;
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging {
                    if let Some((lx, ly)) = self.last_cursor {
                        self.camera
                            .rotate((position.x - lx) as f32, (position.y - ly) as f32);
                    }
                    self.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.04,
                };
                self.camera.zoom(scroll);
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
                        KeyCode::Digit1 if pressed => self.camera.apply_preset(&self.presets[0]),
                        KeyCode::Digit2 if pressed => self.camera.apply_preset(&self.presets[1]),
                        KeyCode::Digit3 if pressed => self.camera.apply_preset(&self.presets[2]),
                        KeyCode::Digit4 if pressed => self.camera.apply_preset(&self.presets[3]),
                        KeyCode::Digit5 if pressed => self.camera.apply_preset(&self.presets[4]),
                        KeyCode::Digit6 if pressed => self.camera.apply_preset(&self.presets[5]),
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame_time).as_secs_f32().clamp(0.001, 0.1);
                self.last_frame_time = now;
                self.governor.record_frame_seconds(dt);
                self.camera
                    .step_keyboard(dt, |x, z| self.manifest.terrain_height(x, z));

                if let (
                    Some(surface),
                    Some(device),
                    Some(queue),
                    Some(targets),
                    Some(renderer_3d),
                    Some(renderer_2d),
                    Some(ibl),
                    Some(scene),
                ) = (
                    self.surface.as_ref(),
                    self.device.as_ref(),
                    self.queue.as_ref(),
                    self.targets.as_ref(),
                    self.renderer_3d.as_ref(),
                    self.renderer_2d.as_mut(),
                    self.ibl.as_ref(),
                    self.scene.as_ref(),
                ) {
                    let frame = match surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(tex)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
                        wgpu::CurrentSurfaceTexture::Outdated
                        | wgpu::CurrentSurfaceTexture::Lost => {
                            if let Some(cfg) = self.surface_config.as_ref() {
                                surface.configure(device, cfg);
                            }
                            return;
                        }
                        _ => return,
                    };
                    let view = frame
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());

                    if self.hud_enabled {
                        let telemetry = HudTelemetry {
                            preset_name: &self.camera.active_preset_name,
                            fps: self.governor.smoothed_fps(),
                            frame_ms: self.governor.smoothed_frame_ms(),
                            width: targets.width,
                            height: targets.height,
                            yaw_radians: self.camera.yaw,
                        };
                        let _ = renderer_2d.render(
                            device,
                            queue,
                            &targets.overlay_2d_view,
                            &telemetry,
                        );
                    }

                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("interactive.frame_encoder"),
                        });
                    renderer_3d.encode_frame(
                        device,
                        queue,
                        &mut encoder,
                        targets,
                        &view,
                        ibl,
                        scene,
                        &self.camera,
                        self.start_time.elapsed().as_secs_f32(),
                        self.hud_enabled,
                    );
                    queue.submit(Some(encoder.finish()));
                    queue.present(frame);
                }

                if let Some(ref window) = self.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<()> {
    let options = parse_cli_options();

    if options.live_daemon {
        let (device, queue) = create_headless_device()?;
        return live_daemon::run_live_daemon(&device, &queue);
    }

    if let Some(ref lab_dir) = options.reference_lab_directory {
        let (device, queue) = create_headless_device()?;
        let width = if options.width_explicit {
            options.width
        } else {
            640
        };
        let height = if options.height_explicit {
            options.height
        } else {
            480
        };
        let filter = if options.scene_filter.is_empty() {
            None
        } else {
            Some(options.scene_filter.as_slice())
        };
        return path_tracer::run_reference_lab(
            &device,
            &queue,
            lab_dir,
            width,
            height,
            options.samples,
            filter,
            options.spectral,
        );
    }

    if let Some(ref scene_path) = options.render_scene_path {
        let (device, queue) = create_headless_device()?;
        let width = if options.width_explicit {
            options.width
        } else {
            800
        };
        let height = if options.height_explicit {
            options.height
        } else {
            600
        };
        let out_png = options
            .output_path
            .clone()
            .unwrap_or_else(|| PathBuf::from("render-output.png"));
        return path_tracer::render_scene_file(
            &device,
            &queue,
            scene_path,
            &out_png,
            width,
            height,
            options.samples,
            &options.render_mode,
            options.spectral,
        );
    }

    if let Some(ref bench_dir) = options.benchmark_realtime_directory {
        let (device, queue) = create_headless_device()?;
        let width = if options.width_explicit {
            options.width
        } else {
            640
        };
        let height = if options.height_explicit {
            options.height
        } else {
            360
        };
        return hybrid_realtime::run_realtime_benchmark(&device, &queue, bench_dir, width, height);
    }

    let manifest = WorldManifest::load(&options.world_manifest_path)?;
    let presets = manifest.camera_presets();
    let keyframes = manifest.camera_keyframes();

    if let Some(ref pt_dir) = options.pathtrace_world_directory {
        let (device, queue) = create_headless_device()?;
        let width = if options.width_explicit {
            options.width
        } else {
            960
        };
        let height = if options.height_explicit {
            options.height
        } else {
            540
        };
        return world_path_tracer::run_world_pathtrace_suite(
            &device,
            &queue,
            &manifest,
            &presets,
            &keyframes,
            pt_dir,
            width,
            height,
            options.samples,
        );
    }

    if options.audit_directory.is_some() || options.record_video_path.is_some() {
        let (device, queue) = create_headless_device()?;
        let renderer_3d = Renderer3d::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let font_path = land_resolver::resolve_asset_path(&manifest.crowmark_font_path)?;
        let hdri_path = land_resolver::resolve_asset_path(&manifest.lighting.hdri_path)?;
        let mut renderer_2d = VelloOverlayRenderer::new(&device, &font_path)?;
        let defaults = DefaultTextures::new(&device, &queue);
        let ibl = build_ibl_from_hdri(&device, &queue, &hdri_path)?;
        let scene = WorldScene::from_manifest(
            &device,
            &queue,
            &renderer_3d.material_bgl,
            &defaults,
            &manifest,
        )?;

        if let Some(ref audit_dir) = options.audit_directory {
            audit::run_visual_audit(
                &device,
                &queue,
                &renderer_3d,
                &mut renderer_2d,
                &ibl,
                &scene,
                &presets,
                &keyframes,
                audit_dir,
                options.width,
                options.height,
            )?;
        }

        if let Some(ref video_path) = options.record_video_path {
            video::record_cinema_video(
                &device,
                &queue,
                &renderer_3d,
                &mut renderer_2d,
                &ibl,
                &scene,
                &keyframes,
                video_path,
                options.width,
                options.height,
                options.frames_per_second,
                options.seconds,
                options.hud_enabled,
            )?;
        }
        return Ok(());
    }

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = InteractiveApp::new(manifest, options.hud_enabled);
    event_loop.run_app(&mut app)?;
    Ok(())
}
