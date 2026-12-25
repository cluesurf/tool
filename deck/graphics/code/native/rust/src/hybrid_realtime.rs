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
    width: u32,
    height: u32,
    step_size: u32,
    remodulate_flag: u32,
    phi_color: f32,
    phi_normal: f32,
    phi_depth: f32,
    pad1: f32,
}

const _: () = assert!(std::mem::size_of::<HybridUniforms>() == 224);
const _: () = assert!(std::mem::size_of::<AtrousUniforms>() == 32);

const HYBRID_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/hybrid_gbuffer.wgsl"));
const RESTIR_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/hybrid_restir.wgsl"));
const SVGF_TEMPORAL_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/hybrid_svgf_temporal.wgsl"));
const SVGF_ATROUS_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/hybrid_svgf_atrous.wgsl"));
const NEXTGEN_WGSL_MODULES: [(&str, &str); 7] = [
    ("meshlet_cull", include_str!(concat!(env!("OUT_DIR"), "/meshlet_cull.wgsl"))),
    ("visibility_buffer", include_str!(concat!(env!("OUT_DIR"), "/visibility_buffer.wgsl"))),
    ("temporal_upscaler", include_str!(concat!(env!("OUT_DIR"), "/temporal_upscaler.wgsl"))),
    ("restir_pt", include_str!(concat!(env!("OUT_DIR"), "/restir_pt.wgsl"))),
    ("volumetric_fog", include_str!(concat!(env!("OUT_DIR"), "/volumetric_fog.wgsl"))),
    ("camera_post", include_str!(concat!(env!("OUT_DIR"), "/camera_post.wgsl"))),
    ("tree64_agg", include_str!(concat!(env!("OUT_DIR"), "/tree64_agg.wgsl"))),
];

pub struct HybridRealtimeRenderer {
    width: u32,
    height: u32,
    gbuffer_bgl: wgpu::BindGroupLayout,
    gbuffer_pipeline: wgpu::ComputePipeline,
    restir_bgl: wgpu::BindGroupLayout,
    restir_pipeline: wgpu::ComputePipeline,
    temporal_bgl: wgpu::BindGroupLayout,
    temporal_pipeline: wgpu::ComputePipeline,
    atrous_bgl: wgpu::BindGroupLayout,
    atrous_pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    atrous_uniform_bufs: [wgpu::Buffer; 3],
    gbuf_a: wgpu::Buffer,
    gbuf_b: wgpu::Buffer,
    restir_buf: wgpu::Buffer,
    history_a: wgpu::Buffer,
    history_b: wgpu::Buffer,
    moments_a: wgpu::Buffer,
    moments_b: wgpu::Buffer,
    atrous_ping: wgpu::Buffer,
    atrous_pong: wgpu::Buffer,
    prev_view_proj: [[f32; 4]; 4],
    ping_toggle: bool,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl HybridRealtimeRenderer {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let pixel_count = (width as u64) * (height as u64);

        for (label, wgsl) in NEXTGEN_WGSL_MODULES {
            let _ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        }
        let gbuf_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt.gbuffer_wgsl"),
            source: wgpu::ShaderSource::Wgsl(HYBRID_WGSL.into()),
        });
        let restir_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt.restir_wgsl"),
            source: wgpu::ShaderSource::Wgsl(RESTIR_WGSL.into()),
        });
        let temporal_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt.svgf_temporal_wgsl"),
            source: wgpu::ShaderSource::Wgsl(SVGF_TEMPORAL_WGSL.into()),
        });
        let atrous_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt.svgf_atrous_wgsl"),
            source: wgpu::ShaderSource::Wgsl(SVGF_ATROUS_WGSL.into()),
        });

        let gbuffer_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt.gbuffer_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
            ],
        });
        let gbuffer_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt.gbuffer_pl"),
            bind_group_layouts: &[Some(&gbuffer_bgl)],
            immediate_size: 0,
        });
        let gbuffer_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt.gbuffer_pipe"),
            layout: Some(&gbuffer_pl),
            module: &gbuf_shader,
            entry_point: Some("cs_gbuffer_visibility"),
            compilation_options: Default::default(),
            cache: None,
        });

        let restir_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt.restir_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, false),
            ],
        });
        let restir_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt.restir_pl"),
            bind_group_layouts: &[Some(&restir_bgl)],
            immediate_size: 0,
        });
        let restir_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt.restir_pipe"),
            layout: Some(&restir_pl),
            module: &restir_shader,
            entry_point: Some("cs_restir_di_gi"),
            compilation_options: Default::default(),
            cache: None,
        });

        let temporal_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt.temporal_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        });
        let temporal_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt.temporal_pl"),
            bind_group_layouts: &[Some(&temporal_bgl)],
            immediate_size: 0,
        });
        let temporal_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt.temporal_pipe"),
            layout: Some(&temporal_pl),
            module: &temporal_shader,
            entry_point: Some("cs_svgf_temporal"),
            compilation_options: Default::default(),
            cache: None,
        });

        let atrous_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt.atrous_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });
        let atrous_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt.atrous_pl"),
            bind_group_layouts: &[Some(&atrous_bgl)],
            immediate_size: 0,
        });
        let atrous_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt.atrous_pipe"),
            layout: Some(&atrous_pl),
            module: &atrous_shader,
            entry_point: Some("cs_svgf_atrous"),
            compilation_options: Default::default(),
            cache: None,
        });

        let make_storage = |label: &str, bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt.uniforms"),
            size: std::mem::size_of::<HybridUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let make_atrous_u = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<AtrousUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let atrous_uniform_bufs = [
            make_atrous_u("rt.atrous_u0"),
            make_atrous_u("rt.atrous_u1"),
            make_atrous_u("rt.atrous_u2"),
        ];

        Self {
            width,
            height,
            gbuffer_bgl,
            gbuffer_pipeline,
            restir_bgl,
            restir_pipeline,
            temporal_bgl,
            temporal_pipeline,
            atrous_bgl,
            atrous_pipeline,
            uniform_buf,
            atrous_uniform_bufs,
            gbuf_a: make_storage("rt.gbuf_a", pixel_count * 64),
            gbuf_b: make_storage("rt.gbuf_b", pixel_count * 64),
            restir_buf: make_storage("rt.restir", pixel_count * 48),
            history_a: make_storage("rt.history_a", pixel_count * 16),
            history_b: make_storage("rt.history_b", pixel_count * 16),
            moments_a: make_storage("rt.moments_a", pixel_count * 16),
            moments_b: make_storage("rt.moments_b", pixel_count * 16),
            atrous_ping: make_storage("rt.atrous_ping", pixel_count * 16),
            atrous_pong: make_storage("rt.atrous_pong", pixel_count * 16),
            prev_view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            ping_toggle: false,
        }
    }

    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &PhysicalSceneData,
        gpu_scene: &GpuSceneBuffers,
        frame_index: u32,
        reset_history: bool,
    ) -> Result<f32> {
        let (origin, forward, right, up) = scene.camera.basis();
        let tan_fov = (scene.camera.fov_degrees.to_radians() * 0.5).tan();
        let aspect = (self.width as f32) / (self.height as f32);
        let curr_vp = scene.camera.view_projection(self.width, self.height);
        if reset_history {
            self.prev_view_proj = curr_vp.to_cols_array_2d();
        }
        let sun_dir = Vec3::from_array(scene.environment.sun_direction).normalize_or_zero();
        let sun_enabled = if !scene.environment.is_uniform_furnace
            && (scene.environment.sun_color[0]
                + scene.environment.sun_color[1]
                + scene.environment.sun_color[2])
                > 1e-4
        {
            1.0
        } else {
            0.0
        };

        let uniforms = HybridUniforms {
            cam_origin_fov: [origin.x, origin.y, origin.z, tan_fov],
            cam_forward_aspect: [forward.x, forward.y, forward.z, aspect],
            cam_right_pad: [right.x, right.y, right.z, 0.0],
            cam_up_pad: [up.x, up.y, up.z, 0.0],
            prev_view_proj: self.prev_view_proj,
            viewport_frame: [
                self.width,
                self.height,
                frame_index,
                if reset_history { 1 } else { 0 },
            ],
            counts_flags: [
                gpu_scene.num_lights,
                if scene.environment.is_uniform_furnace {
                    1
                } else {
                    0
                },
                0,
                0,
            ],
            sky_color_sun_rad: [
                scene.environment.sky_color[0],
                scene.environment.sky_color[1],
                scene.environment.sky_color[2],
                scene.environment.sun_angular_radius_deg.to_radians().cos(),
            ],
            ground_color_pad: [
                scene.environment.ground_color[0],
                scene.environment.ground_color[1],
                scene.environment.ground_color[2],
                0.0,
            ],
            sun_dir_enabled: [sun_dir.x, sun_dir.y, sun_dir.z, sun_enabled],
            sun_color_exposure: [
                scene.environment.sun_color[0],
                scene.environment.sun_color[1],
                scene.environment.sun_color[2],
                scene.environment.exposure,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let (gbuf_curr, gbuf_prev) = if self.ping_toggle {
            (&self.gbuf_b, &self.gbuf_a)
        } else {
            (&self.gbuf_a, &self.gbuf_b)
        };
        let (hist_in, hist_out) = if self.ping_toggle {
            (&self.history_a, &self.history_b)
        } else {
            (&self.history_b, &self.history_a)
        };
        let (mom_in, mom_out) = if self.ping_toggle {
            (&self.moments_a, &self.moments_b)
        } else {
            (&self.moments_b, &self.moments_a)
        };

        let gbuf_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt.gbuf_bg"),
            layout: &self.gbuffer_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu_scene.bvh_nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu_scene.prim_refs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu_scene.triangles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu_scene.analytic_prims_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: gpu_scene.materials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: gbuf_curr.as_entire_binding(),
                },
            ],
        });

        let restir_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt.restir_bg"),
            layout: &self.restir_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gpu_scene.bvh_nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu_scene.prim_refs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: gpu_scene.triangles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: gpu_scene.analytic_prims_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: gpu_scene.materials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: gpu_scene.lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: gbuf_curr.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.restir_buf.as_entire_binding(),
                },
            ],
        });

        let temporal_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt.temporal_bg"),
            layout: &self.temporal_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gbuf_curr.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gbuf_prev.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.restir_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: hist_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: mom_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: hist_out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: mom_out.as_entire_binding(),
                },
            ],
        });

        // Pre-upload 3 A-Trous pass uniforms (step 1, step 2, step 4 with final albedo remodulation)
        let steps = [
            (0usize, 1u32, 0u32, hist_out, &self.atrous_ping),
            (1usize, 2u32, 0u32, &self.atrous_ping, &self.atrous_pong),
            (2usize, 4u32, 1u32, &self.atrous_pong, &self.atrous_ping),
        ];
        let mut atrous_bgs = Vec::with_capacity(3);
        for (pass_idx, step_size, remodulate_flag, src_buf, dst_buf) in steps {
            let au = AtrousUniforms {
                width: self.width,
                height: self.height,
                step_size,
                remodulate_flag,
                phi_color: 3.5,
                phi_normal: 64.0,
                phi_depth: 0.06,
                pad1: 0.0,
            };
            queue.write_buffer(&self.atrous_uniform_bufs[pass_idx], 0, bytemuck::bytes_of(&au));
            atrous_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt.atrous_bg"),
                layout: &self.atrous_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.atrous_uniform_bufs[pass_idx].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: gbuf_curr.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: mom_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dst_buf.as_entire_binding(),
                    },
                ],
            }));
        }

        let wg_x = self.width.div_ceil(8);
        let wg_y = self.height.div_ceil(8);
        let start = Instant::now();

        // Encode all 6 passes (G-Buffer + ReSTIR DI/GI + SVGF Temporal + 3 A-Trous) in one submission
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rt.frame_passes"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rt.gbuffer_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.gbuffer_pipeline);
                pass.set_bind_group(0, &gbuf_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rt.restir_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.restir_pipeline);
                pass.set_bind_group(0, &restir_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rt.svgf_temporal_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.temporal_pipeline);
                pass.set_bind_group(0, &temporal_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            for bg in &atrous_bgs {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rt.atrous_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.atrous_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            queue.submit(Some(encoder.finish()));
        }

        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let elapsed_ms = start.elapsed().as_secs_f32() * 1000.0;

        self.prev_view_proj = curr_vp.to_cols_array_2d();
        self.ping_toggle = !self.ping_toggle;
        Ok(elapsed_ms)
    }

    pub fn readback_output_linear(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[f32; 4]>> {
        readback_vec4_buffer(
            device,
            queue,
            &self.atrous_ping,
            (self.width as usize) * (self.height as usize),
        )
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
        device,
        queue,
        &scene,
        &gpu_scene,
        &accum,
        width,
        height,
        ref_samples,
        10,
        [0, 0, width, height],
        true,
    )?;
    let ref_linear = pt.readback_accum_linear(device, queue, &accum, width, height)?;
    let _ = save_hdr_and_png(
        &ref_linear,
        width,
        height,
        scene.environment.exposure,
        &output_dir.join("reference-ground-truth.png"),
        &output_dir.join("reference-ground-truth.hdr"),
        &scene.scene_name,
        "reference",
        ref_samples,
        ref_ms,
        gpu_scene.bvh_node_count,
        scene.triangles.len(),
        scene.analytic_prims.len(),
    )?;

    // 2. Warmup + time 10 frames of Real-Time Hybrid (G-buffer + ReSTIR DI + SVGF) on GPU
    let mut rt = HybridRealtimeRenderer::new(device, width, height);
    let _ = rt.render_frame(device, queue, &scene, &gpu_scene, 0, true)?;

    let mut frame_times_ms = Vec::with_capacity(10);
    for frame_idx in 1..=10u32 {
        let ms = rt.render_frame(device, queue, &scene, &gpu_scene, frame_idx, false)?;
        frame_times_ms.push(ms);
    }
    let rt_linear = rt.readback_output_linear(device, queue)?;
    let (rms, psnr) = compute_rms_and_psnr(&ref_linear, &rt_linear, scene.environment.exposure);

    let mean_ms = frame_times_ms.iter().sum::<f32>() / (frame_times_ms.len() as f32);
    let mut sorted = frame_times_ms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_ms = sorted[sorted.len() / 2];
    let p95_ms = sorted[(sorted.len() - 1).min(((sorted.len() as f32) * 0.95) as usize)];

    let _ = save_hdr_and_png(
        &rt_linear,
        width,
        height,
        scene.environment.exposure,
        &output_dir.join("realtime-frame-10.png"),
        &output_dir.join("realtime-frame-10.hdr"),
        &scene.scene_name,
        "realtime",
        1,
        mean_ms,
        gpu_scene.bvh_node_count,
        scene.triangles.len(),
        scene.analytic_prims.len(),
    )?;

    // 3. Measure temporal stability across 5 smooth camera pan frames
    let mut pan_frames = Vec::with_capacity(5);
    let mut pan_scene = scene.clone();
    for f in 0..5u32 {
        pan_scene.camera.origin[0] = scene.camera.origin[0] + (f as f32) * 0.015;
        let _ = rt.render_frame(device, queue, &pan_scene, &gpu_scene, 20 + f, f == 0)?;
        pan_frames.push(rt.readback_output_linear(device, queue)?);
    }
    let temporal_flicker = compute_temporal_flicker(&pan_frames, scene.environment.exposure);

    let report = RealtimeBenchmarkMetrics {
        scene_name: scene.scene_name,
        width,
        height,
        target_budget_ms: 16.67,
        frame_times_ms,
        mean_frame_ms: mean_ms,
        median_frame_ms: median_ms,
        p95_frame_ms: p95_ms,
        fps_estimate: 1000.0 / mean_ms.max(0.01),
        meets_60fps_budget: median_ms <= 16.67,
        reference_samples: ref_samples,
        rms_vs_reference: rms,
        psnr_db_vs_reference: psnr,
        temporal_flicker,
    };

    let metrics_path = output_dir.join("realtime-metrics.json");
    std::fs::write(&metrics_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "benchmark-realtime {}x{} | median={:.2} ms ({:.1} FPS) | RMS={:.4} | PSNR={:.2} dB | flicker={:.5} -> {}",
        width,
        height,
        median_ms,
        report.fps_estimate,
        rms,
        psnr,
        temporal_flicker,
        metrics_path.display()
    );
    Ok(())
}
