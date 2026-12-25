use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use std::collections::HashMap;
use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb32FImage, Rgba};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;

use crate::bvh::{Aabb, BvhTree, GpuAnalyticPrim, GpuTriangle, PRIM_TYPE_SPHERE};
use crate::camera::{CameraKeyframe, CameraPreset, InteractiveCamera};
use crate::ibl::load_hdr_equirect;
use crate::land_resolver::resolve_asset_path;
use crate::world::WorldManifest;
pub use crate::reference_lab::{
    build_campfire_volume, build_cornell_box_scene, build_preset_scene, ALL_REFERENCE_LAB_SCENES,
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuMaterial {
    /// xyz = base_color, w = roughness
    pub base_color_roughness: [f32; 4],
    /// xyz = emission, w = metallic
    pub emission_metallic: [f32; 4],
    /// x = ior, y = transmission, z = clearcoat, w = subsurface
    pub optics: [f32; 4],
    /// x = moisture, y = porosity, z = thin_translucency, w = anisotropy
    pub environment_state: [f32; 4],
    /// x = double_sided, y = emission_strength, z = specular_tint, w = dispersion_abbe (0 = achromatic, >0 = Abbe V_d)
    pub flags_and_extra: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuEmissiveLight {
    pub p0: [f32; 3],
    pub light_type: u32, // 0 = triangle, 1 = sphere
    pub p1: [f32; 3],
    pub area: f32,
    pub p2: [f32; 3],
    pub material_index: u32,
    pub emission: [f32; 3],
    pub radius: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PathTracerUniforms {
    pub cam_origin_fov: [f32; 4],      // xyz = origin, w = tan(fov_y/2)
    pub cam_forward_aspect: [f32; 4],  // xyz = forward, w = aspect
    pub cam_right_aperture: [f32; 4],  // xyz = right, w = aperture_radius
    pub cam_up_focus: [f32; 4],        // xyz = up, w = focus_distance
    pub viewport_samples: [u32; 4],    // x = width, y = height, z = sample_offset, w = spp_this_dispatch
    pub region_bounds: [u32; 4],       // x = min_x, y = min_y, z = max_x, w = max_y
    pub counts_flags: [u32; 4],        // x = num_lights, y = max_bounces, z = env_flags, w = reset_accum
    pub sky_color_sun_rad: [f32; 4],   // xyz = sky_color, w = cos(sun_angular_radius)
    pub ground_color_clamp: [f32; 4],  // xyz = ground_color, w = firefly_clamp
    pub sun_dir_enabled: [f32; 4],     // xyz = sun_dir, w = sun_enabled (0 or 1)
    pub sun_color_exposure: [f32; 4],  // xyz = sun_color, w = exposure
    pub vol_min_majorant: [f32; 4],    // xyz = volume_min, w = majorant (0 = no volume)
    pub vol_max_phase_g: [f32; 4],     // xyz = volume_max, w = phase_g
    pub vol_dims_pad: [u32; 4],        // x = nx, y = ny, z = nz, w = active (0 or 1)
    pub vol_albedo_emit: [f32; 4],     // xyz = scatter_albedo, w = emission_scale
}

const _: () = assert!(std::mem::size_of::<GpuMaterial>() == 80);
const _: () = assert!(std::mem::size_of::<GpuEmissiveLight>() == 64);
const _: () = assert!(std::mem::size_of::<PathTracerUniforms>() == 240);

impl GpuMaterial {
    pub fn matte(r: f32, g: f32, b: f32) -> Self {
        Self { base_color_roughness: [r, g, b, 1.0], emission_metallic: [0.0; 4], optics: [1.5, 0.0, 0.0, 0.0], environment_state: [0.0, 0.35, 0.0, 0.0], flags_and_extra: [0.0, 1.0, 0.0, 0.0] }
    }
    pub fn ideal_lambertian(r: f32, g: f32, b: f32) -> Self {
        Self { base_color_roughness: [r, g, b, 1.0], emission_metallic: [0.0; 4], optics: [1.0, 0.0, 0.0, 0.0], environment_state: [0.0; 4], flags_and_extra: [0.0, 1.0, 0.0, 0.0] }
    }
    pub fn metal(r: f32, g: f32, b: f32, roughness: f32) -> Self {
        Self { base_color_roughness: [r, g, b, roughness.clamp(0.02, 1.0)], emission_metallic: [0.0, 0.0, 0.0, 1.0], optics: [1.5, 0.0, 0.0, 0.0], environment_state: [0.0; 4], flags_and_extra: [0.0, 1.0, 0.0, 0.0] }
    }
    pub fn glass(r: f32, g: f32, b: f32, ior: f32, roughness: f32) -> Self {
        Self::glass_dispersive(r, g, b, ior, roughness, 0.0)
    }
    pub fn glass_dispersive(r: f32, g: f32, b: f32, ior: f32, roughness: f32, dispersion_abbe: f32) -> Self {
        Self { base_color_roughness: [r, g, b, roughness.clamp(0.01, 1.0)], emission_metallic: [0.0; 4], optics: [ior.max(1.01), 1.0, 0.0, 0.0], environment_state: [0.0; 4], flags_and_extra: [0.0, 1.0, 0.0, dispersion_abbe.max(0.0)] }
    }
    pub fn emissive(r: f32, g: f32, b: f32) -> Self {
        Self { base_color_roughness: [0.0, 0.0, 0.0, 1.0], emission_metallic: [r, g, b, 0.0], optics: [1.5, 0.0, 0.0, 0.0], environment_state: [0.0; 4], flags_and_extra: [0.0, 1.0, 0.0, 0.0] }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhysicalCamera {
    pub origin: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov_degrees: f32,
    pub aperture: f32,
    pub focus_distance: f32,
}

impl PhysicalCamera {
    pub fn basis(&self) -> (Vec3, Vec3, Vec3, Vec3) {
        let origin = Vec3::from_array(self.origin);
        let target = Vec3::from_array(self.target);
        let up_hint = Vec3::from_array(self.up).normalize_or_zero();
        let up_ref = if up_hint.length_squared() > 0.5 {
            up_hint
        } else {
            Vec3::Y
        };
        let forward = (target - origin).normalize_or_zero();
        let forward = if forward.length_squared() > 0.5 {
            forward
        } else {
            Vec3::NEG_Z
        };
        let right = forward.cross(up_ref).normalize_or_zero();
        let right = if right.length_squared() > 0.5 {
            right
        } else {
            Vec3::X
        };
        let up = right.cross(forward).normalize();
        (origin, forward, right, up)
    }

    pub fn view_projection(&self, width: u32, height: u32) -> Mat4 {
        let (origin, forward, _right, up) = self.basis();
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let view = Mat4::look_at_rh(origin, origin + forward, up);
        let proj = Mat4::perspective_rh(self.fov_degrees.to_radians(), aspect, 0.02, 500.0);
        proj * view
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EnvironmentSettings {
    pub sky_color: [f32; 3],
    pub ground_color: [f32; 3],
    pub sun_direction: [f32; 3],
    pub sun_color: [f32; 3],
    pub sun_angular_radius_deg: f32,
    pub is_uniform_furnace: bool,
    pub exposure: f32,
}

impl Default for EnvironmentSettings {
    fn default() -> Self {
        Self {
            sky_color: [0.42, 0.62, 0.92],
            ground_color: [0.16, 0.14, 0.12],
            sun_direction: [0.45, 0.68, 0.58],
            sun_color: [3.2, 2.8, 2.2],
            sun_angular_radius_deg: 2.0,
            is_uniform_furnace: false,
            exposure: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VolumeGridData {
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub dims: [u32; 3],
    pub majorant: f32,
    pub phase_g: f32,
    pub albedo: [f32; 3],
    pub emission_scale: f32,
    /// Flat (z * ny + y) * nx + x array of [sigma_t, emit_r, emit_g, emit_b]
    pub voxels: Vec<[f32; 4]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneObjectRecord {
    pub identity: u32,
    pub name: String,
    pub kind: String,
    pub material_index: u32,
    pub position: [f32; 3],
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

#[derive(Clone)]
pub struct PhysicalSceneData {
    pub scene_name: String,
    pub camera: PhysicalCamera,
    pub objects: Vec<SceneObjectRecord>,
    pub triangles: Vec<GpuTriangle>,
    pub analytic_prims: Vec<GpuAnalyticPrim>,
    pub materials: Vec<GpuMaterial>,
    pub lights: Vec<GpuEmissiveLight>,
    pub volume: Option<VolumeGridData>,
    pub environment: EnvironmentSettings,
}

impl PhysicalSceneData {
    pub fn rebuild_emissive_lights(&mut self) {
        self.lights.clear();
        for tri in &self.triangles {
            let mat_idx = tri.material_index as usize;
            if mat_idx >= self.materials.len() {
                continue;
            }
            let em = self.materials[mat_idx].emission_metallic;
            let strength = self.materials[mat_idx].flags_and_extra[1].max(0.0);
            let e = [em[0] * strength, em[1] * strength, em[2] * strength];
            if e[0] + e[1] + e[2] > 1e-4 && tri.area > 1e-7 {
                self.lights.push(GpuEmissiveLight {
                    p0: tri.v0,
                    light_type: 0,
                    p1: tri.v1,
                    area: tri.area,
                    p2: tri.v2,
                    material_index: tri.material_index,
                    emission: e,
                    radius: 0.0,
                });
            }
        }
        for prim in &self.analytic_prims {
            if prim.prim_type != PRIM_TYPE_SPHERE {
                continue;
            }
            let mat_idx = prim.material_index as usize;
            if mat_idx >= self.materials.len() {
                continue;
            }
            let em = self.materials[mat_idx].emission_metallic;
            let strength = self.materials[mat_idx].flags_and_extra[1].max(0.0);
            let e = [em[0] * strength, em[1] * strength, em[2] * strength];
            if e[0] + e[1] + e[2] > 1e-4 && prim.r0 > 1e-5 {
                let area = 4.0 * std::f32::consts::PI * prim.r0 * prim.r0;
                self.lights.push(GpuEmissiveLight {
                    p0: prim.p0,
                    light_type: 1,
                    p1: [0.0; 3],
                    area,
                    p2: [0.0; 3],
                    material_index: prim.material_index,
                    emission: e,
                    radius: prim.r0,
                });
            }
        }
    }

    pub fn build_bvh(&self) -> BvhTree {
        BvhTree::build(&self.triangles, &self.analytic_prims)
    }
}

pub struct GpuSceneBuffers {
    pub bvh_nodes_buf: wgpu::Buffer,
    pub prim_refs_buf: wgpu::Buffer,
    pub triangles_buf: wgpu::Buffer,
    pub analytic_prims_buf: wgpu::Buffer,
    pub materials_buf: wgpu::Buffer,
    pub lights_buf: wgpu::Buffer,
    pub volume_voxels_buf: wgpu::Buffer,
    pub bvh_node_count: usize,
    pub num_lights: u32,
}

fn create_storage_buffer_nonempty<T: Pod + Zeroable>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[T],
) -> wgpu::Buffer {
    let fallback = [T::zeroed()];
    let slice = if data.is_empty() { &fallback[..] } else { data };
    let size = (slice.len() * std::mem::size_of::<T>()) as u64;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buf, 0, bytemuck::cast_slice(slice));
    buf
}

impl GpuSceneBuffers {
    pub fn upload(device: &wgpu::Device, queue: &wgpu::Queue, scene: &PhysicalSceneData) -> Self {
        let bvh = scene.build_bvh();
        let bvh_nodes_buf =
            create_storage_buffer_nonempty(device, queue, "pt.bvh_nodes", &bvh.nodes);
        let prim_refs_buf =
            create_storage_buffer_nonempty(device, queue, "pt.prim_refs", &bvh.prim_refs);
        let triangles_buf =
            create_storage_buffer_nonempty(device, queue, "pt.triangles", &scene.triangles);
        let analytic_prims_buf = create_storage_buffer_nonempty(
            device,
            queue,
            "pt.analytic_prims",
            &scene.analytic_prims,
        );
        let materials_buf =
            create_storage_buffer_nonempty(device, queue, "pt.materials", &scene.materials);
        let lights_buf =
            create_storage_buffer_nonempty(device, queue, "pt.emissive_lights", &scene.lights);
        let vol_slice: &[[f32; 4]] = scene
            .volume
            .as_ref()
            .map(|v| v.voxels.as_slice())
            .unwrap_or(&[]);
        let volume_voxels_buf =
            create_storage_buffer_nonempty(device, queue, "pt.volume_voxels", vol_slice);

        Self {
            bvh_nodes_buf,
            prim_refs_buf,
            triangles_buf,
            analytic_prims_buf,
            materials_buf,
            lights_buf,
            volume_voxels_buf,
            bvh_node_count: bvh.nodes.len(),
            num_lights: scene.lights.len() as u32,
        }
    }

    pub fn update_materials(&self, queue: &wgpu::Queue, materials: &[GpuMaterial]) {
        if !materials.is_empty() {
            queue.write_buffer(&self.materials_buf, 0, bytemuck::cast_slice(materials));
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RenderMetrics {
    pub scene_name: String,
    pub mode: String,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub gpu_time_ms: f32,
    pub mean_luminance: f32,
    pub max_luminance: f32,
    pub min_luminance: f32,
    pub max_abs_error_from_one: f32,
    pub nan_or_inf_pixels: u32,
    pub energy_conservation_passed: bool,
    pub bvh_nodes: usize,
    pub triangles: usize,
    pub analytic_prims: usize,
}

const PATH_TRACER_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/reference_path_tracer.wgsl"));
const WORLD_PATH_TRACER_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/world_path_tracer.wgsl"));

pub struct PathTracerEngine {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
}

impl PathTracerEngine {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pt.megakernel_wgsl"),
            source: wgpu::ShaderSource::Wgsl(PATH_TRACER_WGSL.into()),
        });

        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pt.bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_ro(1),
                storage_ro(2),
                storage_ro(3),
                storage_ro(4),
                storage_ro(5),
                storage_ro(6),
                storage_ro(7),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pt.pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pt.compute_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_path_trace"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt.uniforms"),
            size: std::mem::size_of::<PathTracerUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            bind_group_layout,
            pipeline,
            uniform_buffer,
        }
    }

    pub fn create_accum_buffer(&self, device: &wgpu::Device, width: u32, height: u32) -> wgpu::Buffer {
        let size = (width.max(1) as u64) * (height.max(1) as u64) * 16;
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pt.accum_buffer"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_into_accum(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &PhysicalSceneData,
        gpu_scene: &GpuSceneBuffers,
        accum_buffer: &wgpu::Buffer,
        width: u32,
        height: u32,
        samples: u32,
        max_bounces: u32,
        region: [u32; 4],
        reset_region: bool,
    ) -> Result<f32> {
        self.render_into_accum_spectral(
            device,
            queue,
            scene,
            gpu_scene,
            accum_buffer,
            width,
            height,
            samples,
            max_bounces,
            region,
            reset_region,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_into_accum_spectral(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &PhysicalSceneData,
        gpu_scene: &GpuSceneBuffers,
        accum_buffer: &wgpu::Buffer,
        width: u32,
        height: u32,
        samples: u32,
        max_bounces: u32,
        region: [u32; 4],
        reset_region: bool,
        spectral: bool,
    ) -> Result<f32> {
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pt.bind_group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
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
                    resource: gpu_scene.volume_voxels_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: accum_buffer.as_entire_binding(),
                },
            ],
        });

        let (origin, forward, right, up) = scene.camera.basis();
        let tan_half_fov = (scene.camera.fov_degrees.to_radians() * 0.5).tan();
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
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

        let (vol_min, vol_maj, vol_max, vol_g, vol_dims, vol_albedo_emit) =
            if let Some(ref vol) = scene.volume {
                (
                    vol.bounds_min,
                    vol.majorant,
                    vol.bounds_max,
                    vol.phase_g,
                    [vol.dims[0], vol.dims[1], vol.dims[2], 1],
                    [
                        vol.albedo[0],
                        vol.albedo[1],
                        vol.albedo[2],
                        vol.emission_scale,
                    ],
                )
            } else {
                ([0.0; 3], 0.0, [0.0; 3], 0.0, [1, 1, 1, 0], [0.0; 4])
            };

        let rx0 = region[0].min(width);
        let ry0 = region[1].min(height);
        let rx1 = region[2].min(width).max(rx0);
        let ry1 = region[3].min(height).max(ry0);
        let dispatch_w = rx1 - rx0;
        let dispatch_h = ry1 - ry0;
        if dispatch_w == 0 || dispatch_h == 0 {
            return Ok(0.0);
        }

        let start = Instant::now();
        let batch_size = 4u32;
        let mut done = 0u32;
        while done < samples {
            let spp_now = (samples - done).min(batch_size);
            let uniforms = PathTracerUniforms {
                cam_origin_fov: [origin.x, origin.y, origin.z, tan_half_fov],
                cam_forward_aspect: [forward.x, forward.y, forward.z, aspect],
                cam_right_aperture: [right.x, right.y, right.z, scene.camera.aperture],
                cam_up_focus: [up.x, up.y, up.z, scene.camera.focus_distance],
                viewport_samples: [width, height, done, spp_now],
                region_bounds: [rx0, ry0, rx1, ry1],
                counts_flags: [
                    gpu_scene.num_lights,
                    max_bounces,
                    (if scene.environment.is_uniform_furnace { 1 } else { 0 })
                        | (if spectral { 2 } else { 0 }),
                    if reset_region && done == 0 { 1 } else { 0 },
                ],
                sky_color_sun_rad: [
                    scene.environment.sky_color[0],
                    scene.environment.sky_color[1],
                    scene.environment.sky_color[2],
                    scene.environment.sun_angular_radius_deg.to_radians().cos(),
                ],
                ground_color_clamp: [
                    scene.environment.ground_color[0],
                    scene.environment.ground_color[1],
                    scene.environment.ground_color[2],
                    if scene.environment.is_uniform_furnace {
                        0.0
                    } else {
                        24.0
                    },
                ],
                sun_dir_enabled: [sun_dir.x, sun_dir.y, sun_dir.z, sun_enabled],
                sun_color_exposure: [
                    scene.environment.sun_color[0],
                    scene.environment.sun_color[1],
                    scene.environment.sun_color[2],
                    scene.environment.exposure,
                ],
                vol_min_majorant: [vol_min[0], vol_min[1], vol_min[2], vol_maj],
                vol_max_phase_g: [vol_max[0], vol_max[1], vol_max[2], vol_g],
                vol_dims_pad: vol_dims,
                vol_albedo_emit,
            };
            queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pt.dispatch_encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pt.compute_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(dispatch_w.div_ceil(8), dispatch_h.div_ceil(8), 1);
            }
            queue.submit(Some(encoder.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            done += spp_now;
        }

        Ok(start.elapsed().as_secs_f32() * 1000.0)
    }

    pub fn readback_accum_linear(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        accum_buffer: &wgpu::Buffer,
        width: u32,
        height: u32,
    ) -> Result<Vec<[f32; 4]>> {
        readback_vec4_buffer(device, queue, accum_buffer, (width as usize) * (height as usize))
    }
}

pub fn readback_vec4_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src_buffer: &wgpu::Buffer,
    pixel_count: usize,
) -> Result<Vec<[f32; 4]>> {
    let byte_size = (pixel_count * 16) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pt.readback_staging"),
        size: byte_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pt.readback_encoder"),
    });
    encoder.copy_buffer_to_buffer(src_buffer, 0, &staging, 0, byte_size);
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .context("Waiting for GPU HDR readback")?
        .context("Mapping HDR readback buffer")?;

    let data = slice
        .get_mapped_range()
        .map_err(|error| anyhow::anyhow!("Map HDR readback range failed: {error:?}"))?;
    let floats: &[[f32; 4]] = bytemuck::cast_slice(&data);
    let mut out = Vec::with_capacity(pixel_count);
    for px in floats {
        let inv_n = if px[3] > 0.0 { 1.0 / px[3] } else { 1.0 };
        out.push([px[0] * inv_n, px[1] * inv_n, px[2] * inv_n, 1.0]);
    }
    drop(data);
    staging.unmap();
    Ok(out)
}

/// Narkowicz ACEScg filmic curve + exact IEC 61966-2-1 sRGB OETF transfer.
pub fn acescg_tonemap_srgb(rgb: Vec3, exposure: f32) -> [u8; 4] {
    let x = (rgb * exposure).max(Vec3::ZERO);
    let a = 2.51f32;
    let b = 0.03f32;
    let c = 2.43f32;
    let d = 0.59f32;
    let e = 0.14f32;
    let mapped = ((x * (x * a + Vec3::splat(b)))
        / (x * (x * c + Vec3::splat(d)) + Vec3::splat(e)))
    .clamp(Vec3::ZERO, Vec3::ONE);
    let to_srgb = |v: f32| -> u8 {
        let s = if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    };
    [to_srgb(mapped.x), to_srgb(mapped.y), to_srgb(mapped.z), 255]
}

#[allow(clippy::too_many_arguments)]
pub fn save_hdr_and_png(
    hdr_linear: &[[f32; 4]],
    width: u32,
    height: u32,
    exposure: f32,
    png_path: &Path,
    hdr_path: &Path,
    scene_name: &str,
    mode: &str,
    samples: u32,
    gpu_time_ms: f32,
    bvh_nodes: usize,
    triangles: usize,
    analytic_prims: usize,
) -> Result<RenderMetrics> {
    if let Some(parent) = png_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    if let Some(parent) = hdr_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let pixel_count = (width as usize) * (height as usize);
    let mut rgb32f_data = Vec::with_capacity(pixel_count * 3);
    let mut rgba8_data = Vec::with_capacity(pixel_count * 4);

    let mut sum_luma = 0.0f64;
    let mut min_luma = f32::INFINITY;
    let mut max_luma = 0.0f32;
    let mut max_abs_err_one = 0.0f32;
    let mut nan_count = 0u32;

    for px in hdr_linear.iter().take(pixel_count) {
        let r = px[0];
        let g = px[1];
        let b = px[2];
        if !r.is_finite() || !g.is_finite() || !b.is_finite() {
            nan_count += 1;
            rgb32f_data.extend_from_slice(&[0.0, 0.0, 0.0]);
            rgba8_data.extend_from_slice(&[0, 0, 0, 255]);
            continue;
        }
        let r = r.max(0.0);
        let g = g.max(0.0);
        let b = b.max(0.0);
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum_luma += luma as f64;
        min_luma = min_luma.min(luma);
        max_luma = max_luma.max(luma);
        max_abs_err_one = max_abs_err_one.max((luma - 1.0).abs());

        rgb32f_data.extend_from_slice(&[r, g, b]);
        let srgb = acescg_tonemap_srgb(Vec3::new(r, g, b), exposure);
        rgba8_data.extend_from_slice(&srgb);
    }

    // Write scene-linear Radiance RGBE .hdr via image crate's built-in hdr codec
    let hdr_img = Rgb32FImage::from_raw(width, height, rgb32f_data)
        .ok_or_else(|| anyhow::anyhow!("Invalid RGB32F HDR buffer dimensions"))?;
    DynamicImage::ImageRgb32F(hdr_img)
        .save_with_format(hdr_path, ImageFormat::Hdr)
        .with_context(|| format!("Saving Radiance HDR {}", hdr_path.display()))?;

    // Write ACEScg tone-mapped .png
    let png_img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, rgba8_data)
        .ok_or_else(|| anyhow::anyhow!("Invalid RGBA8 PNG buffer dimensions"))?;
    png_img
        .save(png_path)
        .with_context(|| format!("Saving PNG {}", png_path.display()))?;

    let valid = (pixel_count as u32).saturating_sub(nan_count).max(1) as f64;
    let mean_luma = (sum_luma / valid) as f32;
    let energy_ok = (mean_luma - 1.0).abs() < 0.02 && nan_count == 0;

    Ok(RenderMetrics {
        scene_name: scene_name.to_string(),
        mode: mode.to_string(),
        width,
        height,
        samples,
        gpu_time_ms,
        mean_luminance: mean_luma,
        max_luminance: max_luma,
        min_luminance: if min_luma.is_finite() { min_luma } else { 0.0 },
        max_abs_error_from_one: max_abs_err_one,
        nan_or_inf_pixels: nan_count,
        energy_conservation_passed: energy_ok,
        bvh_nodes,
        triangles,
        analytic_prims,
    })
}

// ---------------------------------------------------------------------------
// Universal PhysicalScene JSON Loader (`@tool/graphics/scene/world-scene`)
// ---------------------------------------------------------------------------

#[derive(Deserialize, Default)]
struct JsonVec3Obj {
    #[serde(default)]
    x: f32,
    #[serde(default)]
    y: f32,
    #[serde(default)]
    z: f32,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum JsonVec3 {
    Array([f32; 3]),
    Object(JsonVec3Obj),
}

impl JsonVec3 {
    fn to_array(&self) -> [f32; 3] {
        match self {
            JsonVec3::Array(a) => *a,
            JsonVec3::Object(o) => [o.x, o.y, o.z],
        }
    }
}

#[derive(Deserialize, Default)]
struct JsonCamera {
    #[serde(alias = "position")]
    origin: Option<JsonVec3>,
    #[serde(alias = "look_at", alias = "look-at")]
    target: Option<JsonVec3>,
    up: Option<JsonVec3>,
    #[serde(alias = "fov", alias = "fov-degrees")]
    fov_degrees: Option<f32>,
    #[serde(alias = "focal-length-millimeters")]
    focal_length_millimeters: Option<f32>,
    #[serde(alias = "aperture_radius_meters", alias = "aperture-radius-meters")]
    aperture: Option<f32>,
    #[serde(
        alias = "focus-distance",
        alias = "focus_distance_meters",
        alias = "focus-distance-meters"
    )]
    focus_distance: Option<f32>,
}

#[derive(Deserialize, Default)]
struct JsonMaterial {
    #[serde(alias = "base", alias = "base-color")]
    base_color: Option<[f32; 3]>,
    #[serde(alias = "base-red")]
    base_red: Option<f32>,
    #[serde(alias = "base-green")]
    base_green: Option<f32>,
    #[serde(alias = "base-blue")]
    base_blue: Option<f32>,
    roughness: Option<f32>,
    metallic: Option<f32>,
    #[serde(alias = "index_of_refraction", alias = "index-of-refraction")]
    ior: Option<f32>,
    transmission: Option<f32>,
    emission: Option<[f32; 3]>,
    #[serde(alias = "emission-red")]
    emission_red: Option<f32>,
    #[serde(alias = "emission-green")]
    emission_green: Option<f32>,
    #[serde(alias = "emission-blue")]
    emission_blue: Option<f32>,
    moisture: Option<f32>,
    porosity: Option<f32>,
    #[serde(alias = "thin-translucency")]
    thin_translucency: Option<f32>,
    clearcoat: Option<f32>,
    subsurface: Option<f32>,
    anisotropy: Option<f32>,
    #[serde(alias = "dispersion-abbe", alias = "abbe")]
    dispersion_abbe: Option<f32>,
}

#[derive(Deserialize)]
struct JsonTriangle {
    #[serde(alias = "v0", alias = "vertex-0")]
    vertex_0: JsonVec3,
    #[serde(alias = "v1", alias = "vertex-1")]
    vertex_1: JsonVec3,
    #[serde(alias = "v2", alias = "vertex-2")]
    vertex_2: JsonVec3,
    #[serde(alias = "n0", alias = "normal-0")]
    normal_0: Option<JsonVec3>,
    #[serde(alias = "n1", alias = "normal-1")]
    normal_1: Option<JsonVec3>,
    #[serde(alias = "n2", alias = "normal-2")]
    normal_2: Option<JsonVec3>,
    #[serde(default, alias = "material-index")]
    material_index: u32,
    #[serde(default, alias = "object-identity", alias = "object_id")]
    object_identity: u32,
}

#[derive(Deserialize)]
struct JsonSphere {
    center: JsonVec3,
    radius: f32,
    #[serde(default, alias = "material-index")]
    material_index: u32,
    #[serde(default, alias = "object-identity", alias = "object_id")]
    object_identity: u32,
}

#[derive(Deserialize)]
struct JsonCurveControlPoint {
    position: JsonVec3,
    #[serde(alias = "radius_meters", alias = "radius-meters")]
    radius: Option<f32>,
}

#[derive(Deserialize)]
struct JsonCurveStrand {
    p0: Option<JsonVec3>,
    p1: Option<JsonVec3>,
    r0: Option<f32>,
    r1: Option<f32>,
    points: Option<Vec<JsonVec3>>,
    radii: Option<Vec<f32>>,
    #[serde(alias = "base-radius")]
    base_radius: Option<f32>,
    #[serde(alias = "tip-radius")]
    tip_radius: Option<f32>,
    #[serde(alias = "control-points")]
    control_points: Option<Vec<JsonCurveControlPoint>>,
    #[serde(default, alias = "material-index")]
    material_index: u32,
    #[serde(default, alias = "object-identity", alias = "object_id")]
    object_identity: u32,
}

#[derive(Deserialize, Default)]
struct JsonVolume {
    preset: Option<String>,
    #[serde(
        alias = "bounds-min",
        alias = "bounds_minimum",
        alias = "bounds-minimum"
    )]
    bounds_min: Option<[f32; 3]>,
    #[serde(
        alias = "bounds-max",
        alias = "bounds_maximum",
        alias = "bounds-maximum"
    )]
    bounds_max: Option<[f32; 3]>,
    #[serde(alias = "resolution")]
    dims: Option<[u32; 3]>,
    #[serde(alias = "majorant_extinction", alias = "majorant-extinction")]
    majorant: Option<f32>,
    #[serde(alias = "phase-g", alias = "anisotropy_g", alias = "anisotropy-g")]
    phase_g: Option<f32>,
    albedo: Option<[f32; 3]>,
    #[serde(alias = "emission-scale")]
    emission_scale: Option<f32>,
    voxels: Option<Vec<[f32; 4]>>,
    densities: Option<Vec<f32>>,
    #[serde(alias = "temperatures-kelvin")]
    temperatures_kelvin: Option<Vec<f32>>,
    emissions: Option<Vec<f32>>,
}

#[derive(Deserialize, Default)]
struct JsonEnvironment {
    #[serde(alias = "sky", alias = "sky-color")]
    sky_color: Option<[f32; 3]>,
    #[serde(alias = "sky-red")]
    sky_red: Option<f32>,
    #[serde(alias = "sky-green")]
    sky_green: Option<f32>,
    #[serde(alias = "sky-blue")]
    sky_blue: Option<f32>,
    #[serde(alias = "ground", alias = "ground-color")]
    ground_color: Option<[f32; 3]>,
    #[serde(alias = "ground-red")]
    ground_red: Option<f32>,
    #[serde(alias = "ground-green")]
    ground_green: Option<f32>,
    #[serde(alias = "ground-blue")]
    ground_blue: Option<f32>,
    #[serde(alias = "sun-direction")]
    sun_direction: Option<[f32; 3]>,
    #[serde(alias = "sun-color")]
    sun_color: Option<[f32; 3]>,
    #[serde(alias = "is-uniform-furnace")]
    is_uniform_furnace: Option<bool>,
    exposure: Option<f32>,
}

#[derive(Deserialize, Default)]
struct JsonPhysicalScene {
    #[serde(default, alias = "scene-name", alias = "name")]
    scene_name: String,
    camera: Option<JsonCamera>,
    #[serde(default)]
    cameras: Vec<JsonCamera>,
    #[serde(default)]
    materials: Vec<JsonMaterial>,
    #[serde(default)]
    triangles: Vec<JsonTriangle>,
    #[serde(default)]
    spheres: Vec<JsonSphere>,
    #[serde(default, alias = "curve-strands", alias = "curves")]
    curve_strands: Vec<JsonCurveStrand>,
    #[serde(default, alias = "volume_grids", alias = "volume-grids")]
    volumes: Vec<JsonVolume>,
    environment: Option<JsonEnvironment>,
}

fn blackbody_tint_from_kelvin(kelvin: f32) -> [f32; 3] {
    if kelvin <= 100.0 {
        return [1.0, 1.0, 1.0];
    }
    let t = (kelvin / 3200.0).clamp(0.25, 2.5);
    [1.0, (0.35 * t).clamp(0.12, 1.0), (0.08 * t * t).clamp(0.02, 1.0)]
}

pub fn load_physical_scene_json(path: &Path) -> Result<PhysicalSceneData> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Reading physical scene JSON {}", path.display()))?;
    let parsed: JsonPhysicalScene = serde_json::from_str(&text)
        .with_context(|| format!("Parsing physical scene JSON {}", path.display()))?;

    let mut materials: Vec<GpuMaterial> = parsed
        .materials
        .into_iter()
        .map(|m| {
            let base = m.base_color.unwrap_or([
                m.base_red.unwrap_or(0.75),
                m.base_green.unwrap_or(0.75),
                m.base_blue.unwrap_or(0.75),
            ]);
            let emit = m.emission.unwrap_or([
                m.emission_red.unwrap_or(0.0),
                m.emission_green.unwrap_or(0.0),
                m.emission_blue.unwrap_or(0.0),
            ]);
            GpuMaterial {
                base_color_roughness: [base[0], base[1], base[2], m.roughness.unwrap_or(0.8)],
                emission_metallic: [emit[0], emit[1], emit[2], m.metallic.unwrap_or(0.0)],
                optics: [
                    m.ior.unwrap_or(1.5),
                    m.transmission.unwrap_or(0.0),
                    m.clearcoat.unwrap_or(0.0),
                    m.subsurface.unwrap_or(0.0),
                ],
                environment_state: [
                    m.moisture.unwrap_or(0.0),
                    m.porosity.unwrap_or(0.35),
                    m.thin_translucency.unwrap_or(0.0),
                    m.anisotropy.unwrap_or(0.0),
                ],
                flags_and_extra: [0.0, 1.0, 0.0, m.dispersion_abbe.unwrap_or(0.0).max(0.0)],
            }
        })
        .collect();
    if materials.is_empty() {
        materials.push(GpuMaterial::matte(0.75, 0.75, 0.75));
    }

    let mut triangles = Vec::with_capacity(parsed.triangles.len());
    for t in parsed.triangles {
        let mut tri = GpuTriangle::from_vertices(
            Vec3::from_array(t.vertex_0.to_array()),
            Vec3::from_array(t.vertex_1.to_array()),
            Vec3::from_array(t.vertex_2.to_array()),
            t.material_index.min((materials.len() - 1) as u32),
            t.object_identity,
        );
        if let (Some(n0), Some(n1), Some(n2)) = (t.normal_0, t.normal_1, t.normal_2) {
            tri = tri.with_normals(
                Vec3::from_array(n0.to_array()),
                Vec3::from_array(n1.to_array()),
                Vec3::from_array(n2.to_array()),
            );
        }
        triangles.push(tri);
    }

    let mut analytic_prims = Vec::new();
    let mut objects = Vec::new();
    for (idx, s) in parsed.spheres.into_iter().enumerate() {
        let c = Vec3::from_array(s.center.to_array());
        let mat_idx = s.material_index.min((materials.len() - 1) as u32);
        let oid = if s.object_identity > 0 {
            s.object_identity
        } else {
            (100 + idx) as u32
        };
        let p = GpuAnalyticPrim::sphere(c, s.radius, mat_idx, oid);
        let b = p.bounds();
        analytic_prims.push(p);
        objects.push(SceneObjectRecord {
            identity: oid,
            name: format!("sphere-{oid}"),
            kind: "sphere".to_string(),
            material_index: mat_idx,
            position: c.to_array(),
            bounds_min: b.min.to_array(),
            bounds_max: b.max.to_array(),
        });
    }

    for strand in parsed.curve_strands {
        let mat_idx = strand.material_index.min((materials.len() - 1) as u32);
        let base_r = strand.base_radius.unwrap_or(0.004);
        let tip_r = strand.tip_radius.unwrap_or(base_r * 0.25);
        if let Some(cps) = strand.control_points {
            let seg_count = cps.len().saturating_sub(1);
            for i in 0..seg_count {
                let s0 = (i as f32) / (seg_count.max(1) as f32);
                let s1 = ((i + 1) as f32) / (seg_count.max(1) as f32);
                let r0 = cps[i]
                    .radius
                    .filter(|r| *r > 0.0)
                    .unwrap_or(base_r + (tip_r - base_r) * s0);
                let r1 = cps[i + 1]
                    .radius
                    .filter(|r| *r > 0.0)
                    .unwrap_or(base_r + (tip_r - base_r) * s1);
                analytic_prims.push(GpuAnalyticPrim::curve_segment(
                    Vec3::from_array(cps[i].position.to_array()),
                    r0,
                    Vec3::from_array(cps[i + 1].position.to_array()),
                    r1,
                    mat_idx,
                    strand.object_identity,
                    s0,
                ));
            }
        } else if let (Some(p0), Some(p1)) = (strand.p0, strand.p1) {
            analytic_prims.push(GpuAnalyticPrim::curve_segment(
                Vec3::from_array(p0.to_array()),
                strand.r0.unwrap_or(base_r),
                Vec3::from_array(p1.to_array()),
                strand.r1.unwrap_or(tip_r),
                mat_idx,
                strand.object_identity,
                0.0,
            ));
        } else if let Some(pts) = strand.points {
            let radii = strand.radii.unwrap_or_default();
            for i in 0..pts.len().saturating_sub(1) {
                let r0 = radii.get(i).copied().unwrap_or(base_r);
                let r1 = radii.get(i + 1).copied().unwrap_or(r0 * 0.7);
                let seg_t = (i as f32) / (pts.len().saturating_sub(1).max(1) as f32);
                analytic_prims.push(GpuAnalyticPrim::curve_segment(
                    Vec3::from_array(pts[i].to_array()),
                    r0,
                    Vec3::from_array(pts[i + 1].to_array()),
                    r1,
                    mat_idx,
                    strand.object_identity,
                    seg_t,
                ));
            }
        }
    }

    let volume = parsed.volumes.into_iter().next().and_then(|v| {
        if v.preset.as_deref() == Some("campfire") {
            return Some(build_campfire_volume());
        }
        let dims = v.dims.unwrap_or([16, 16, 16]);
        let expected = (dims[0] * dims[1] * dims[2]) as usize;
        if expected == 0 {
            return None;
        }
        let voxels = if let Some(vox) = v.voxels {
            if vox.len() < expected {
                return None;
            }
            vox
        } else if let Some(dens) = v.densities {
            if dens.is_empty() {
                return None;
            }
            let temps = v.temperatures_kelvin.unwrap_or_default();
            let emits = v.emissions.unwrap_or_default();
            let mut vox = Vec::with_capacity(expected);
            for i in 0..expected {
                let sigma_t = dens.get(i).copied().unwrap_or(0.0).max(0.0);
                let (er, eg, eb) = if emits.len() >= expected * 3 {
                    (
                        emits[i * 3].max(0.0),
                        emits[i * 3 + 1].max(0.0),
                        emits[i * 3 + 2].max(0.0),
                    )
                } else {
                    let e = emits.get(i).copied().unwrap_or(0.0).max(0.0);
                    let tint = blackbody_tint_from_kelvin(temps.get(i).copied().unwrap_or(0.0));
                    (e * tint[0], e * tint[1], e * tint[2])
                };
                vox.push([sigma_t, er, eg, eb]);
            }
            vox
        } else {
            return None;
        };
        let max_sigma = voxels
            .iter()
            .fold(0.1f32, |acc, v_item| acc.max(v_item[0]));
        Some(VolumeGridData {
            bounds_min: v.bounds_min.unwrap_or([-1.0, 0.0, -1.0]),
            bounds_max: v.bounds_max.unwrap_or([1.0, 2.0, 1.0]),
            dims,
            majorant: v.majorant.unwrap_or(max_sigma * 1.05).max(0.1),
            phase_g: v.phase_g.unwrap_or(0.2),
            albedo: v.albedo.unwrap_or([0.65, 0.65, 0.65]),
            emission_scale: v.emission_scale.unwrap_or(1.0),
            voxels,
        })
    });

    let env_json = parsed.environment.unwrap_or_default();
    let default_env = EnvironmentSettings::default();
    let sky_color = env_json.sky_color.unwrap_or([
        env_json.sky_red.unwrap_or(default_env.sky_color[0]),
        env_json.sky_green.unwrap_or(default_env.sky_color[1]),
        env_json.sky_blue.unwrap_or(default_env.sky_color[2]),
    ]);
    let sky_is_dark = (sky_color[0] + sky_color[1] + sky_color[2]) < 1e-3;
    let environment = EnvironmentSettings {
        sky_color,
        ground_color: env_json.ground_color.unwrap_or([
            env_json.ground_red.unwrap_or(default_env.ground_color[0]),
            env_json.ground_green.unwrap_or(default_env.ground_color[1]),
            env_json.ground_blue.unwrap_or(default_env.ground_color[2]),
        ]),
        sun_direction: env_json.sun_direction.unwrap_or(default_env.sun_direction),
        sun_color: env_json.sun_color.unwrap_or(if sky_is_dark {
            [0.0, 0.0, 0.0]
        } else {
            default_env.sun_color
        }),
        sun_angular_radius_deg: 2.0,
        is_uniform_furnace: env_json.is_uniform_furnace.unwrap_or(false),
        exposure: env_json.exposure.unwrap_or(1.0),
    };

    let cam_json = parsed
        .camera
        .or_else(|| parsed.cameras.into_iter().next())
        .unwrap_or_default();
    let fov_degrees = cam_json.fov_degrees.unwrap_or_else(|| {
        if let Some(focal_mm) = cam_json.focal_length_millimeters {
            if focal_mm > 0.1 {
                return (2.0 * (12.0f32 / focal_mm).atan().to_degrees()).clamp(5.0, 140.0);
            }
        }
        40.0
    });
    let camera = PhysicalCamera {
        origin: cam_json
            .origin
            .map(|v| v.to_array())
            .unwrap_or([0.0, 1.2, 3.6]),
        target: cam_json
            .target
            .map(|v| v.to_array())
            .unwrap_or([0.0, 0.8, 0.0]),
        up: cam_json.up.map(|v| v.to_array()).unwrap_or([0.0, 1.0, 0.0]),
        fov_degrees,
        aperture: cam_json.aperture.unwrap_or(0.0),
        focus_distance: cam_json.focus_distance.unwrap_or(3.6),
    };

    let scene_name = if parsed.scene_name.is_empty() {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("physical-scene")
            .to_string()
    } else {
        parsed.scene_name
    };

    let mut scene = PhysicalSceneData {
        scene_name,
        camera,
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume,
        environment,
    };
    scene.rebuild_emissive_lights();
    Ok(scene)
}

// ---------------------------------------------------------------------------
// Built-in Automated 20-Scene Visual Lab (`--reference-lab`) & `--render-scene`
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct LabSummaryReport {
    width: u32,
    height: u32,
    samples: u32,
    spectral: bool,
    bvh_cpu_verification_matched: usize,
    bvh_cpu_verification_mismatched: usize,
    white_furnace_energy_passed: bool,
    scenes: Vec<RenderMetrics>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_reference_lab(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    output_dir: &Path,
    width: u32,
    height: u32,
    samples: u32,
    scene_filter: Option<&[String]>,
    spectral: bool,
) -> Result<()> {
    std::fs::create_dir_all(output_dir)?;
    let engine = PathTracerEngine::new(device);
    let accum_buf = engine.create_accum_buffer(device, width, height);

    let selected_names: Vec<String> = match scene_filter {
        Some(list) if !list.is_empty() => list.to_vec(),
        _ => ALL_REFERENCE_LAB_SCENES
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
    };

    // Deterministic CPU BVH oracle sanity check on Cornell Box before GPU lab
    let cornell_check = build_cornell_box_scene();
    let cornell_bvh = cornell_check.build_bvh();
    let test_rays: Vec<(Vec3, Vec3)> = (0..64)
        .map(|i| {
            let fx = ((i % 8) as f32 / 7.0) * 1.4 - 0.7;
            let fy = ((i / 8) as f32 / 7.0) * 1.4 - 0.7;
            (Vec3::new(0.0, 1.0, 3.0), Vec3::new(fx, fy, -1.8).normalize())
        })
        .collect();
    let (bvh_matched, bvh_mismatched) = crate::bvh::verify_bvh_against_bruteforce(
        &cornell_bvh,
        &cornell_check.triangles,
        &cornell_check.analytic_prims,
        &test_rays,
    );

    let mut results = Vec::new();
    let mut white_furnace_passed = false;
    let mode_label = if spectral {
        "reference-spectral"
    } else {
        "reference"
    };

    for slug in &selected_names {
        let scene = build_preset_scene(slug)?;
        let max_bounces = crate::reference_lab::recommended_max_bounces(&scene.scene_name);
        let gpu_scene = GpuSceneBuffers::upload(device, queue, &scene);
        let gpu_ms = engine.render_into_accum_spectral(
            device,
            queue,
            &scene,
            &gpu_scene,
            &accum_buf,
            width,
            height,
            samples,
            max_bounces,
            [0, 0, width, height],
            true,
            spectral,
        )?;
        let hdr_linear = engine.readback_accum_linear(device, queue, &accum_buf, width, height)?;

        let png_path = output_dir.join(format!("{}.png", scene.scene_name));
        let hdr_path = output_dir.join(format!("{}.hdr", scene.scene_name));
        let metrics = save_hdr_and_png(
            &hdr_linear,
            width,
            height,
            scene.environment.exposure,
            &png_path,
            &hdr_path,
            &scene.scene_name,
            mode_label,
            samples,
            gpu_ms,
            gpu_scene.bvh_node_count,
            scene.triangles.len(),
            scene.analytic_prims.len(),
        )?;

        if scene.scene_name == "white-furnace" {
            white_furnace_passed = metrics.energy_conservation_passed;
        }
        println!(
            "reference-lab {:22} | {:7.1} ms | mean_luma={:.4} | max_err_1={:.4} | nan={} | -> {}",
            scene.scene_name,
            metrics.gpu_time_ms,
            metrics.mean_luminance,
            metrics.max_abs_error_from_one,
            metrics.nan_or_inf_pixels,
            png_path.display()
        );
        results.push(metrics);
    }

    let report = LabSummaryReport {
        width,
        height,
        samples,
        spectral,
        bvh_cpu_verification_matched: bvh_matched,
        bvh_cpu_verification_mismatched: bvh_mismatched,
        white_furnace_energy_passed: white_furnace_passed,
        scenes: results,
    };
    let report_path = output_dir.join("lab-metrics.json");
    std::fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "reference-lab summary written to {} (scenes={}, spectral={}, white_furnace_passed={}, bvh_oracle={}/{})",
        report_path.display(),
        selected_names.len(),
        spectral,
        white_furnace_passed,
        bvh_matched,
        bvh_matched + bvh_mismatched
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn render_scene_file(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene_path: &Path,
    output_png: &Path,
    width: u32,
    height: u32,
    samples: u32,
    mode: &str,
    spectral: bool,
) -> Result<()> {
    let scene = if let Some(preset) = scene_path.to_str().and_then(|s| s.strip_prefix("preset:")) {
        build_preset_scene(preset)?
    } else {
        load_physical_scene_json(scene_path)?
    };

    let hdr_path = output_png.with_extension("hdr");
    let metrics_path = output_png.with_extension("metrics.json");

    if mode == "realtime" {
        let mut rt = crate::hybrid_realtime::HybridRealtimeRenderer::new(device, width, height);
        let gpu_scene = GpuSceneBuffers::upload(device, queue, &scene);
        // Converge 6 temporal frames so SVGF + ReSTIR reach steady state
        let mut last_ms = 0.0;
        for frame_idx in 0..6u32 {
            last_ms = rt.render_frame(device, queue, &scene, &gpu_scene, frame_idx, frame_idx == 0)?;
        }
        let hdr_linear = rt.readback_output_linear(device, queue)?;
        let metrics = save_hdr_and_png(
            &hdr_linear,
            width,
            height,
            scene.environment.exposure,
            output_png,
            &hdr_path,
            &scene.scene_name,
            "realtime",
            1,
            last_ms,
            gpu_scene.bvh_node_count,
            scene.triangles.len(),
            scene.analytic_prims.len(),
        )?;
        std::fs::write(&metrics_path, serde_json::to_string_pretty(&metrics)?)?;
        println!(
            "render-scene [realtime] {} | {:6.2} ms -> {}",
            scene.scene_name,
            last_ms,
            output_png.display()
        );
        return Ok(());
    }

    let effective_samples = if mode == "cinema" {
        samples.max(128)
    } else {
        samples
    };
    let max_bounces = if mode == "cinema" { 12 } else { 10 };
    let effective_spectral = spectral || mode == "spectral";

    let engine = PathTracerEngine::new(device);
    let gpu_scene = GpuSceneBuffers::upload(device, queue, &scene);
    let accum_buf = engine.create_accum_buffer(device, width, height);
    let gpu_ms = engine.render_into_accum_spectral(
        device,
        queue,
        &scene,
        &gpu_scene,
        &accum_buf,
        width,
        height,
        effective_samples,
        max_bounces,
        [0, 0, width, height],
        true,
        effective_spectral,
    )?;
    let hdr_linear = engine.readback_accum_linear(device, queue, &accum_buf, width, height)?;
    let metrics = save_hdr_and_png(
        &hdr_linear,
        width,
        height,
        scene.environment.exposure,
        output_png,
        &hdr_path,
        &scene.scene_name,
        if effective_spectral {
            "reference-spectral"
        } else {
            mode
        },
        effective_samples,
        gpu_ms,
        gpu_scene.bvh_node_count,
        scene.triangles.len(),
        scene.analytic_prims.len(),
    )?;
    std::fs::write(&metrics_path, serde_json::to_string_pretty(&metrics)?)?;
    println!(
        "render-scene [{}] {} ({} spp, spectral={}) | {:7.1} ms -> {}",
        mode,
        scene.scene_name,
        effective_samples,
        effective_spectral,
        gpu_ms,
        output_png.display()
    );
    Ok(())
}

const WPT_TILE_SIZE: u32 = 512;
const WPT_SURF_MESH: u32 = 0;
const WPT_SURF_WATER: u32 = 1;
const WPT_SURF_TERRAIN: u32 = 2;
const WPT_SURF_MASSIF: u32 = 3;
const WPT_SURF_CAMPFIRE_LOGS: u32 = 4;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GpuWorldBvhNode { bounds_min: [f32; 3], left_first: u32, bounds_max: [f32; 3], prim_count: u32 }
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GpuWorldTriangle { v0_u0: [f32; 4], v1_v0: [f32; 4], v2_u1: [f32; 4], n0_v1: [f32; 4], n1_u2: [f32; 4], n2_v2: [f32; 4], tri_info: [u32; 4] }
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GpuWorldInstance { inv_row0: [f32; 4], inv_row1: [f32; 4], inv_row2: [f32; 4], nrm_col0_blas: [f32; 4], nrm_col1_mode: [f32; 4], nrm_col2_obj: [f32; 4], tint_uvscale: [f32; 4] }
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GpuWorldMaterial { base_color_alpha: [f32; 4], pbr_params: [f32; 4], emissive_uv: [f32; 4], tex_layers: [i32; 4] }
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GpuWorldLight { pos_radius: [f32; 4], emission_weight: [f32; 4] }
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GpuWorldUniforms {
    cam_origin_fov: [f32; 4], cam_forward_aspect: [f32; 4], cam_right_aperture: [f32; 4], cam_up_focus: [f32; 4],
    viewport_samples: [u32; 4], counts_flags: [u32; 4], sun_dir_intensity: [f32; 4], sun_color_ibl: [f32; 4],
    fog_color_density: [f32; 4], campfire_pos_rad: [f32; 4], campfire_col_h: [f32; 4], time_exposure_fire: [f32; 4],
}

fn wpt_build_bvh_fate(items: &[(u32, Aabb)], nodes: &mut Vec<GpuWorldBvhNode>, prim_indices: &mut Vec<u32>) -> (u32, Aabb) {
    let node_base = nodes.len() as u32;
    if items.is_empty() {
        nodes.push(GpuWorldBvhNode::zeroed());
        return (node_base, Aabb::empty());
    }
    let prim_base = prim_indices.len() as u32;
    let n = items.len();
    let (mut idx, mut x0, mut y0, mut z0, mut x1, mut y1, mut z1) = (
        Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n),
        Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n),
    );
    for (id, bb) in items {
        idx.push(*id as i64);
        x0.push(bb.min.x as f64); y0.push(bb.min.y as f64); z0.push(bb.min.z as f64);
        x1.push(bb.max.x as f64); y1.push(bb.max.y as f64); z1.push(bb.max.z as f64);
    }
    let res = crate::build_sah_world_bvh(&idx, &x0, &y0, &z0, &x1, &y1, &z1);
    for nd in res.nodes.borrow().iter() {
        let lf = if nd.primitive_count > 0 { prim_base + nd.left_first as u32 } else { node_base + nd.left_first as u32 };
        nodes.push(GpuWorldBvhNode {
            bounds_min: [nd.min_x as f32, nd.min_y as f32, nd.min_z as f32], left_first: lf,
            bounds_max: [nd.max_x as f32, nd.max_y as f32, nd.max_z as f32], prim_count: nd.primitive_count as u32,
        });
    }
    prim_indices.extend(res.primitive_indices.iter().map(|&v| v as u32));
    let root = node_base + res.root_node as u32;
    let r = nodes[root as usize];
    (root, Aabb { min: Vec3::from_array(r.bounds_min), max: Vec3::from_array(r.bounds_max) })
}

fn wpt_u8_to_i64(data: &[u8]) -> Vec<i64> { data.iter().map(|&b| b as i64).collect() }
fn wpt_i64_to_u8(data: &[i64]) -> Vec<u8> { data.iter().map(|&v| v.clamp(0, 255) as u8).collect() }

fn wpt_resample_tile(w: u32, h: u32, rgba: &[u8], is_srgb: bool, is_normal: bool) -> Vec<u8> {
    if w == WPT_TILE_SIZE && h == WPT_TILE_SIZE && rgba.len() == (WPT_TILE_SIZE * WPT_TILE_SIZE * 4) as usize {
        return rgba.to_vec();
    }
    let src_i = wpt_u8_to_i64(rgba);
    wpt_i64_to_u8(&crate::resample_rgba_tile(w as i64, h as i64, &src_i, WPT_TILE_SIZE as i64, is_srgb, is_normal))
}

fn wpt_pack_nmr(normal: Option<&[u8]>, mr: Option<&[u8]>, is_rough_only: bool) -> Vec<u8> {
    let n_i = normal.map(wpt_u8_to_i64).unwrap_or_default();
    let m_i = mr.map(wpt_u8_to_i64).unwrap_or_default();
    let out = if is_rough_only {
        crate::pack_normal_roughness_tile(normal.is_some(), &n_i, mr.is_some(), &m_i, WPT_TILE_SIZE as i64)
    } else {
        crate::pack_normal_metallic_roughness_tile(normal.is_some(), &n_i, mr.is_some(), &m_i, WPT_TILE_SIZE as i64)
    };
    wpt_i64_to_u8(&out)
}

fn wpt_gltf_rgba(img: &gltf::image::Data) -> Vec<u8> {
    match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => img.pixels.chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
        gltf::image::Format::R8 => img.pixels.iter().flat_map(|&v| [v, v, v, 255]).collect(),
        gltf::image::Format::R8G8 => img.pixels.chunks_exact(2).flat_map(|c| [c[0], c[1], 0, 255]).collect(),
        _ => vec![255u8; (img.width * img.height * 4) as usize],
    }
}

fn wpt_make_instance(model: Mat4, blas_root: u32, surface_mode: u32, object_id: u32, tint: Vec3) -> GpuWorldInstance {
    let inv = model.inverse();
    let nrm = Mat3::from_mat4(inv.transpose());
    GpuWorldInstance {
        inv_row0: inv.row(0).to_array(), inv_row1: inv.row(1).to_array(), inv_row2: inv.row(2).to_array(),
        nrm_col0_blas: [nrm.x_axis.x, nrm.x_axis.y, nrm.x_axis.z, f32::from_bits(blas_root)],
        nrm_col1_mode: [nrm.y_axis.x, nrm.y_axis.y, nrm.y_axis.z, f32::from_bits(surface_mode)],
        nrm_col2_obj: [nrm.z_axis.x, nrm.z_axis.y, nrm.z_axis.z, f32::from_bits(object_id)],
        tint_uvscale: [tint.x, tint.y, tint.z, 1.0],
    }
}

fn wpt_transform_aabb(aabb: &Aabb, model: Mat4) -> Aabb {
    let mut out = Aabb::empty();
    for sx in [aabb.min.x, aabb.max.x] {
        for sy in [aabb.min.y, aabb.max.y] {
            for sz in [aabb.min.z, aabb.max.z] { out.grow_point(model.transform_point3(Vec3::new(sx, sy, sz))); }
        }
    }
    out.pad_epsilon(1e-3);
    out
}

fn wpt_upload_tex_array(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, format: wgpu::TextureFormat, layers: &[Vec<u8>]) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label), size: wgpu::Extent3d { width: WPT_TILE_SIZE, height: WPT_TILE_SIZE, depth_or_array_layers: layers.len().max(1) as u32 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
    });
    for (i, data) in layers.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z: i as u32 }, aspect: wgpu::TextureAspect::All },
            data, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(WPT_TILE_SIZE * 4), rows_per_image: Some(WPT_TILE_SIZE) },
            wgpu::Extent3d { width: WPT_TILE_SIZE, height: WPT_TILE_SIZE, depth_or_array_layers: 1 },
        );
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    (tex, view)
}

fn wpt_upload_tex_2d(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, format: wgpu::TextureFormat, w: u32, h: u32, bytes: &[u8], bpp: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label), size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytes, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * bpp), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn wpt_push_grid_tris(
    gw: usize, gh: usize, pos: &[Vec3], nrm: &[Vec3], uv: &[Vec2], mat_idx: u32, pad: f32,
    triangles: &mut Vec<GpuWorldTriangle>, items: &mut Vec<(u32, Aabb)>,
) {
    for gz in 0..gh {
        for gx in 0..gw {
            let i0 = gz * (gw + 1) + gx;
            for [a, b, c] in [[i0, i0 + gw + 1, i0 + 1], [i0 + 1, i0 + gw + 1, i0 + gw + 2]] {
                let (v0, v1, v2) = (pos[a], pos[b], pos[c]);
                let (n0, n1, n2) = (nrm[a], nrm[b], nrm[c]);
                let (u0, u1, u2) = (uv[a], uv[b], uv[c]);
                let tid = triangles.len() as u32;
                triangles.push(GpuWorldTriangle {
                    v0_u0: [v0.x, v0.y, v0.z, u0.x], v1_v0: [v1.x, v1.y, v1.z, u0.y], v2_u1: [v2.x, v2.y, v2.z, u1.x],
                    n0_v1: [n0.x, n0.y, n0.z, u1.y], n1_u2: [n1.x, n1.y, n1.z, u2.x], n2_v2: [n2.x, n2.y, n2.z, u2.y],
                    tri_info: [mat_idx, 0, 0, 0],
                });
                let mut bb = Aabb::empty();
                bb.grow_point(v0); bb.grow_point(v1); bb.grow_point(v2); bb.pad_epsilon(pad);
                items.push((tid, bb));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_world_pathtrace_suite(
    device: &wgpu::Device, queue: &wgpu::Queue, manifest: &WorldManifest,
    presets: &[CameraPreset], keyframes: &[CameraKeyframe], output_dir: &Path,
    width: u32, height: u32, samples: u32, video_spec: Option<(u32, f32)>,
) -> Result<()> {
    std::fs::create_dir_all(output_dir)?;
    let t_start = Instant::now();
    let (mut bvh_nodes, mut prim_indices, mut triangles, mut materials) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut albedo_layers = vec![vec![255u8; (WPT_TILE_SIZE * WPT_TILE_SIZE * 4) as usize]];
    let mut normal_mr_layers = vec![wpt_pack_nmr(None, None, false)];

    let mut asset_mesh_blases: Vec<Vec<(u32, Aabb, f32, bool)>> = Vec::with_capacity(manifest.assets.len());
    let mut gltf_cache: HashMap<String, usize> = HashMap::new();
    let mut cached_records: Vec<Vec<(u32, Aabb, f32, bool)>> = Vec::new();
    for spec in &manifest.assets {
        let resolved = resolve_asset_path(&spec.model_path)?;
        let key = format!("{}::{:?}", resolved.display(), spec.mesh_indices);
        if let Some(&prev) = gltf_cache.get(&key) { asset_mesh_blases.push(cached_records[prev].clone()); continue; }
        let is_logs = spec.identifier.contains("campfire") || spec.model_path.contains("campfire_logs");
        let (doc, bufs, imgs) = gltf::import(&resolved).with_context(|| format!("Importing {}", resolved.display()))?;
        let (mut dec_srgb, mut dec_nrm, mut dec_mr) = (HashMap::<usize, i32>::new(), HashMap::<usize, Vec<u8>>::new(), HashMap::<usize, Vec<u8>>::new());
        let mat_base = materials.len() as u32;
        for m in doc.materials() {
            let name = m.name().unwrap_or("unnamed").to_lowercase();
            let pbr = m.pbr_metallic_roughness();
            let is_foliage = ["leaf", "leaves", "fern", "shrub", "foliage", "grass", "twig", "needle", "moss", "flower", "petal", "lupine", "dandelion"].iter().any(|k| name.contains(k));
            let masked = matches!(m.alpha_mode(), gltf::material::AlphaMode::Mask) || (matches!(m.alpha_mode(), gltf::material::AlphaMode::Blend) && is_foliage);
            let cutoff = if masked { m.alpha_cutoff().unwrap_or(0.42).clamp(0.24, 0.55) } else { 0.0 };
            let albedo_layer = pbr.base_color_texture().map(|t| {
                let idx = t.texture().source().index();
                *dec_srgb.entry(idx).or_insert_with(|| {
                    let tile = wpt_resample_tile(imgs[idx].width, imgs[idx].height, &wpt_gltf_rgba(&imgs[idx]), true, false);
                    let l = albedo_layers.len() as i32; albedo_layers.push(tile); l
                })
            }).unwrap_or(0);
            let n_idx = m.normal_texture().map(|t| t.texture().source().index());
            let mr_idx = pbr.metallic_roughness_texture().map(|t| t.texture().source().index());
            let nmr_layer = if n_idx.is_some() || mr_idx.is_some() {
                let nt = n_idx.map(|i| dec_nrm.entry(i).or_insert_with(|| wpt_resample_tile(imgs[i].width, imgs[i].height, &wpt_gltf_rgba(&imgs[i]), false, true)).clone());
                let mt = mr_idx.map(|i| dec_mr.entry(i).or_insert_with(|| wpt_resample_tile(imgs[i].width, imgs[i].height, &wpt_gltf_rgba(&imgs[i]), false, false)).clone());
                let l = normal_mr_layers.len() as i32; normal_mr_layers.push(wpt_pack_nmr(nt.as_deref(), mt.as_deref(), false)); l
            } else { 0 };
            let flags = (masked as i32) | ((is_foliage as i32) << 1) | (((m.double_sided() || is_foliage) as i32) << 2) | ((is_logs as i32) << 3);
            let bc = pbr.base_color_factor(); let em = m.emissive_factor();
            let uv_s = pbr.base_color_texture().and_then(|t| t.texture_transform()).map(|x| x.scale()[0]).unwrap_or(1.0);
            materials.push(GpuWorldMaterial {
                base_color_alpha: [bc[0], bc[1], bc[2], cutoff],
                pbr_params: [pbr.metallic_factor(), pbr.roughness_factor(), m.normal_texture().map(|n| n.scale()).unwrap_or(1.0), if is_foliage { 0.36 } else { 0.0 }],
                emissive_uv: [em[0], em[1], em[2], uv_s],
                tex_layers: [albedo_layer, nmr_layer, flags, if is_logs { WPT_SURF_CAMPFIRE_LOGS as i32 } else { WPT_SURF_MESH as i32 }],
            });
        }
        if materials.len() as u32 == mat_base {
            materials.push(GpuWorldMaterial { base_color_alpha: [0.65, 0.65, 0.65, 0.0], pbr_params: [0.0, 0.75, 1.0, 0.0], emissive_uv: [0.0, 0.0, 0.0, 1.0], tex_layers: [0, 0, 0, 0] });
        }
        let mut recs = Vec::new();
        for (mi, mesh) in doc.meshes().enumerate() {
            if !spec.mesh_indices.is_empty() && !spec.mesh_indices.contains(&mi) { continue; }
            let mut items = Vec::new(); let mut min_y = f32::INFINITY; let mut has_foliage = false;
            for prim in mesh.primitives() {
                let rd = prim.reader(|b| Some(&bufs[b.index()]));
                let Some(pos_it) = rd.read_positions() else { continue; };
                let pos: Vec<[f32; 3]> = pos_it.collect();
                let nrm: Vec<[f32; 3]> = rd.read_normals().map(|i| i.collect()).unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; pos.len()]);
                let uvs: Vec<[f32; 2]> = rd.read_tex_coords(0).map(|t| t.into_f32().collect()).unwrap_or_else(|| vec![[0.0, 0.0]; pos.len()]);
                let inds: Vec<u32> = rd.read_indices().map(|i| i.into_u32().collect()).unwrap_or_else(|| (0..pos.len() as u32).collect());
                let gmat = mat_base + prim.material().index().unwrap_or(0) as u32;
                let sflags = materials[gmat as usize].tex_layers[2] as u32;
                if (sflags & 2) != 0 { has_foliage = true; }
                for p in &pos { min_y = min_y.min(p[1]); }
                for tri in inds.chunks_exact(3) {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 >= pos.len() || i1 >= pos.len() || i2 >= pos.len() { continue; }
                    let (v0, v1, v2) = (Vec3::from(pos[i0]), Vec3::from(pos[i1]), Vec3::from(pos[i2]));
                    if (v1 - v0).cross(v2 - v0).length_squared() < 1e-14 { continue; }
                    let (n0, n1, n2) = (Vec3::from(nrm[i0]).normalize_or_zero(), Vec3::from(nrm[i1]).normalize_or_zero(), Vec3::from(nrm[i2]).normalize_or_zero());
                    let tid = triangles.len() as u32;
                    triangles.push(GpuWorldTriangle {
                        v0_u0: [v0.x, v0.y, v0.z, uvs[i0][0]], v1_v0: [v1.x, v1.y, v1.z, uvs[i0][1]], v2_u1: [v2.x, v2.y, v2.z, uvs[i1][0]],
                        n0_v1: [n0.x, n0.y, n0.z, uvs[i1][1]], n1_u2: [n1.x, n1.y, n1.z, uvs[i2][0]], n2_v2: [n2.x, n2.y, n2.z, uvs[i2][1]],
                        tri_info: [gmat, sflags, 0, 0],
                    });
                    let mut bb = Aabb::empty(); bb.grow_point(v0); bb.grow_point(v1); bb.grow_point(v2); bb.pad_epsilon(1e-4);
                    items.push((tid, bb));
                }
            }
            let (root, bounds) = wpt_build_bvh_fate(&items, &mut bvh_nodes, &mut prim_indices);
            recs.push((root, bounds, if min_y.is_finite() { min_y } else { 0.0 }, has_foliage));
        }
        gltf_cache.insert(key, cached_records.len()); cached_records.push(recs.clone()); asset_mesh_blases.push(recs);
    }

    // Terrain BLAS
    let (terrain_root, terrain_bounds) = {
        let tr = &manifest.terrain; let res = tr.grid_resolution.clamp(64, 320); let pbr = resolve_asset_path(&tr.pbr_directory)?;
        let stem = pbr.file_name().and_then(|s| s.to_str()).unwrap_or("forest_ground_04");
        let disp = image::open(pbr.join(format!("{stem}_disp_2k.png"))).ok().map(|i| i.to_luma8());
        let diff_l = image::open(pbr.join(format!("{stem}_diff_2k.jpg"))).ok().map(|img| {
            let r = img.to_rgba8(); let t = wpt_resample_tile(r.width(), r.height(), r.as_raw(), true, false);
            let l = albedo_layers.len() as i32; albedo_layers.push(t); l
        }).unwrap_or(0);
        let nt = image::open(pbr.join(format!("{stem}_nor_gl_2k.jpg"))).ok().map(|i| { let r = i.to_rgba8(); wpt_resample_tile(r.width(), r.height(), r.as_raw(), false, true) });
        let rt = image::open(pbr.join(format!("{stem}_rough_2k.jpg"))).ok().map(|i| { let r = i.to_rgba8(); wpt_resample_tile(r.width(), r.height(), r.as_raw(), false, false) });
        let nmr_l = if nt.is_some() || rt.is_some() { let l = normal_mr_layers.len() as i32; normal_mr_layers.push(wpt_pack_nmr(nt.as_deref(), rt.as_deref(), true)); l } else { 0 };
        let tmat = materials.len() as u32;
        materials.push(GpuWorldMaterial { base_color_alpha: [tr.base_tint[0], tr.base_tint[1], tr.base_tint[2], 0.0], pbr_params: [0.0, tr.roughness_scale, tr.normal_scale, 0.0], emissive_uv: [0.0, 0.0, 0.0, 1.0], tex_layers: [diff_l, nmr_l, 0, WPT_SURF_TERRAIN as i32] });
        let (mut pg, mut ng, mut ug) = (Vec::new(), Vec::new(), Vec::new());
        for gz in 0..=res {
            for gx in 0..=res {
                let (u, v) = (gx as f32 / res as f32, gz as f32 / res as f32);
                let (x, z) = ((u * 2.0 - 1.0) * tr.half_extent, (v * 2.0 - 1.0) * tr.half_extent);
                let mut y = manifest.terrain_height(x, z);
                if let Some(ref d) = disp {
                    let px = (((u * tr.uv_repeat).fract() * d.width() as f32) as u32).min(d.width() - 1);
                    let py = (((v * tr.uv_repeat).fract() * d.height() as f32) as u32).min(d.height() - 1);
                    y += (d.get_pixel(px, py)[0] as f32 / 255.0 - 0.5) * 0.055 * (1.0 - 0.5 * manifest.creek_wetness(x, z));
                }
                let hx = manifest.terrain_height(x + 0.22, z) - manifest.terrain_height(x - 0.22, z);
                let hz = manifest.terrain_height(x, z + 0.22) - manifest.terrain_height(x, z - 0.22);
                pg.push(Vec3::new(x, y, z)); ng.push(Vec3::new(-hx, 0.44, -hz).normalize()); ug.push(Vec2::new(u * tr.uv_repeat, v * tr.uv_repeat));
            }
        }
        let mut items = Vec::with_capacity((res * res * 2) as usize);
        wpt_push_grid_tris(res as usize, res as usize, &pg, &ng, &ug, tmat, 1e-3, &mut triangles, &mut items);
        wpt_build_bvh_fate(&items, &mut bvh_nodes, &mut prim_indices)
    };

    // Creek Water BLAS
    let water_blas = if manifest.hydrology.active {
        let hy = &manifest.hydrology; let (sz, sx) = (220usize, 12usize); let hw = hy.half_width * 0.96;
        let wmat = materials.len() as u32;
        materials.push(GpuWorldMaterial { base_color_alpha: [0.85, 0.95, 1.0, 0.0], pbr_params: [0.0, 0.03, 1.0, 0.0], emissive_uv: [0.0, 0.0, 0.0, 1.0], tex_layers: [0, 0, 4, WPT_SURF_WATER as i32] });
        let (mut pg, mut ng, mut ug) = (Vec::new(), Vec::new(), Vec::new());
        for iz in 0..=sz {
            let vz = iz as f32 / sz as f32; let z = hy.z_minimum + (hy.z_maximum - hy.z_minimum) * vz; let cx = manifest.creek_center_x(z);
            let wy = 0.5 * (manifest.terrain_height(cx - hy.half_width * 1.4, z) + manifest.terrain_height(cx + hy.half_width * 1.4, z)) - hy.water_surface_drop;
            for ix in 0..=sx { let ux = ix as f32 / sx as f32; pg.push(Vec3::new(cx + (ux * 2.0 - 1.0) * hw, wy, z)); ng.push(Vec3::Y); ug.push(Vec2::new(ux, vz)); }
        }
        let mut items = Vec::with_capacity(sz * sx * 2);
        wpt_push_grid_tris(sx, sz, &pg, &ng, &ug, wmat, 1e-3, &mut triangles, &mut items);
        Some(wpt_build_bvh_fate(&items, &mut bvh_nodes, &mut prim_indices))
    } else { None };

    // Mount Shasta DEM Massif BLAS + 2K Ortho & LiDAR Normal
    let (massif_blas, _mo_tex, mo_view, _mn_tex, mn_view) = if manifest.massif.enabled {
        let mf = &manifest.massif; let bytes = std::fs::read(resolve_asset_path(&mf.dem_path)?)?;
        let w = u32::from_le_bytes(bytes[0..4].try_into()?) as usize; let h = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
        let grid: Vec<f64> = (0..w * h).map(|i| f32::from_le_bytes(bytes[16 + i * 4..20 + i * 4].try_into().unwrap()) as f64).collect();
        let step = if w >= 512 { 2i64 } else { 1i64 };
        let massif = crate::build_shasta_massif_mesh(&grid, w as i64, h as i64, step, mf.center_x as f64, mf.center_z as f64, mf.span_x as f64, mf.span_z as f64, mf.base_y as f64, mf.peak_relief as f64);
        let (pr, nr, ur, ir) = (&massif.positions, &massif.normals, &massif.uvs, &massif.indices);
        let mmat = materials.len() as u32;
        materials.push(GpuWorldMaterial { base_color_alpha: [1.0, 1.0, 1.0, 0.0], pbr_params: [0.0, 0.90, 0.95, 0.0], emissive_uv: [0.0, 0.0, 0.0, 1.0], tex_layers: [0, 0, 0, WPT_SURF_MASSIF as i32] });
        let mut items = Vec::with_capacity(ir.len() / 3);
        for tri in ir.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (v0, v1, v2) = (Vec3::new(pr[a*3] as f32, pr[a*3+1] as f32, pr[a*3+2] as f32), Vec3::new(pr[b*3] as f32, pr[b*3+1] as f32, pr[b*3+2] as f32), Vec3::new(pr[c*3] as f32, pr[c*3+1] as f32, pr[c*3+2] as f32));
            let tid = triangles.len() as u32;
            triangles.push(GpuWorldTriangle {
                v0_u0: [v0.x, v0.y, v0.z, ur[a*2] as f32], v1_v0: [v1.x, v1.y, v1.z, ur[a*2+1] as f32], v2_u1: [v2.x, v2.y, v2.z, ur[b*2] as f32],
                n0_v1: [nr[a*3] as f32, nr[a*3+1] as f32, nr[a*3+2] as f32, ur[b*2+1] as f32], n1_u2: [nr[b*3] as f32, nr[b*3+1] as f32, nr[b*3+2] as f32, ur[c*2] as f32], n2_v2: [nr[c*3] as f32, nr[c*3+1] as f32, nr[c*3+2] as f32, ur[c*2+1] as f32],
                tri_info: [mmat, 0, 0, 0],
            });
            let mut bb = Aabb::empty(); bb.grow_point(v0); bb.grow_point(v1); bb.grow_point(v2); bb.pad_epsilon(1e-2);
            items.push((tid, bb));
        }
        let blas = wpt_build_bvh_fate(&items, &mut bvh_nodes, &mut prim_indices);
        let (ot, ov) = if !mf.ortho_path.is_empty() { let i = image::open(resolve_asset_path(&mf.ortho_path)?)?.to_rgba8(); wpt_upload_tex_2d(device, queue, "wpt.mo", wgpu::TextureFormat::Rgba8UnormSrgb, i.width(), i.height(), i.as_raw(), 4) } else { wpt_upload_tex_2d(device, queue, "wpt.mo", wgpu::TextureFormat::Rgba8UnormSrgb, 1, 1, &[255; 4], 4) };
        let (nt, nv) = if !mf.normal_path.is_empty() { let i = image::open(resolve_asset_path(&mf.normal_path)?)?.to_rgba8(); wpt_upload_tex_2d(device, queue, "wpt.mn", wgpu::TextureFormat::Rgba8Unorm, i.width(), i.height(), i.as_raw(), 4) } else { wpt_upload_tex_2d(device, queue, "wpt.mn", wgpu::TextureFormat::Rgba8Unorm, 1, 1, &[128, 128, 255, 255], 4) };
        (Some(blas), ot, ov, nt, nv)
    } else {
        let (ot, ov) = wpt_upload_tex_2d(device, queue, "wpt.mo", wgpu::TextureFormat::Rgba8UnormSrgb, 1, 1, &[255; 4], 4);
        let (nt, nv) = wpt_upload_tex_2d(device, queue, "wpt.mn", wgpu::TextureFormat::Rgba8Unorm, 1, 1, &[128, 128, 255, 255], 4);
        (None, ot, ov, nt, nv)
    };

    // Instances + TLAS via pure-Fate SAH BVH
    let (mut instances, mut tlas_items) = (Vec::with_capacity(manifest.placements.len() + 4), Vec::with_capacity(manifest.placements.len() + 4));
    let mut push_inst = |m: Mat4, root: u32, mode: u32, oid: u32, tint: Vec3, wb: Aabb| {
        let id = instances.len() as u32; instances.push(wpt_make_instance(m, root, mode, oid, tint)); tlas_items.push((id, wb));
    };
    push_inst(Mat4::IDENTITY, terrain_root, WPT_SURF_TERRAIN, 1, Vec3::ONE, terrain_bounds);
    if let Some((r, b)) = water_blas { push_inst(Mat4::IDENTITY, r, WPT_SURF_WATER, 2, Vec3::ONE, b); }
    if let Some((r, b)) = massif_blas { push_inst(Mat4::IDENTITY, r, WPT_SURF_MASSIF, 3, Vec3::ONE, b); }
    for (pi, p) in manifest.placements.iter().enumerate() {
        let Some(ml) = asset_mesh_blases.get(p.asset_index).filter(|l| !l.is_empty()) else { continue; };
        let (root, lbounds, min_y, has_foliage) = ml[p.mesh_index % ml.len()];
        if lbounds.surface_area() <= 0.0 { continue; }
        let sc = Vec3::from(p.scale); let y = manifest.terrain_height(p.x, p.z) - min_y * sc.y - p.sink_offset;
        let rot = Quat::from_rotation_y(p.yaw) * Quat::from_rotation_x(p.tilt_x) * Quat::from_rotation_z(p.tilt_z);
        let model = Mat4::from_scale_rotation_translation(sc, rot, Vec3::new(p.x, y, p.z));
        let mode = if manifest.assets[p.asset_index].identifier.contains("campfire") { WPT_SURF_CAMPFIRE_LOGS } else if has_foliage { 5 } else { WPT_SURF_MESH };
        push_inst(model, root, mode, 100 + pi as u32, Vec3::from(p.tint), wpt_transform_aabb(&lbounds, model));
    }
    let (tlas_root, _) = wpt_build_bvh_fate(&tlas_items, &mut bvh_nodes, &mut prim_indices);

    // 8K HDRI + Pure-Fate Campfire Area Emitters
    let (hdr_w, hdr_h, half_rgba, sun_dir, sun_col, _) = load_hdr_equirect(&resolve_asset_path(&manifest.lighting.hdri_path)?)?;
    let (_sky_t, sky_v) = wpt_upload_tex_2d(device, queue, "wpt.sky", wgpu::TextureFormat::Rgba16Float, hdr_w, hdr_h, bytemuck::cast_slice(&half_rgba), 8);
    let cf = &manifest.campfire;
    let cf_pos = Vec3::new(cf.position[0], manifest.terrain_height(cf.position[0], cf.position[2]) + cf.position[1], cf.position[2]);
    let mut lights: Vec<GpuWorldLight> = crate::build_campfire_area_lights(cf_pos.x as f64, cf_pos.y as f64, cf_pos.z as f64, cf.intensity as f64, cf.enabled)
        .into_iter().map(|e| GpuWorldLight { pos_radius: [e.position_x as f32, e.position_y as f32, e.position_z as f32, e.radius as f32], emission_weight: [e.emission_r as f32, e.emission_g as f32, e.emission_b as f32, e.weight as f32] }).collect();
    let num_lights = lights.len() as u32;
    if lights.is_empty() { lights.push(GpuWorldLight::zeroed()); }

    let bvh_buf = create_storage_buffer_nonempty(device, queue, "wpt.bvh", &bvh_nodes);
    let pidx_buf = create_storage_buffer_nonempty(device, queue, "wpt.pidx", &prim_indices);
    let inst_buf = create_storage_buffer_nonempty(device, queue, "wpt.inst", &instances);
    let tri_buf = create_storage_buffer_nonempty(device, queue, "wpt.tri", &triangles);
    let mat_buf = create_storage_buffer_nonempty(device, queue, "wpt.mat", &materials);
    let lgt_buf = create_storage_buffer_nonempty(device, queue, "wpt.lgt", &lights);
    let (_alb_t, alb_v) = wpt_upload_tex_array(device, queue, "wpt.alb", wgpu::TextureFormat::Rgba8UnormSrgb, &albedo_layers);
    let (_nmr_t, nmr_v) = wpt_upload_tex_array(device, queue, "wpt.nmr", wgpu::TextureFormat::Rgba8Unorm, &normal_mr_layers);
    println!("WorldPathTraceScene ready in {:.2}s: {} tris, {} inst, {} BVH nodes, {} albedo layers, {}x{} HDRI",
        t_start.elapsed().as_secs_f32(), triangles.len(), instances.len(), bvh_nodes.len(), albedo_layers.len(), hdr_w, hdr_h);

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("wpt.wgsl"), source: wgpu::ShaderSource::Wgsl(WORLD_PATH_TRACER_WGSL.into()) });
    let ro_b = |b: u32| wgpu::BindGroupLayoutEntry { binding: b, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None };
    let tx_e = |b: u32, d: wgpu::TextureViewDimension| wgpu::BindGroupLayoutEntry { binding: b, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: d, multisampled: false }, count: None };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wpt.bgl"), entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ro_b(1), ro_b(2), ro_b(3), ro_b(4), ro_b(5), ro_b(6),
            wgpu::BindGroupLayoutEntry { binding: 7, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            tx_e(8, wgpu::TextureViewDimension::D2Array), tx_e(9, wgpu::TextureViewDimension::D2Array), tx_e(10, wgpu::TextureViewDimension::D2), tx_e(11, wgpu::TextureViewDimension::D2), tx_e(12, wgpu::TextureViewDimension::D2),
            wgpu::BindGroupLayoutEntry { binding: 13, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            wgpu::BindGroupLayoutEntry { binding: 14, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("wpt.pl"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("wpt.pipe"), layout: Some(&pl), module: &shader, entry_point: Some("cs_world_path_trace"), compilation_options: Default::default(), cache: None });
    let u_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("wpt.u"), size: std::mem::size_of::<GpuWorldUniforms>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let s_rep = device.create_sampler(&wgpu::SamplerDescriptor { label: Some("wpt.sr"), address_mode_u: wgpu::AddressMode::Repeat, address_mode_v: wgpu::AddressMode::Repeat, mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
    let s_clm = device.create_sampler(&wgpu::SamplerDescriptor { label: Some("wpt.sc"), address_mode_u: wgpu::AddressMode::ClampToEdge, address_mode_v: wgpu::AddressMode::ClampToEdge, mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
    let li = &manifest.lighting;
    let jobs: Vec<(String, Vec3, Vec3, Vec3, Vec3, f32, f32, f32, f32)> = if let Some((fps, secs)) = video_spec {
        let count = ((fps as f32) * secs).round().max(1.0) as i64;
        crate::build_cinema_video_frames(count, fps as f64).into_iter().map(|f| {
            let pos = Vec3::new(f.position_x as f32, f.position_y as f32, f.position_z as f32);
            let fwd = (Vec3::new(f.target_x as f32, f.target_y as f32, f.target_z as f32) - pos).normalize();
            let right = fwd.cross(Vec3::Y).normalize();
            (format!("frame_{:04}.png", f.frame_index), pos, fwd, right, right.cross(fwd).normalize(), f.fov_degrees as f32, f.aperture_radius as f32, f.focus_distance as f32, f.elapsed_seconds as f32)
        }).collect()
    } else {
        crate::build_pathtrace_shots(presets.len() as i64).into_iter().map(|spec| {
            let cam = if spec.uses_preset { InteractiveCamera::from_preset(&presets[spec.preset_index as usize]) } else { InteractiveCamera::evaluate_keyframes(keyframes, spec.timeline_fraction as f32) };
            let (fwd, right) = (cam.forward(), cam.right());
            (spec.file_name, cam.position, fwd, right, right.cross(fwd).normalize(), cam.fov_degrees, 0.0, 4.0, spec.elapsed_seconds as f32)
        }).collect()
    };
    let accum = device.create_buffer(&wgpu::BufferDescriptor { label: Some("wpt.acc"), size: (width as u64) * (height as u64) * 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wpt.bg"), layout: &bgl, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: bvh_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 2, resource: pidx_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 3, resource: inst_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: tri_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 5, resource: mat_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 6, resource: lgt_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 7, resource: accum.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&alb_v) }, wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&nmr_v) }, wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&sky_v) }, wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&mo_view) },
            wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(&mn_view) }, wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::Sampler(&s_rep) }, wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::Sampler(&s_clm) },
        ],
    });
    let mut prev_denoised: Option<Vec<f64>> = None;
    for (frame_ord, (file_name, pos, fwd, right, up, fov_deg, aperture, focus, elapsed_s)) in jobs.into_iter().enumerate() {
        let tan_hf = (fov_deg.to_radians() * 0.5).tan();
        let aspect = (width as f32) / (height.max(1) as f32);
        let phys = crate::step_world_physics(elapsed_s as f64, 1.4, cf.intensity as f64);
        let t0 = Instant::now(); let mut done = 0u32;
        while done < samples {
            let spp_now = (samples - done).min(2);
            let uni = GpuWorldUniforms {
                cam_origin_fov: [pos.x, pos.y, pos.z, tan_hf], cam_forward_aspect: [fwd.x, fwd.y, fwd.z, aspect],
                cam_right_aperture: [right.x, right.y, right.z, aperture], cam_up_focus: [up.x, up.y, up.z, focus],
                viewport_samples: [width, height, done, spp_now], counts_flags: [num_lights, 5, tlas_root, if done == 0 { 1 } else { 0 }],
                sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, li.sun_intensity], sun_color_ibl: [sun_col.x, sun_col.y, sun_col.z, li.ibl_intensity],
                fog_color_density: [li.fog_color[0], li.fog_color[1], li.fog_color[2], li.fog_density],
                campfire_pos_rad: [cf_pos.x, cf_pos.y, cf_pos.z, cf.radius], campfire_col_h: [cf.color[0], cf.color[1], cf.color[2], phys.campfire_flame_height as f32],
                time_exposure_fire: [elapsed_s, li.exposure, if cf.enabled { phys.campfire_emission_scale as f32 } else { 0.0 }, if li.sun_intensity > 2.0 { 1.0 } else { 0.0 }],
            };
            queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&uni));
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("wpt.enc") });
            { let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("wpt.pass"), timestamp_writes: None }); pass.set_pipeline(&pipe); pass.set_bind_group(0, &bg, &[]); pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1); }
            queue.submit(Some(enc.finish())); let _ = device.poll(wgpu::PollType::wait_indefinitely());
            done += spp_now;
        }
        let gpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let linear = readback_vec4_buffer(device, queue, &accum, (width * height) as usize)?;
        let mut rgb_in = Vec::with_capacity(linear.len() * 3);
        for px in &linear { rgb_in.push(px[0] as f64); rgb_in.push(px[1] as f64); rgb_in.push(px[2] as f64); }
        let denoised: Vec<f64> = if video_spec.is_some() {
            if let Some(ref prev) = prev_denoised { crate::denoise_cinema_frame(prev, &rgb_in, width as i64, height as i64, 0.28, 1.6).borrow().clone() }
            else { crate::denoise_hdr_buffer(&rgb_in, width as i64, height as i64) }
        } else { crate::denoise_hdr_buffer(&rgb_in, width as i64, height as i64) };
        if video_spec.is_some() { prev_denoised = Some(denoised.clone()); }
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for c in denoised.chunks_exact(3) { rgba.extend_from_slice(&acescg_tonemap_srgb(Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32), li.exposure)); }
        let out_path = output_dir.join(&file_name);
        ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width, height, rgba).ok_or_else(|| anyhow::anyhow!("Invalid RGBA"))?.save(&out_path)?;
        if video_spec.is_none() || frame_ord == 0 {
            let exr_bytes: Vec<u8> = crate::encode_world_openexr(std::rc::Rc::new(std::cell::RefCell::new(denoised.clone())), width as i64, height as i64).borrow().iter().map(|&b| b as u8).collect();
            let _ = std::fs::write(out_path.with_extension("exr"), &exr_bytes);
        }
        println!("world-pathtrace {:32} {}x{} {:3} spp  {:8.1} ms -> {}", file_name, width, height, samples, gpu_ms, out_path.display());
    }
    Ok(())
}
