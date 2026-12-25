use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb32FImage, Rgba};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;

use crate::bvh::{BvhTree, GpuAnalyticPrim, GpuTriangle, PRIM_TYPE_SPHERE};
pub use crate::reference_lab::{
    build_campfire_volume, build_campfire_wet_granite_scene, build_cornell_box_scene,
    build_pine_needles_leaf_scene, build_preset_scene, build_white_furnace_scene,
    ALL_REFERENCE_LAB_SCENES,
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
        Self {
            base_color_roughness: [r, g, b, 1.0],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.0, 0.35, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        }
    }

    pub fn ideal_lambertian(r: f32, g: f32, b: f32) -> Self {
        Self {
            base_color_roughness: [r, g, b, 1.0],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.0, 0.0, 0.0, 0.0],
            environment_state: [0.0, 0.0, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        }
    }

    pub fn metal(r: f32, g: f32, b: f32, roughness: f32) -> Self {
        Self {
            base_color_roughness: [r, g, b, roughness.clamp(0.02, 1.0)],
            emission_metallic: [0.0, 0.0, 0.0, 1.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.0, 0.0, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        }
    }

    pub fn glass(r: f32, g: f32, b: f32, ior: f32, roughness: f32) -> Self {
        Self::glass_dispersive(r, g, b, ior, roughness, 0.0)
    }

    pub fn glass_dispersive(
        r: f32,
        g: f32,
        b: f32,
        ior: f32,
        roughness: f32,
        dispersion_abbe: f32,
    ) -> Self {
        Self {
            base_color_roughness: [r, g, b, roughness.clamp(0.01, 1.0)],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [ior.max(1.01), 1.0, 0.0, 0.0],
            environment_state: [0.0, 0.0, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, dispersion_abbe.max(0.0)],
        }
    }

    pub fn emissive(r: f32, g: f32, b: f32) -> Self {
        Self {
            base_color_roughness: [0.0, 0.0, 0.0, 1.0],
            emission_metallic: [r, g, b, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.0, 0.0, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        }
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

const PATH_TRACER_WGSL: &str = r#"
struct GpuBvhNode {
    bounds_min: vec3<f32>,
    left_first: u32,
    bounds_max: vec3<f32>,
    prim_count: u32,
}

struct GpuPrimitiveRef {
    prim_type: u32,
    prim_index: u32,
    object_id: u32,
    material_index: u32,
}

struct GpuTriangle {
    v0: vec3<f32>,
    material_index: u32,
    v1: vec3<f32>,
    object_id: u32,
    v2: vec3<f32>,
    area: f32,
    n0: vec3<f32>,
    u0: f32,
    n1: vec3<f32>,
    v0_uv: f32,
    n2: vec3<f32>,
    flags: u32,
}

struct GpuAnalyticPrim {
    p0: vec3<f32>,
    r0: f32,
    p1: vec3<f32>,
    r1: f32,
    material_index: u32,
    object_id: u32,
    prim_type: u32,
    segment_t: f32,
}

struct GpuMaterial {
    base_color_roughness: vec4<f32>,
    emission_metallic: vec4<f32>,
    optics: vec4<f32>,
    environment_state: vec4<f32>,
    flags_and_extra: vec4<f32>,
}

struct GpuEmissiveLight {
    p0: vec3<f32>,
    light_type: u32,
    p1: vec3<f32>,
    area: f32,
    p2: vec3<f32>,
    material_index: u32,
    emission: vec3<f32>,
    radius: f32,
}

struct RenderUniforms {
    cam_origin_fov: vec4<f32>,
    cam_forward_aspect: vec4<f32>,
    cam_right_aperture: vec4<f32>,
    cam_up_focus: vec4<f32>,
    viewport_samples: vec4<u32>,
    region_bounds: vec4<u32>,
    counts_flags: vec4<u32>,
    sky_color_sun_rad: vec4<f32>,
    ground_color_clamp: vec4<f32>,
    sun_dir_enabled: vec4<f32>,
    sun_color_exposure: vec4<f32>,
    vol_min_majorant: vec4<f32>,
    vol_max_phase_g: vec4<f32>,
    vol_dims_pad: vec4<u32>,
    vol_albedo_emit: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<GpuBvhNode>;
@group(0) @binding(2) var<storage, read> prim_refs: array<GpuPrimitiveRef>;
@group(0) @binding(3) var<storage, read> triangles: array<GpuTriangle>;
@group(0) @binding(4) var<storage, read> analytic_prims: array<GpuAnalyticPrim>;
@group(0) @binding(5) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(6) var<storage, read> emissive_lights: array<GpuEmissiveLight>;
@group(0) @binding(7) var<storage, read> volume_voxels: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> accum_buffer: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const TWO_PI: f32 = 6.28318530718;

fn pcg_hash(input: u32) -> u32 {
    var state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_f32(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed) * (1.0 / 4294967296.0);
}

fn halton_radical_inverse(idx_in: u32, base: u32) -> f32 {
    var f = 1.0;
    var r = 0.0;
    var idx = idx_in;
    let inv_b = 1.0 / f32(base);
    for (var i = 0u; i < 12u; i = i + 1u) {
        if (idx == 0u) {
            break;
        }
        f = f * inv_b;
        let q = idx / base;
        let rem = idx - q * base;
        r = r + f * f32(rem);
        idx = q;
    }
    return r;
}

fn make_onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

fn sample_cosine_hemisphere(u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(max(u1, 0.0));
    let phi = TWO_PI * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(0.0, 1.0 - u1));
    return vec3<f32>(x, y, z);
}

fn sample_concentric_disk(u1: f32, u2: f32) -> vec2<f32> {
    let r = sqrt(max(u1, 0.0));
    let phi = TWO_PI * u2;
    return vec2<f32>(r * cos(phi), r * sin(phi));
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

fn fresnel_dielectric(cos_theta_i_in: f32, eta_i_over_t: f32) -> f32 {
    let cos_i = clamp(cos_theta_i_in, 0.0, 1.0);
    let sin2_t = eta_i_over_t * eta_i_over_t * max(0.0, 1.0 - cos_i * cos_i);
    if (sin2_t >= 1.0) {
        return 1.0;
    }
    let cos_t = sqrt(max(0.0, 1.0 - sin2_t));
    let rs = (eta_i_over_t * cos_i - cos_t) / max(eta_i_over_t * cos_i + cos_t, 1e-6);
    let rp = (cos_i - eta_i_over_t * cos_t) / max(cos_i + eta_i_over_t * cos_t, 1e-6);
    return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

fn ggx_d(noh: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = (noh * noh) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

fn ggx_lambda(cos_theta: f32, alpha: f32) -> f32 {
    let ct = max(cos_theta, 1e-4);
    let tan2 = (1.0 - ct * ct) / (ct * ct);
    return 0.5 * (sqrt(1.0 + alpha * alpha * tan2) - 1.0);
}

fn ggx_g1(cos_theta: f32, alpha: f32) -> f32 {
    return 1.0 / (1.0 + ggx_lambda(cos_theta, alpha));
}

fn ggx_g2(nol: f32, nov: f32, alpha: f32) -> f32 {
    return 1.0 / (1.0 + ggx_lambda(nol, alpha) + ggx_lambda(nov, alpha));
}

// Exact 8x8 Height-Correlated Smith GGX single-scattering directional albedo LUT
// pre-integrated directly against Heitz VNDF + G2/G1 with wi.z > 1e-4 horizon cutoff.
var<private> GGX_ESS_LUT: array<f32, 64> = array<f32, 64>(
    0.9942, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
    0.8919, 0.9875, 0.9969, 0.9985, 0.9991, 0.9993, 0.9995, 0.9996,
    0.9499, 0.8990, 0.9506, 0.9738, 0.9836, 0.9883, 0.9909, 0.9924,
    0.9672, 0.8715, 0.8687, 0.8950, 0.9193, 0.9366, 0.9484, 0.9564,
    0.9654, 0.8591, 0.8106, 0.8011, 0.8093, 0.8241, 0.8400, 0.8548,
    0.9551, 0.8235, 0.7469, 0.7052, 0.6836, 0.6747, 0.6738, 0.6778,
    0.9399, 0.7686, 0.6640, 0.5973, 0.5512, 0.5180, 0.4937, 0.4758,
    0.9214, 0.7029, 0.5703, 0.4840, 0.4219, 0.3747, 0.3373, 0.3069
);

fn ggx_directional_albedo(nov: f32, roughness: f32) -> f32 {
    let u_f = clamp(nov, 0.0, 1.0) * 7.0;
    let v_f = clamp(roughness, 0.02, 1.0) * 7.0;
    let i0 = min(u32(floor(u_f)), 6u);
    let j0 = min(u32(floor(v_f)), 6u);
    let tx = u_f - f32(i0);
    let ty = v_f - f32(j0);
    let c00 = GGX_ESS_LUT[j0 * 8u + i0];
    let c10 = GGX_ESS_LUT[j0 * 8u + i0 + 1u];
    let c01 = GGX_ESS_LUT[(j0 + 1u) * 8u + i0];
    let c11 = GGX_ESS_LUT[(j0 + 1u) * 8u + i0 + 1u];
    let c0 = mix(c00, c10, tx);
    let c1 = mix(c01, c11, tx);
    return clamp(mix(c0, c1, ty), 0.25, 1.0);
}

// Cauchy chromatic dispersion from Fraunhofer d-line (587.6 nm) and Abbe number V_d
fn evaluate_cauchy_ior(ior_d: f32, abbe: f32, lambda_nm: f32) -> f32 {
    if (abbe <= 0.0 || lambda_nm <= 1.0) {
        return ior_d;
    }
    let b_coeff = (ior_d - 1.0) * 523467.0 / abbe;
    let inv_l2 = 1.0 / (lambda_nm * lambda_nm);
    let inv_d2 = 1.0 / (587.6 * 587.6);
    return max(1.01, ior_d + b_coeff * (inv_l2 - inv_d2));
}

// Smooth partition-of-unity RGB -> spectral reflectance/radiance basis (exact 1.0 for white)
fn rgb_to_spectrum(rgb: vec3<f32>, lambda_nm: f32) -> f32 {
    let dr = (lambda_nm - 620.0) / 55.0;
    let dg = (lambda_nm - 542.0) / 46.0;
    let db = (lambda_nm - 448.0) / 42.0;
    let wr = exp(-0.5 * dr * dr);
    let wg = exp(-0.5 * dg * dg);
    let wb = exp(-0.5 * db * db);
    let inv_s = 1.0 / max(wr + wg + wb, 1e-6);
    return max(dot(rgb, vec3<f32>(wr, wg, wb) * inv_s), 0.0);
}

fn rgb_to_spectrum4(rgb: vec3<f32>, lambdas: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        rgb_to_spectrum(rgb, lambdas.x),
        rgb_to_spectrum(rgb, lambdas.y),
        rgb_to_spectrum(rgb, lambdas.z),
        rgb_to_spectrum(rgb, lambdas.w)
    );
}

fn asymmetric_gaussian_lobe(wl: f32, center: f32, left_rate: f32, right_rate: f32) -> f32 {
    let delta = wl - center;
    let rate = select(right_rate, left_rate, delta < 0.0);
    let s = delta * rate;
    return exp(-0.5 * s * s);
}

// Wyman-Sloan-Shirley (JCGT 2013) analytic piecewise Gaussian CIE 1931 2-degree CMFs
fn cie_xyz_from_wavelength(wl: f32) -> vec3<f32> {
    let x1 = asymmetric_gaussian_lobe(wl, 599.8, 0.0264, 0.0323);
    let x2 = asymmetric_gaussian_lobe(wl, 442.0, 0.0624, 0.0374);
    let x3 = asymmetric_gaussian_lobe(wl, 501.1, 0.0490, 0.0382);
    let y1 = asymmetric_gaussian_lobe(wl, 568.8, 0.0213, 0.0247);
    let y2 = asymmetric_gaussian_lobe(wl, 530.9, 0.0613, 0.0322);
    let z1 = asymmetric_gaussian_lobe(wl, 437.0, 0.0845, 0.0278);
    let z2 = asymmetric_gaussian_lobe(wl, 459.0, 0.0385, 0.0725);
    let cx = clamp(1.056 * x1 + 0.362 * x2 - 0.065 * x3, 0.0, 4.0);
    let cy = clamp(0.821 * y1 + 0.286 * y2, 0.0, 4.0);
    let cz = clamp(1.217 * z1 + 0.681 * z2, 0.0, 4.0);
    return vec3<f32>(cx, cy, cz);
}

fn spectrum4_to_linear_srgb(spec: vec4<f32>, lambdas: vec4<f32>) -> vec3<f32> {
    let xyz0 = cie_xyz_from_wavelength(lambdas.x) * spec.x;
    let xyz1 = cie_xyz_from_wavelength(lambdas.y) * spec.y;
    let xyz2 = cie_xyz_from_wavelength(lambdas.z) * spec.z;
    let xyz3 = cie_xyz_from_wavelength(lambdas.w) * spec.w;
    // Uniform [380, 780] nm 4-wavelength MC weight (100 / 106.857) + Equal-Energy -> D65 white adaptation
    let xyz_e = (xyz0 + xyz1 + xyz2 + xyz3) * (100.0 / 106.857);
    let xyz = xyz_e * vec3<f32>(0.95047, 1.0, 1.08883);
    let r = 3.2409699419 * xyz.x - 1.5373831776 * xyz.y - 0.4986107603 * xyz.z;
    let g = -0.9692436363 * xyz.x + 1.8759675015 * xyz.y + 0.0415550574 * xyz.z;
    let b = 0.0556300797 * xyz.x - 0.2039769589 * xyz.y + 1.0569715142 * xyz.z;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

// Heitz 2018 exact GGX VNDF half-vector sampling in tangent space
fn sample_ggx_vndf(ve: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    let vh = normalize(vec3<f32>(alpha * ve.x, alpha * ve.y, ve.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    if (lensq > 1e-7) {
        t1 = vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq);
    }
    let t2 = cross(vh, t1);
    let r = sqrt(max(u1, 0.0));
    let phi = TWO_PI * u2;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;
    let nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    return normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
}

struct HitInfo {
    t: f32,
    normal: vec3<f32>,
    geo_normal: vec3<f32>,
    material_index: u32,
    object_id: u32,
    prim_type: u32,
    hit: u32,
}

fn intersect_aabb(ro: vec3<f32>, inv_rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tn = min(t0, t1);
    let tf = max(t0, t1);
    let enter = max(max(tn.x, tn.y), max(tn.z, t_min));
    let exit = min(min(tf.x, tf.y), min(tf.z, t_max));
    if (exit >= enter) {
        return enter;
    }
    return 1e30;
}

fn intersect_scene(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> HitInfo {
    var best: HitInfo;
    best.t = t_max;
    best.normal = vec3<f32>(0.0, 1.0, 0.0);
    best.geo_normal = vec3<f32>(0.0, 1.0, 0.0);
    best.material_index = 0u;
    best.object_id = 0u;
    best.prim_type = 0u;
    best.hit = 0u;

    let inv_rd = vec3<f32>(
        select(1e12, 1.0 / rd.x, abs(rd.x) > 1e-9),
        select(1e12, 1.0 / rd.y, abs(rd.y) > 1e-9),
        select(1e12, 1.0 / rd.z, abs(rd.z) > 1e-9)
    );

    var stack: array<u32, 64>;
    var sp = 0u;
    stack[0] = 0u;
    sp = 1u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node_idx = stack[sp];
        let node = bvh_nodes[node_idx];
        let box_t = intersect_aabb(ro, inv_rd, node.bounds_min, node.bounds_max, t_min, best.t);
        if (box_t >= 1e29) {
            continue;
        }
        if (node.prim_count > 0u) {
            let first = node.left_first;
            let count = node.prim_count;
            for (var i = 0u; i < count; i = i + 1u) {
                let pref = prim_refs[first + i];
                if (pref.prim_type == 0u) {
                    let tri = triangles[pref.prim_index];
                    let e1 = tri.v1 - tri.v0;
                    let e2 = tri.v2 - tri.v0;
                    let pvec = cross(rd, e2);
                    let det = dot(e1, pvec);
                    if (abs(det) > 1e-8) {
                        let inv_det = 1.0 / det;
                        let tvec = ro - tri.v0;
                        let u_b = dot(tvec, pvec) * inv_det;
                        if (u_b >= -1e-5 && u_b <= 1.00001) {
                            let qvec = cross(tvec, e1);
                            let v_b = dot(rd, qvec) * inv_det;
                            if (v_b >= -1e-5 && (u_b + v_b) <= 1.00001) {
                                let t = dot(e2, qvec) * inv_det;
                                if (t >= t_min && t < best.t) {
                                    let w_b = max(0.0, 1.0 - u_b - v_b);
                                    let sn = normalize(tri.n0 * w_b + tri.n1 * max(u_b, 0.0) + tri.n2 * max(v_b, 0.0));
                                    let gn = normalize(cross(e1, e2));
                                    best.t = t;
                                    best.normal = sn;
                                    best.geo_normal = gn;
                                    best.material_index = tri.material_index;
                                    best.object_id = tri.object_id;
                                    best.prim_type = 0u;
                                    best.hit = 1u;
                                }
                            }
                        }
                    }
                } else if (pref.prim_type == 1u) {
                    let sp_p = analytic_prims[pref.prim_index];
                    let oc = ro - sp_p.p0;
                    let b = dot(oc, rd);
                    let c = dot(oc, oc) - sp_p.r0 * sp_p.r0;
                    let disc = b * b - c;
                    if (disc >= 0.0) {
                        let sq = sqrt(disc);
                        var t = -b - sq;
                        if (t < t_min || t >= best.t) {
                            t = -b + sq;
                        }
                        if (t >= t_min && t < best.t) {
                            let p = ro + rd * t;
                            let n = normalize(p - sp_p.p0);
                            best.t = t;
                            best.normal = n;
                            best.geo_normal = n;
                            best.material_index = sp_p.material_index;
                            best.object_id = sp_p.object_id;
                            best.prim_type = 1u;
                            best.hit = 1u;
                        }
                    }
                } else {
                    // Tapered cylindrical curve strand segment
                    let cv = analytic_prims[pref.prim_index];
                    let ba = cv.p1 - cv.p0;
                    let baba = dot(ba, ba);
                    if (baba > 1e-8) {
                        let oa = ro - cv.p0;
                        let bard = dot(ba, rd);
                        let baoa = dot(ba, oa);
                        let rdoa = dot(rd, oa);
                        let oaoa = dot(oa, oa);
                        let r_mid = 0.5 * (cv.r0 + cv.r1);
                        let qa = baba - bard * bard;
                        let qb = baba * rdoa - baoa * bard;
                        let qc = baba * oaoa - baoa * baoa - r_mid * r_mid * baba;
                        let disc = qb * qb - qa * qc;
                        if (disc >= 0.0 && abs(qa) > 1e-8) {
                            let t = (-qb - sqrt(disc)) / qa;
                            if (t >= t_min && t < best.t) {
                                let y = baoa + t * bard;
                                if (y >= 0.0 && y <= baba) {
                                    let s = clamp(y / baba, 0.0, 1.0);
                                    let axis_pt = cv.p0 + ba * s;
                                    let hit_pt = ro + rd * t;
                                    let n = normalize(hit_pt - axis_pt);
                                    best.t = t;
                                    best.normal = n;
                                    best.geo_normal = n;
                                    best.material_index = cv.material_index;
                                    best.object_id = cv.object_id;
                                    best.prim_type = 2u;
                                    best.hit = 1u;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let left = node.left_first;
            let right = left + 1u;
            let tl = intersect_aabb(ro, inv_rd, bvh_nodes[left].bounds_min, bvh_nodes[left].bounds_max, t_min, best.t);
            let tr = intersect_aabb(ro, inv_rd, bvh_nodes[right].bounds_min, bvh_nodes[right].bounds_max, t_min, best.t);
            let hit_l = tl < 1e29;
            let hit_r = tr < 1e29;
            if (hit_l && hit_r) {
                if (sp + 2u <= 64u) {
                    if (tl < tr) {
                        stack[sp] = right;
                        stack[sp + 1u] = left;
                    } else {
                        stack[sp] = left;
                        stack[sp + 1u] = right;
                    }
                    sp = sp + 2u;
                }
            } else if (hit_l) {
                if (sp < 64u) {
                    stack[sp] = left;
                    sp = sp + 1u;
                }
            } else if (hit_r) {
                if (sp < 64u) {
                    stack[sp] = right;
                    sp = sp + 1u;
                }
            }
        }
    }
    return best;
}

fn is_occluded(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    let h = intersect_scene(ro, rd, t_min, t_max);
    return h.hit != 0u;
}

fn sample_volume_voxel(p: vec3<f32>) -> vec4<f32> {
    let vmin = u.vol_min_majorant.xyz;
    let vmax = u.vol_max_phase_g.xyz;
    let rel = (p - vmin) / max(vmax - vmin, vec3<f32>(1e-5));
    if (any(rel < vec3<f32>(0.0)) || any(rel > vec3<f32>(1.0))) {
        return vec4<f32>(0.0);
    }
    let nx = u.vol_dims_pad.x;
    let ny = u.vol_dims_pad.y;
    let nz = u.vol_dims_pad.z;
    let fx = clamp(rel.x * f32(nx) - 0.5, 0.0, f32(nx - 1u));
    let fy = clamp(rel.y * f32(ny) - 0.5, 0.0, f32(ny - 1u));
    let fz = clamp(rel.z * f32(nz) - 0.5, 0.0, f32(nz - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let z0 = u32(floor(fz));
    let x1 = min(x0 + 1u, nx - 1u);
    let y1 = min(y0 + 1u, ny - 1u);
    let z1 = min(z0 + 1u, nz - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let tz = fz - f32(z0);

    let c000 = volume_voxels[(z0 * ny + y0) * nx + x0];
    let c100 = volume_voxels[(z0 * ny + y0) * nx + x1];
    let c010 = volume_voxels[(z0 * ny + y1) * nx + x0];
    let c110 = volume_voxels[(z0 * ny + y1) * nx + x1];
    let c001 = volume_voxels[(z1 * ny + y0) * nx + x0];
    let c101 = volume_voxels[(z1 * ny + y0) * nx + x1];
    let c011 = volume_voxels[(z1 * ny + y1) * nx + x0];
    let c111 = volume_voxels[(z1 * ny + y1) * nx + x1];

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);
    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    return mix(c0, c1, tz);
}

fn volume_transmittance(ro: vec3<f32>, rd: vec3<f32>, t_max: f32, seed: ptr<function, u32>) -> f32 {
    if (u.vol_dims_pad.w == 0u || u.vol_min_majorant.w <= 1e-5) {
        return 1.0;
    }
    let inv_rd = vec3<f32>(
        select(1e12, 1.0 / rd.x, abs(rd.x) > 1e-9),
        select(1e12, 1.0 / rd.y, abs(rd.y) > 1e-9),
        select(1e12, 1.0 / rd.z, abs(rd.z) > 1e-9)
    );
    let t0v = (u.vol_min_majorant.xyz - ro) * inv_rd;
    let t1v = (u.vol_max_phase_g.xyz - ro) * inv_rd;
    let enter = max(max(min(t0v.x, t1v.x), min(t0v.y, t1v.y)), max(min(t0v.z, t1v.z), 0.0));
    let exit = min(min(max(t0v.x, t1v.x), max(t0v.y, t1v.y)), min(max(t0v.z, t1v.z), t_max));
    if (exit <= enter) {
        return 1.0;
    }
    // Ratio tracking for unbiased smooth volumetric shadows
    let majorant = u.vol_min_majorant.w;
    var t = enter;
    var tr = 1.0;
    for (var s = 0u; s < 48u; s = s + 1u) {
        let dt = -log(max(1.0 - rand_f32(seed), 1e-5)) / majorant;
        t = t + dt;
        if (t >= exit) {
            break;
        }
        let v = sample_volume_voxel(ro + rd * t);
        tr = tr * max(0.0, 1.0 - v.x / majorant);
        if (tr < 0.01) {
            return 0.0;
        }
    }
    return tr;
}

fn sample_henyey_greenstein(wo: vec3<f32>, g: f32, u1: f32, u2: f32) -> vec3<f32> {
    var cos_theta = 1.0 - 2.0 * u1;
    if (abs(g) > 1e-3) {
        let sqr_term = (1.0 - g * g) / (1.0 + g - 2.0 * g * u1);
        cos_theta = (1.0 + g * g - sqr_term * sqr_term) / (2.0 * g);
    }
    let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    let phi = TWO_PI * u2;
    let onb = make_onb(wo);
    return normalize(onb * vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta));
}

fn eval_environment(rd: vec3<f32>) -> vec3<f32> {
    if ((u.counts_flags.z & 1u) != 0u) {
        return u.sky_color_sun_rad.xyz;
    }
    let t = clamp(0.5 * (rd.y + 1.0), 0.0, 1.0);
    let horizon = mix(u.ground_color_clamp.xyz, u.sky_color_sun_rad.xyz, smoothstep(0.0, 0.55, t));
    var env = mix(horizon, u.sky_color_sun_rad.xyz * 1.15, smoothstep(0.45, 1.0, t));
    if (u.sun_dir_enabled.w > 0.5) {
        let sun_dir = normalize(u.sun_dir_enabled.xyz);
        let cos_a = dot(rd, sun_dir);
        if (cos_a >= u.sky_color_sun_rad.w) {
            env = env + u.sun_color_exposure.xyz * 25.0;
        } else if (cos_a > 0.0) {
            env = env + u.sun_color_exposure.xyz * pow(cos_a, 48.0) * 0.45;
        }
    }
    return env;
}

fn eval_bsdf_and_pdf(
    n: vec3<f32>,
    wo: vec3<f32>,
    wi: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ior: f32,
    thin_translucency: f32,
    clearcoat: f32,
) -> vec4<f32> {
    let nov = max(dot(n, wo), 1e-4);
    let nol_signed = dot(n, wi);

    // Back-side translucent transmission for thin leaves
    if (nol_signed < 0.0) {
        if (thin_translucency > 0.01) {
            let nl = -nol_signed;
            let trans_tint = min(albedo * vec3<f32>(1.15, 1.22, 0.72), vec3<f32>(0.98));
            let val = trans_tint * thin_translucency * INV_PI * nl;
            let pdf = thin_translucency * nl * INV_PI;
            return vec4<f32>(val, pdf);
        }
        return vec4<f32>(0.0);
    }

    let nol = max(nol_signed, 1e-4);
    let h = normalize(wo + wi);
    let noh = max(dot(n, h), 1e-4);
    let voh = max(dot(wo, h), 1e-4);

    let alpha = max(roughness * roughness, 0.002);
    let f0_diel = pow((ior - 1.0) / max(ior + 1.0, 1e-4), 2.0);
    let f0 = mix(vec3<f32>(f0_diel), albedo, metallic);
    let f = fresnel_schlick(voh, f0);
    let d = ggx_d(noh, alpha);
    let g2 = ggx_g2(nol, nov, alpha);
    let e_ss = ggx_directional_albedo(nov, roughness);
    let ms_boost = vec3<f32>(1.0) + f0 * clamp((1.0 - e_ss) / max(e_ss, 0.15), 0.0, 2.0);

    let spec = (f * d * g2 / max(4.0 * nov * nol, 1e-5)) * ms_boost;
    let diff = (vec3<f32>(1.0) - f) * (1.0 - metallic) * (1.0 - thin_translucency) * albedo * INV_PI;

    var coat = vec3<f32>(0.0);
    if (clearcoat > 0.01) {
        let coat_alpha = 0.012;
        let fc = fresnel_schlick(voh, vec3<f32>(0.04));
        let dc = ggx_d(noh, coat_alpha);
        let gc = ggx_g2(nol, nov, coat_alpha);
        coat = clearcoat * (fc * dc * gc / max(4.0 * nov * nol, 1e-5));
    }

    let pdf_spec = ggx_g1(nov, alpha) * d / max(4.0 * nov, 1e-5);
    let pdf_diff = nol * INV_PI;
    let spec_prob = clamp(mix(0.25, 0.9, metallic), 0.1, 0.95);
    let pdf = mix(pdf_diff, pdf_spec, spec_prob);

    return vec4<f32>((diff + spec + coat) * nol, max(pdf, 1e-5));
}

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    return a2 / max(a2 + pdf_b * pdf_b, 1e-12);
}

@compute @workgroup_size(8, 8, 1)
fn cs_path_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.viewport_samples.x;
    let height = u.viewport_samples.y;
    let px = u.region_bounds.x + gid.x;
    let py = u.region_bounds.y + gid.y;
    if (px >= u.region_bounds.z || py >= u.region_bounds.w || px >= width || py >= height) {
        return;
    }

    let pixel_idx = py * width + px;
    let sample_offset = u.viewport_samples.z;
    let spp_batch = u.viewport_samples.w;
    let max_bounces = u.counts_flags.y;
    let is_furnace = (u.counts_flags.z & 1u) != 0u;
    let is_spectral = (u.counts_flags.z & 2u) != 0u;
    let firefly_clamp = u.ground_color_clamp.w;

    var accum = accum_buffer[pixel_idx];
    if (u.counts_flags.w != 0u) {
        accum = vec4<f32>(0.0);
    }

    for (var s = 0u; s < spp_batch; s = s + 1u) {
        let sample_id = sample_offset + s;
        var seed = pcg_hash(pixel_idx * 1973u + sample_id * 9277u + 26699u);

        // Stratified QMC subpixel jitter (Cranley-Patterson rotated Halton)
        let jx = fract(halton_radical_inverse(sample_id + 1u, 2u) + rand_f32(&seed));
        let jy = fract(halton_radical_inverse(sample_id + 1u, 3u) + rand_f32(&seed));

        let ndc_x = ((f32(px) + jx) / f32(width)) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((f32(py) + jy) / f32(height)) * 2.0;

        let tan_half_fov = u.cam_origin_fov.w;
        let aspect = u.cam_forward_aspect.w;
        var ro = u.cam_origin_fov.xyz;
        var rd = normalize(
            u.cam_forward_aspect.xyz
                + u.cam_right_aperture.xyz * (ndc_x * aspect * tan_half_fov)
                + u.cam_up_focus.xyz * (ndc_y * tan_half_fov)
        );

        // Thin-lens physical depth of field
        let aperture = u.cam_right_aperture.w;
        if (aperture > 1e-5) {
            let focus_dist = max(u.cam_up_focus.w, 0.1);
            let focus_pt = ro + rd * focus_dist;
            let disk = sample_concentric_disk(rand_f32(&seed), rand_f32(&seed)) * aperture;
            ro = ro + u.cam_right_aperture.xyz * disk.x + u.cam_up_focus.xyz * disk.y;
            rd = normalize(focus_pt - ro);
        }

        // Hero-wavelength spectral pack (4 stratified wavelengths across [380, 780] nm)
        let u_wl = fract(halton_radical_inverse(sample_id + 1u, 5u) + rand_f32(&seed));
        let lambdas = vec4<f32>(
            380.0 + u_wl * 400.0,
            380.0 + fract(u_wl + 0.25) * 400.0,
            380.0 + fract(u_wl + 0.50) * 400.0,
            380.0 + fract(u_wl + 0.75) * 400.0
        );

        var radiance = vec3<f32>(0.0);
        var throughput = vec3<f32>(1.0);
        var spec_radiance = vec4<f32>(0.0);
        var spec_throughput = vec4<f32>(1.0);
        var dispersed = false;
        var prev_bsdf_pdf = 0.0;
        var prev_was_delta = true;

        for (var bounce = 0u; bounce < max_bounces; bounce = bounce + 1u) {
            let hit = intersect_scene(ro, rd, 1e-4, 1e6);
            let t_surface = select(1e6, hit.t, hit.hit != 0u);

            // Stage 4: Heterogeneous participating media delta tracking (campfire flame + smoke)
            var scattered_in_volume = false;
            if (u.vol_dims_pad.w != 0u && u.vol_min_majorant.w > 1e-5) {
                let inv_rd = vec3<f32>(
                    select(1e12, 1.0 / rd.x, abs(rd.x) > 1e-9),
                    select(1e12, 1.0 / rd.y, abs(rd.y) > 1e-9),
                    select(1e12, 1.0 / rd.z, abs(rd.z) > 1e-9)
                );
                let t0v = (u.vol_min_majorant.xyz - ro) * inv_rd;
                let t1v = (u.vol_max_phase_g.xyz - ro) * inv_rd;
                let v_enter = max(max(min(t0v.x, t1v.x), min(t0v.y, t1v.y)), max(min(t0v.z, t1v.z), 1e-4));
                let v_exit = min(min(max(t0v.x, t1v.x), max(t0v.y, t1v.y)), min(max(t0v.z, t1v.z), t_surface));
                if (v_exit > v_enter) {
                    let majorant = u.vol_min_majorant.w;
                    let emit_scale = u.vol_albedo_emit.w;
                    var tv = v_enter;
                    for (var step = 0u; step < 64u; step = step + 1u) {
                        let dt = -log(max(1.0 - rand_f32(&seed), 1e-5)) / majorant;
                        tv = tv + dt;
                        if (tv >= v_exit) {
                            break;
                        }
                        let vp = ro + rd * tv;
                        let vox = sample_volume_voxel(vp);
                        let sigma_t = vox.x;
                        let v_emit = vox.yzw * emit_scale;
                        // Unbiased volumetric combustion emission along null-tracking walk
                        if (v_emit.x + v_emit.y + v_emit.z > 1e-5) {
                            let contrib = v_emit / majorant;
                            if (is_spectral) {
                                spec_radiance = spec_radiance + spec_throughput * rgb_to_spectrum4(contrib, lambdas);
                            } else {
                                radiance = radiance + throughput * contrib;
                            }
                        }
                        if (rand_f32(&seed) * majorant < sigma_t) {
                            // Real volumetric scattering collision
                            if (is_spectral) {
                                spec_throughput = spec_throughput * rgb_to_spectrum4(u.vol_albedo_emit.xyz, lambdas);
                            } else {
                                throughput = throughput * u.vol_albedo_emit.xyz;
                            }
                            // Direct NEE to sun inside smoke plume
                            if (u.sun_dir_enabled.w > 0.5 && !is_furnace) {
                                let sun_d = normalize(u.sun_dir_enabled.xyz);
                                if (!is_occluded(vp, sun_d, 1e-3, 1e5)) {
                                    let tr = volume_transmittance(vp, sun_d, 1e5, &seed);
                                    let cos_g = dot(rd, sun_d);
                                    let g = u.vol_max_phase_g.w;
                                    let phase = (1.0 - g * g) / (4.0 * PI * pow(max(1.0 + g * g - 2.0 * g * cos_g, 0.05), 1.5));
                                    let vol_sun = u.sun_color_exposure.xyz * (tr * phase * 2.5);
                                    if (is_spectral) {
                                        spec_radiance = spec_radiance + spec_throughput * rgb_to_spectrum4(vol_sun, lambdas);
                                    } else {
                                        radiance = radiance + throughput * vol_sun;
                                    }
                                }
                            }
                            ro = vp;
                            rd = sample_henyey_greenstein(rd, u.vol_max_phase_g.w, rand_f32(&seed), rand_f32(&seed));
                            prev_was_delta = true;
                            scattered_in_volume = true;
                            break;
                        }
                    }
                }
            }
            if (scattered_in_volume) {
                continue;
            }

            if (hit.hit == 0u) {
                let env_c = eval_environment(rd);
                if (is_spectral) {
                    spec_radiance = spec_radiance + spec_throughput * rgb_to_spectrum4(env_c, lambdas);
                } else {
                    radiance = radiance + throughput * env_c;
                }
                break;
            }

            let mat = materials[hit.material_index];
            let hit_p = ro + rd * hit.t;
            let front_face = dot(rd, hit.geo_normal) < 0.0;
            let n = select(-hit.normal, hit.normal, front_face);
            let gn = select(-hit.geo_normal, hit.geo_normal, front_face);
            let wo = -rd;

            // Surface emission with MIS weight when reached via non-delta BSDF bounce
            let em_strength = max(mat.flags_and_extra.y, 0.0);
            let emission = mat.emission_metallic.xyz * em_strength;
            if (emission.x + emission.y + emission.z > 1e-4) {
                var mis_w = 1.0;
                if (!prev_was_delta && u.counts_flags.x > 0u) {
                    let cos_l = max(dot(n, wo), 1e-4);
                    var area = 1.0;
                    if (hit.prim_type == 0u) {
                        area = max(0.01, (hit.t * hit.t) * 0.25);
                    }
                    let pdf_light = (hit.t * hit.t) / max(cos_l * area * f32(u.counts_flags.x), 1e-5);
                    mis_w = power_heuristic(prev_bsdf_pdf, pdf_light);
                }
                let em_contrib = emission * mis_w;
                if (is_spectral) {
                    spec_radiance = spec_radiance + spec_throughput * rgb_to_spectrum4(em_contrib, lambdas);
                } else {
                    radiance = radiance + throughput * em_contrib;
                }
                if (mat.base_color_roughness.x + mat.base_color_roughness.y + mat.base_color_roughness.z < 1e-3) {
                    break;
                }
            }

            // Evaluate persistent environmental moisture + porosity state
            let wetness = clamp(mat.environment_state.x, 0.0, 1.0);
            let porosity = clamp(mat.environment_state.y, 0.0, 1.0);
            let thin_trans = clamp(mat.environment_state.z, 0.0, 1.0);
            let darken = 1.0 - 0.55 * wetness * porosity;
            let albedo = mat.base_color_roughness.xyz * darken;
            let roughness = clamp(mat.base_color_roughness.w * (1.0 - 0.65 * wetness), 0.02, 1.0);
            let metallic = clamp(mat.emission_metallic.w, 0.0, 1.0);
            let ior = max(mat.optics.x, 1.0);
            let transmission = clamp(mat.optics.y, 0.0, 1.0);
            let clearcoat = clamp(max(mat.optics.z, 0.85 * wetness), 0.0, 1.0);
            let disp_abbe = max(mat.flags_and_extra.w, 0.0);

            // Dielectric glass refraction / reflection (with hero-wavelength Cauchy dispersion in spectral mode)
            if (transmission > 0.5) {
                var eff_ior = ior;
                if (is_spectral && disp_abbe > 0.0) {
                    eff_ior = evaluate_cauchy_ior(ior, disp_abbe, lambdas.x);
                    if (!dispersed) {
                        spec_throughput = vec4<f32>(spec_throughput.x * 4.0, 0.0, 0.0, 0.0);
                        dispersed = true;
                    }
                }
                let eta = select(eff_ior, 1.0 / eff_ior, front_face);
                let cos_i = max(dot(n, wo), 0.0);
                let f_r = fresnel_dielectric(cos_i, eta);
                if (rand_f32(&seed) < f_r) {
                    rd = normalize(reflect(-wo, n));
                    ro = hit_p + gn * 2e-4;
                } else {
                    let refr = refract(-wo, n, eta);
                    if (dot(refr, refr) < 1e-6) {
                        rd = normalize(reflect(-wo, n));
                        ro = hit_p + gn * 2e-4;
                    } else {
                        rd = normalize(refr);
                        ro = hit_p - gn * 2e-4;
                        let glass_tint = mix(vec3<f32>(1.0), albedo, 0.15);
                        if (is_spectral) {
                            spec_throughput = spec_throughput * rgb_to_spectrum4(glass_tint, lambdas);
                        } else {
                            throughput = throughput * glass_tint;
                        }
                    }
                }
                prev_was_delta = true;
                continue;
            }

            // Next-Event Estimation (NEE) toward emissive area lights + MIS
            let num_lights = u.counts_flags.x;
            if (!is_furnace && num_lights > 0u && roughness > 0.06) {
                let l_idx = min(u32(rand_f32(&seed) * f32(num_lights)), num_lights - 1u);
                let light = emissive_lights[l_idx];
                var l_pos = light.p0;
                var l_normal = vec3<f32>(0.0, -1.0, 0.0);
                if (light.light_type == 0u) {
                    let su0 = sqrt(max(rand_f32(&seed), 0.0));
                    let b0 = 1.0 - su0;
                    let b1 = rand_f32(&seed) * su0;
                    let b2 = 1.0 - b0 - b1;
                    l_pos = light.p0 * b0 + light.p1 * b1 + light.p2 * b2;
                    l_normal = normalize(cross(light.p1 - light.p0, light.p2 - light.p0));
                } else {
                    let z = 1.0 - 2.0 * rand_f32(&seed);
                    let r_s = sqrt(max(0.0, 1.0 - z * z));
                    let phi = TWO_PI * rand_f32(&seed);
                    l_normal = vec3<f32>(r_s * cos(phi), r_s * sin(phi), z);
                    l_pos = light.p0 + l_normal * light.radius;
                }
                let to_l = l_pos - hit_p;
                let dist_sq = dot(to_l, to_l);
                let dist = sqrt(max(dist_sq, 1e-8));
                let l_dir = to_l / dist;
                let cos_l = abs(dot(l_normal, -l_dir));
                let side_ok = (dot(n, l_dir) > 0.0) || (thin_trans > 0.01 && dot(n, l_dir) < 0.0);
                if (side_ok && cos_l > 1e-4) {
                    let sh_origin = select(hit_p - gn * 2e-4, hit_p + gn * 2e-4, dot(gn, l_dir) > 0.0);
                    if (!is_occluded(sh_origin, l_dir, 1e-4, dist - 5e-4)) {
                        let tr = volume_transmittance(sh_origin, l_dir, dist, &seed);
                        let pdf_light = dist_sq / max(light.area * cos_l * f32(num_lights), 1e-6);
                        let eval = eval_bsdf_and_pdf(n, wo, l_dir, albedo, roughness, metallic, ior, thin_trans, clearcoat);
                        let w_mis = power_heuristic(pdf_light, eval.w);
                        let nee_c = eval.xyz * light.emission * (w_mis * tr / max(pdf_light, 1e-6));
                        if (is_spectral) {
                            spec_radiance = spec_radiance + spec_throughput * rgb_to_spectrum4(nee_c, lambdas);
                        } else {
                            radiance = radiance + throughput * nee_c;
                        }
                    }
                }
            }

            // Direct sun NEE (physical sky scenes + backlit leaves)
            if (!is_furnace && u.sun_dir_enabled.w > 0.5 && roughness > 0.05) {
                let sun_dir = normalize(u.sun_dir_enabled.xyz);
                let sun_onb = make_onb(sun_dir);
                let disk = sample_concentric_disk(rand_f32(&seed), rand_f32(&seed)) * 0.035;
                let wi_sun = normalize(sun_onb * vec3<f32>(disk.x, disk.y, 1.0));
                let side_ok = (dot(n, wi_sun) > 0.0) || (thin_trans > 0.01 && dot(n, wi_sun) < 0.0);
                if (side_ok) {
                    let sh_origin = select(hit_p - gn * 2e-4, hit_p + gn * 2e-4, dot(gn, wi_sun) > 0.0);
                    if (!is_occluded(sh_origin, wi_sun, 1e-4, 1e5)) {
                        let tr = volume_transmittance(sh_origin, wi_sun, 1e5, &seed);
                        let eval = eval_bsdf_and_pdf(n, wo, wi_sun, albedo, roughness, metallic, ior, thin_trans, clearcoat);
                        let sun_c = eval.xyz * u.sun_color_exposure.xyz * tr;
                        if (is_spectral) {
                            spec_radiance = spec_radiance + spec_throughput * rgb_to_spectrum4(sun_c, lambdas);
                        } else {
                            radiance = radiance + throughput * sun_c;
                        }
                    }
                }
            }

            // BSDF importance sampling: exact energy-conserving GGX VNDF + Turquin conductor
            // multiscattering + microfacet-coupled zero-variance dielectric + thin leaf transmission
            let onb = make_onb(n);
            let wo_local = vec3<f32>(dot(wo, onb[0]), dot(wo, onb[1]), max(dot(wo, onb[2]), 1e-4));
            let nov = wo_local.z;
            let f0_diel = pow((ior - 1.0) / max(ior + 1.0, 1e-4), 2.0);
            let alpha = max(roughness * roughness, 0.002);
            let e_ss = ggx_directional_albedo(nov, roughness);

            var bounce_weight = vec3<f32>(1.0);
            var absorbed = false;

            // Pure ideal Lambertian fast path (ior <= 1.001, metallic == 0, clearcoat == 0, thin_trans == 0)
            if (ior <= 1.001 && metallic < 0.01 && clearcoat < 0.01 && thin_trans < 0.01) {
                let wi_local = sample_cosine_hemisphere(rand_f32(&seed), rand_f32(&seed));
                rd = normalize(onb * wi_local);
                ro = hit_p + gn * 2e-4;
                bounce_weight = albedo;
                prev_bsdf_pdf = max(wi_local.z * INV_PI, 1e-5);
                prev_was_delta = false;
            } else {
                let p_coat = select(0.0, clamp(clearcoat * 0.25, 0.0, 0.35), clearcoat > 0.01);
                let u_lobe = rand_f32(&seed);

                if (u_lobe < p_coat) {
                    let h_local = sample_ggx_vndf(wo_local, 0.06, rand_f32(&seed), rand_f32(&seed));
                    let wi_local = reflect(-wo_local, h_local);
                    if (wi_local.z <= 1e-4) {
                        absorbed = true;
                    } else {
                        let voh = max(dot(wo_local, h_local), 1e-4);
                        let fc = fresnel_schlick(voh, vec3<f32>(0.04));
                        let g_ratio = ggx_g2(wi_local.z, nov, 0.06) / max(ggx_g1(nov, 0.06), 1e-5);
                        bounce_weight = fc * clearcoat * g_ratio / max(p_coat, 1e-4);
                        rd = normalize(onb * wi_local);
                        ro = hit_p + gn * 2e-4;
                        prev_was_delta = true;
                    }
                } else {
                    let coat_scale = 1.0 / max(1.0 - p_coat, 1e-4);
                    let u_mat = (u_lobe - p_coat) * coat_scale;
                    if (u_mat < metallic) {
                        // Conductor GGX VNDF + exact Height-Correlated Turquin multiscattering
                        let h_local = sample_ggx_vndf(wo_local, alpha, rand_f32(&seed), rand_f32(&seed));
                        let wi_local = reflect(-wo_local, h_local);
                        if (wi_local.z <= 1e-4) {
                            absorbed = true;
                        } else {
                            let voh = max(dot(wo_local, h_local), 1e-4);
                            let f_h = fresnel_schlick(voh, albedo);
                            let g_ratio = ggx_g2(wi_local.z, nov, alpha) / max(ggx_g1(nov, alpha), 1e-5);
                            let ms_comp = vec3<f32>(1.0) + albedo * clamp((1.0 - e_ss) / max(e_ss, 0.25), 0.0, 3.0);
                            bounce_weight = f_h * g_ratio * ms_comp * coat_scale;
                            rd = normalize(onb * wi_local);
                            ro = hit_p + gn * 2e-4;
                            let d_h = ggx_d(max(h_local.z, 1e-4), alpha);
                            prev_bsdf_pdf = max(ggx_g1(nov, alpha) * d_h / max(4.0 * nov, 1e-5), 1e-5);
                            prev_was_delta = roughness < 0.08;
                        }
                    } else {
                        // Microfacet-coupled dielectric: exact E[spec + diff] = 1.0 at every angle & roughness
                        let h_local = sample_ggx_vndf(wo_local, alpha, rand_f32(&seed), rand_f32(&seed));
                        let wi_spec = reflect(-wo_local, h_local);
                        let voh = max(dot(wo_local, h_local), 1e-4);
                        let f_h_s = fresnel_schlick(voh, vec3<f32>(f0_diel)).x;
                        let g_ratio = select(
                            0.0,
                            ggx_g2(max(wi_spec.z, 1e-4), nov, alpha) / max(ggx_g1(nov, alpha), 1e-5),
                            wi_spec.z > 1e-4
                        );
                        let r_spec = clamp(f_h_s * g_ratio, 0.0, 1.0);
                        if (rand_f32(&seed) < r_spec && wi_spec.z > 1e-4) {
                            bounce_weight = vec3<f32>(coat_scale);
                            rd = normalize(onb * wi_spec);
                            ro = hit_p + gn * 2e-4;
                            let d_h = ggx_d(max(h_local.z, 1e-4), alpha);
                            prev_bsdf_pdf = max(ggx_g1(nov, alpha) * d_h / max(4.0 * nov, 1e-5), 1e-5);
                            prev_was_delta = roughness < 0.08;
                        } else {
                            let wi_local = sample_cosine_hemisphere(rand_f32(&seed), rand_f32(&seed));
                            if (thin_trans > 0.01 && rand_f32(&seed) < thin_trans) {
                                let trans_tint = min(albedo * vec3<f32>(1.15, 1.22, 0.72), vec3<f32>(0.98));
                                rd = normalize(onb * vec3<f32>(wi_local.x, wi_local.y, -wi_local.z));
                                ro = hit_p - gn * 2e-4;
                                bounce_weight = trans_tint * coat_scale;
                            } else {
                                rd = normalize(onb * wi_local);
                                ro = hit_p + gn * 2e-4;
                                bounce_weight = albedo * coat_scale;
                            }
                            prev_bsdf_pdf = max(wi_local.z * INV_PI, 1e-5);
                            prev_was_delta = false;
                        }
                    }
                }
            }

            if (absorbed) {
                break;
            }
            if (is_spectral) {
                spec_throughput = spec_throughput * rgb_to_spectrum4(bounce_weight, lambdas);
            } else {
                throughput = throughput * bounce_weight;
            }

            // Unbiased Russian roulette after bounce 3 (disabled in white-furnace for zero RR variance)
            if (!is_furnace && bounce >= 3u) {
                let max_t = select(
                    max(throughput.x, max(throughput.y, throughput.z)),
                    max(max(spec_throughput.x, spec_throughput.y), max(spec_throughput.z, spec_throughput.w)),
                    is_spectral
                );
                let p_survive = clamp(max_t, 0.05, 0.98);
                if (rand_f32(&seed) > p_survive) {
                    break;
                }
                if (is_spectral) {
                    spec_throughput = spec_throughput / p_survive;
                } else {
                    throughput = throughput / p_survive;
                }
            }
        }

        if (is_spectral) {
            radiance = spectrum4_to_linear_srgb(spec_radiance, lambdas);
        }

        // Guard NaN/Inf and apply optional firefly clamping (disabled in white furnace)
        let bad = any(radiance != radiance);
        if (!bad) {
            var clamped = max(radiance, vec3<f32>(0.0));
            if (!is_furnace && firefly_clamp > 0.0) {
                let luma = dot(clamped, vec3<f32>(0.2126, 0.7152, 0.0722));
                if (luma > firefly_clamp) {
                    clamped = clamped * (firefly_clamp / luma);
                }
            }
            accum = accum + vec4<f32>(clamped, 1.0);
        }
    }

    accum_buffer[pixel_idx] = accum;
}
"#;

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
