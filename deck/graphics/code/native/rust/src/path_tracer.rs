use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb32FImage, Rgba};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;

use crate::bvh::{Aabb, BvhTree, GpuAnalyticPrim, GpuTriangle, PRIM_TYPE_SPHERE};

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
    /// x = double_sided, y = emission_strength, z = specular_tint, w = pad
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
        Self {
            base_color_roughness: [r, g, b, roughness.clamp(0.01, 1.0)],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [ior.max(1.01), 1.0, 0.0, 0.0],
            environment_state: [0.0, 0.0, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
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

// Accurate Karis/Fdez-Aguera polynomial fit for GGX single-scattering directional albedo E(NoV, roughness)
fn ggx_directional_albedo(nov: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.02, 1.0);
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let rr = r * c0 + c1;
    let a004 = min(rr.x * rr.x, exp2(-9.28 * nov)) * rr.x + rr.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + rr.zw;
    return clamp(ab.x + ab.y, 0.15, 1.0);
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
    if (u.counts_flags.z == 1u) {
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
    let is_furnace = u.counts_flags.z == 1u;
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

        var radiance = vec3<f32>(0.0);
        var throughput = vec3<f32>(1.0);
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
                            radiance = radiance + throughput * (v_emit / majorant);
                        }
                        if (rand_f32(&seed) * majorant < sigma_t) {
                            // Real volumetric scattering collision
                            throughput = throughput * u.vol_albedo_emit.xyz;
                            // Direct NEE to sun inside smoke plume
                            if (u.sun_dir_enabled.w > 0.5 && !is_furnace) {
                                let sun_d = normalize(u.sun_dir_enabled.xyz);
                                if (!is_occluded(vp, sun_d, 1e-3, 1e5)) {
                                    let tr = volume_transmittance(vp, sun_d, 1e5, &seed);
                                    let cos_g = dot(rd, sun_d);
                                    let g = u.vol_max_phase_g.w;
                                    let phase = (1.0 - g * g) / (4.0 * PI * pow(max(1.0 + g * g - 2.0 * g * cos_g, 0.05), 1.5));
                                    radiance = radiance + throughput * u.sun_color_exposure.xyz * (tr * phase * 2.5);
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
                radiance = radiance + throughput * eval_environment(rd);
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
                    // Approximate solid-angle light PDF for MIS balancing
                    let cos_l = max(dot(n, wo), 1e-4);
                    var area = 1.0;
                    if (hit.prim_type == 0u) {
                        area = max(0.01, (hit.t * hit.t) * 0.25);
                    }
                    let pdf_light = (hit.t * hit.t) / max(cos_l * area * f32(u.counts_flags.x), 1e-5);
                    mis_w = power_heuristic(prev_bsdf_pdf, pdf_light);
                }
                radiance = radiance + throughput * emission * mis_w;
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

            // Dielectric glass refraction / reflection
            if (transmission > 0.5) {
                let eta = select(ior, 1.0 / ior, front_face);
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
                        throughput = throughput * mix(vec3<f32>(1.0), albedo, 0.15);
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
                        radiance = radiance + throughput * eval.xyz * light.emission * (w_mis * tr / max(pdf_light, 1e-6));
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
                        radiance = radiance + throughput * eval.xyz * u.sun_color_exposure.xyz * tr;
                    }
                }
            }

            // BSDF importance sampling (energy-conserving GGX VNDF + multiscatter + Lambertian + thin leaf transmission)
            let onb = make_onb(n);
            let wo_local = vec3<f32>(dot(wo, onb[0]), dot(wo, onb[1]), max(dot(wo, onb[2]), 1e-4));
            let nov = wo_local.z;
            let f0_diel = pow((ior - 1.0) / max(ior + 1.0, 1e-4), 2.0);
            let f0 = mix(vec3<f32>(f0_diel), albedo, metallic);
            let f_view = fresnel_schlick(nov, f0);
            let f_luma = dot(f_view, vec3<f32>(0.2126, 0.7152, 0.0722));
            let alpha = max(roughness * roughness, 0.002);
            let e_ss = ggx_directional_albedo(nov, roughness);

            // Pure ideal Lambertian fast path (ior <= 1.001, metallic == 0, clearcoat == 0, thin_trans == 0)
            if (ior <= 1.001 && metallic < 0.01 && clearcoat < 0.01 && thin_trans < 0.01) {
                let wi_local = sample_cosine_hemisphere(rand_f32(&seed), rand_f32(&seed));
                rd = normalize(onb * wi_local);
                ro = hit_p + gn * 2e-4;
                throughput = throughput * albedo;
                prev_bsdf_pdf = max(wi_local.z * INV_PI, 1e-5);
                prev_was_delta = false;
            } else {
                // Choose clearcoat, specular GGX, thin translucency, or diffuse
                let p_coat = select(0.0, clamp(clearcoat * 0.25, 0.0, 0.35), clearcoat > 0.01);
                let p_spec = select(clamp(f_luma, 0.04, 0.96), 1.0, metallic > 0.99);
                let u_lobe = rand_f32(&seed);

                if (u_lobe < p_coat) {
                    let h_local = sample_ggx_vndf(wo_local, 0.06, rand_f32(&seed), rand_f32(&seed));
                    let wi_local = reflect(-wo_local, h_local);
                    if (wi_local.z <= 1e-4) {
                        break;
                    }
                    let voh = max(dot(wo_local, h_local), 1e-4);
                    let fc = fresnel_schlick(voh, vec3<f32>(0.04));
                    let g_ratio = ggx_g2(wi_local.z, nov, 0.06) / max(ggx_g1(nov, 0.06), 1e-5);
                    throughput = throughput * (fc * clearcoat * g_ratio / max(p_coat, 1e-4));
                    rd = normalize(onb * wi_local);
                    ro = hit_p + gn * 2e-4;
                    prev_was_delta = true;
                } else {
                    let u_sub = (u_lobe - p_coat) / max(1.0 - p_coat, 1e-4);
                    if (u_sub < p_spec) {
                        let h_local = sample_ggx_vndf(wo_local, alpha, rand_f32(&seed), rand_f32(&seed));
                        let wi_local = reflect(-wo_local, h_local);
                        if (wi_local.z <= 1e-4) {
                            break;
                        }
                        let voh = max(dot(wo_local, h_local), 1e-4);
                        let f_h = fresnel_schlick(voh, f0);
                        let g_ratio = ggx_g2(wi_local.z, nov, alpha) / max(ggx_g1(nov, alpha), 1e-5);
                        // Exact Turquin multiscattering energy conservation: restores 1 - E_ss microfacet bounces
                        let ms_comp = vec3<f32>(1.0) + f0 * clamp((1.0 - e_ss) / max(e_ss, 0.15), 0.0, 3.0);
                        // For dielectrics in white furnace, restore single-scatter loss cleanly
                        let diel_restore = select(1.0, 1.0 / max(e_ss, 0.2), metallic < 0.5);
                        let w_spec = (f_h * g_ratio * select(ms_comp, vec3<f32>(diel_restore), metallic < 0.5)) / max(p_spec * (1.0 - p_coat), 1e-4);
                        throughput = throughput * w_spec;
                        rd = normalize(onb * wi_local);
                        ro = hit_p + gn * 2e-4;
                        let d_h = ggx_d(max(h_local.z, 1e-4), alpha);
                        prev_bsdf_pdf = max(ggx_g1(nov, alpha) * d_h / max(4.0 * nov, 1e-5), 1e-5);
                        prev_was_delta = roughness < 0.08;
                    } else {
                        // Diffuse or thin-leaf transmission
                        let u_diff = (u_sub - p_spec) / max(1.0 - p_spec, 1e-4);
                        let wi_local = sample_cosine_hemisphere(rand_f32(&seed), rand_f32(&seed));
                        let f_diff = vec3<f32>(1.0) - f_view;
                        if (thin_trans > 0.01 && u_diff < thin_trans) {
                            let trans_tint = min(albedo * vec3<f32>(1.15, 1.22, 0.72), vec3<f32>(0.98));
                            rd = normalize(onb * vec3<f32>(wi_local.x, wi_local.y, -wi_local.z));
                            ro = hit_p - gn * 2e-4;
                            throughput = throughput * (f_diff * trans_tint / max((1.0 - p_spec) * (1.0 - p_coat), 1e-4));
                        } else {
                            rd = normalize(onb * wi_local);
                            ro = hit_p + gn * 2e-4;
                            throughput = throughput * (f_diff * albedo / max((1.0 - p_spec) * (1.0 - p_coat), 1e-4));
                        }
                        prev_bsdf_pdf = max(wi_local.z * INV_PI, 1e-5);
                        prev_was_delta = false;
                    }
                }
            }

            // Unbiased Russian roulette after bounce 3
            if (bounce >= 3u) {
                let max_t = max(throughput.x, max(throughput.y, throughput.z));
                let p_survive = clamp(max_t, 0.05, 0.98);
                if (rand_f32(&seed) > p_survive) {
                    break;
                }
                throughput = throughput / p_survive;
            }
        }

        // Guard NaN/Inf and apply optional firefly clamping (disabled or high in white furnace)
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
                    if scene.environment.is_uniform_furnace {
                        1
                    } else {
                        0
                    },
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
// Procedural geometry builders for the 4 Automated Physical Verification Labs
// ---------------------------------------------------------------------------

fn push_quad(
    triangles: &mut Vec<GpuTriangle>,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    material_index: u32,
    object_id: u32,
) {
    triangles.push(GpuTriangle::from_vertices(
        p0,
        p1,
        p2,
        material_index,
        object_id,
    ));
    triangles.push(GpuTriangle::from_vertices(
        p0,
        p2,
        p3,
        material_index,
        object_id,
    ));
}

fn push_oriented_box(
    triangles: &mut Vec<GpuTriangle>,
    center: Vec3,
    half_extents: Vec3,
    yaw_rad: f32,
    material_index: u32,
    object_id: u32,
) -> Aabb {
    let c = yaw_rad.cos();
    let s = yaw_rad.sin();
    let xform = |local: Vec3| -> Vec3 {
        let rx = local.x * c - local.z * s;
        let rz = local.x * s + local.z * c;
        center + Vec3::new(rx, local.y, rz)
    };
    let hx = half_extents.x;
    let hy = half_extents.y;
    let hz = half_extents.z;
    let corners = [
        xform(Vec3::new(-hx, -hy, -hz)),
        xform(Vec3::new(hx, -hy, -hz)),
        xform(Vec3::new(hx, hy, -hz)),
        xform(Vec3::new(-hx, hy, -hz)),
        xform(Vec3::new(-hx, -hy, hz)),
        xform(Vec3::new(hx, -hy, hz)),
        xform(Vec3::new(hx, hy, hz)),
        xform(Vec3::new(-hx, hy, hz)),
    ];
    let faces = [
        (4, 5, 6, 7), // +Z
        (1, 0, 3, 2), // -Z
        (5, 1, 2, 6), // +X
        (0, 4, 7, 3), // -X
        (7, 6, 2, 3), // +Y
        (0, 1, 5, 4), // -Y
    ];
    for (a, b, c_i, d) in faces {
        push_quad(
            triangles,
            corners[a],
            corners[b],
            corners[c_i],
            corners[d],
            material_index,
            object_id,
        );
    }
    let mut aabb = Aabb::empty();
    for pt in corners {
        aabb.grow_point(pt);
    }
    aabb
}

fn hash_3d(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x.wrapping_mul(374761393) as u32)
        ^ (y.wrapping_mul(668265263) as u32)
        ^ (z.wrapping_mul(2147483647) as u32)
        ^ seed.wrapping_mul(1274126177);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) as f32) / (u32::MAX as f32)
}

fn smooth_noise_3d(p: Vec3, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - f * 2.0);
    let ix = i.x as i32;
    let iy = i.y as i32;
    let iz = i.z as i32;
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let c000 = hash_3d(ix, iy, iz, seed);
    let c100 = hash_3d(ix + 1, iy, iz, seed);
    let c010 = hash_3d(ix, iy + 1, iz, seed);
    let c110 = hash_3d(ix + 1, iy + 1, iz, seed);
    let c001 = hash_3d(ix, iy, iz + 1, seed);
    let c101 = hash_3d(ix + 1, iy, iz + 1, seed);
    let c011 = hash_3d(ix, iy + 1, iz + 1, seed);
    let c111 = hash_3d(ix + 1, iy + 1, iz + 1, seed);
    let x00 = lerp(c000, c100, u.x);
    let x10 = lerp(c010, c110, u.x);
    let x01 = lerp(c001, c101, u.x);
    let x11 = lerp(c011, c111, u.x);
    lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z)
}

fn fbm_3d(mut p: Vec3, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    for oct in 0..4 {
        sum += amp * smooth_noise_3d(p, seed + oct * 31);
        p *= 2.07;
        amp *= 0.5;
    }
    sum
}

fn push_displaced_boulder(
    triangles: &mut Vec<GpuTriangle>,
    center: Vec3,
    radii: Vec3,
    seed: u32,
    material_index: u32,
    object_id: u32,
) -> Aabb {
    let stacks = 14usize;
    let slices = 22usize;
    let mut grid = vec![Vec3::ZERO; (stacks + 1) * (slices + 1)];
    let mut aabb = Aabb::empty();

    for st in 0..=stacks {
        let v = (st as f32) / (stacks as f32);
        let theta = v * std::f32::consts::PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        for sl in 0..=slices {
            let u = (sl as f32) / (slices as f32);
            let phi = u * std::f32::consts::TAU;
            let dir = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin());
            let disp = 0.78 + 0.42 * fbm_3d(dir * 2.4 + Vec3::splat((seed as f32) * 0.7), seed);
            let mut p = center + dir * radii * disp;
            // Flatten bottom slightly so rocks sit solidly on ground
            if p.y < 0.02 {
                p.y = p.y * 0.35;
            }
            aabb.grow_point(p);
            grid[st * (slices + 1) + sl] = p;
        }
    }

    for st in 0..stacks {
        for sl in 0..slices {
            let i00 = st * (slices + 1) + sl;
            let i10 = i00 + 1;
            let i01 = (st + 1) * (slices + 1) + sl;
            let i11 = i01 + 1;
            let p00 = grid[i00];
            let p10 = grid[i10];
            let p01 = grid[i01];
            let p11 = grid[i11];
            let n00 = (p00 - center).normalize_or_zero();
            let n10 = (p10 - center).normalize_or_zero();
            let n01 = (p01 - center).normalize_or_zero();
            let n11 = (p11 - center).normalize_or_zero();
            if st > 0 {
                triangles.push(
                    GpuTriangle::from_vertices(p00, p01, p10, material_index, object_id)
                        .with_normals(n00, n01, n10),
                );
            }
            if st + 1 < stacks {
                triangles.push(
                    GpuTriangle::from_vertices(p10, p01, p11, material_index, object_id)
                        .with_normals(n10, n01, n11),
                );
            }
        }
    }
    aabb
}

fn push_cylinder_mesh(
    triangles: &mut Vec<GpuTriangle>,
    a: Vec3,
    b: Vec3,
    radius: f32,
    segments: usize,
    material_index: u32,
    object_id: u32,
) {
    let axis = (b - a).normalize_or_zero();
    let ref_v = if axis.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let t1 = axis.cross(ref_v).normalize();
    let t2 = axis.cross(t1).normalize();
    for i in 0..segments {
        let a0 = (i as f32) * std::f32::consts::TAU / (segments as f32);
        let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (segments as f32);
        let n0 = (t1 * a0.cos() + t2 * a0.sin()).normalize();
        let n1 = (t1 * a1.cos() + t2 * a1.sin()).normalize();
        let p00 = a + n0 * radius;
        let p01 = a + n1 * radius;
        let p10 = b + n0 * radius;
        let p11 = b + n1 * radius;
        triangles.push(
            GpuTriangle::from_vertices(p00, p10, p11, material_index, object_id)
                .with_normals(n0, n0, n1),
        );
        triangles.push(
            GpuTriangle::from_vertices(p00, p11, p01, material_index, object_id)
                .with_normals(n0, n1, n1),
        );
    }
}

/// Scene 1: White Furnace Energy Conservation Test (`|mean - 1.0| < 0.02`).
pub fn build_white_furnace_scene() -> PhysicalSceneData {
    let materials = vec![
        GpuMaterial::ideal_lambertian(1.0, 1.0, 1.0), // 0: pure white Lambertian
        GpuMaterial {
            base_color_roughness: [1.0, 1.0, 1.0, 0.45],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.0, 0.0, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        }, // 1: rough GGX white dielectric
        GpuMaterial::metal(1.0, 1.0, 1.0, 0.35),      // 2: rough GGX white conductor
    ];

    let analytic_prims = vec![
        GpuAnalyticPrim::sphere(Vec3::new(0.0, 0.0, 0.0), 0.78, 0, 1),
        GpuAnalyticPrim::sphere(Vec3::new(-1.85, 0.0, 0.0), 0.62, 1, 2),
        GpuAnalyticPrim::sphere(Vec3::new(1.85, 0.0, 0.0), 0.62, 2, 3),
    ];

    let objects = vec![
        SceneObjectRecord {
            identity: 1,
            name: "white-lambertian-sphere".to_string(),
            kind: "sphere".to_string(),
            material_index: 0,
            position: [0.0, 0.0, 0.0],
            bounds_min: [-0.78, -0.78, -0.78],
            bounds_max: [0.78, 0.78, 0.78],
        },
        SceneObjectRecord {
            identity: 2,
            name: "rough-ggx-dielectric-sphere".to_string(),
            kind: "sphere".to_string(),
            material_index: 1,
            position: [-1.85, 0.0, 0.0],
            bounds_min: [-2.47, -0.62, -0.62],
            bounds_max: [-1.23, 0.62, 0.62],
        },
        SceneObjectRecord {
            identity: 3,
            name: "rough-ggx-conductor-sphere".to_string(),
            kind: "sphere".to_string(),
            material_index: 2,
            position: [1.85, 0.0, 0.0],
            bounds_min: [1.23, -0.62, -0.62],
            bounds_max: [2.47, 0.62, 0.62],
        },
    ];

    let mut scene = PhysicalSceneData {
        scene_name: "white-furnace".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.15, 5.2],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 38.0,
            aperture: 0.0,
            focus_distance: 5.2,
        },
        objects,
        triangles: Vec::new(),
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [1.0, 1.0, 1.0],
            ground_color: [1.0, 1.0, 1.0],
            sun_direction: [0.0, 1.0, 0.0],
            sun_color: [0.0, 0.0, 0.0],
            sun_angular_radius_deg: 1.0,
            is_uniform_furnace: true,
            exposure: 1.0,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

/// Scene 2: Classic Cornell Box with indirect GI, rough GGX gold sphere, and refractive glass sphere.
pub fn build_cornell_box_scene() -> PhysicalSceneData {
    let materials = vec![
        GpuMaterial::matte(0.73, 0.72, 0.70),            // 0: warm white walls
        GpuMaterial::matte(0.65, 0.06, 0.05),            // 1: red left wall
        GpuMaterial::matte(0.12, 0.45, 0.15),            // 2: green right wall
        GpuMaterial::emissive(18.0, 15.2, 11.2),         // 3: overhead tungsten area light
        GpuMaterial::metal(0.95, 0.75, 0.34, 0.14),      // 4: rough GGX gold sphere
        GpuMaterial::glass(0.98, 0.99, 1.0, 1.5, 0.02),  // 5: refractive glass sphere
        GpuMaterial::matte(0.70, 0.69, 0.66),            // 6: matte inner box
    ];

    let mut triangles = Vec::new();
    // Floor y = 0 (normal +Y)
    push_quad(
        &mut triangles,
        Vec3::new(-1.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(-1.0, 0.0, -1.0),
        0,
        1,
    );
    // Ceiling y = 2 (normal -Y)
    push_quad(
        &mut triangles,
        Vec3::new(-1.0, 2.0, -1.0),
        Vec3::new(1.0, 2.0, -1.0),
        Vec3::new(1.0, 2.0, 1.0),
        Vec3::new(-1.0, 2.0, 1.0),
        0,
        2,
    );
    // Back wall z = -1 (normal +Z)
    push_quad(
        &mut triangles,
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(1.0, 2.0, -1.0),
        Vec3::new(-1.0, 2.0, -1.0),
        0,
        3,
    );
    // Left red wall x = -1 (normal +X)
    push_quad(
        &mut triangles,
        Vec3::new(-1.0, 0.0, 1.0),
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(-1.0, 2.0, -1.0),
        Vec3::new(-1.0, 2.0, 1.0),
        1,
        4,
    );
    // Right green wall x = +1 (normal -X)
    push_quad(
        &mut triangles,
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 2.0, 1.0),
        Vec3::new(1.0, 2.0, -1.0),
        2,
        5,
    );
    // Overhead emissive area light (y = 1.994, normal -Y)
    push_quad(
        &mut triangles,
        Vec3::new(-0.34, 1.994, -0.34),
        Vec3::new(0.34, 1.994, -0.34),
        Vec3::new(0.34, 1.994, 0.34),
        Vec3::new(-0.34, 1.994, 0.34),
        3,
        6,
    );

    // Tall rotated matte box in back-left
    let box_bounds = push_oriented_box(
        &mut triangles,
        Vec3::new(-0.36, 0.58, -0.36),
        Vec3::new(0.28, 0.58, 0.28),
        0.34,
        6,
        7,
    );

    let analytic_prims = vec![
        GpuAnalyticPrim::sphere(Vec3::new(-0.38, 0.33, 0.36), 0.33, 4, 8),
        GpuAnalyticPrim::sphere(Vec3::new(0.42, 0.36, 0.16), 0.36, 5, 9),
    ];

    let objects = vec![
        SceneObjectRecord {
            identity: 7,
            name: "tall-matte-box".to_string(),
            kind: "mesh".to_string(),
            material_index: 6,
            position: [-0.36, 0.58, -0.36],
            bounds_min: box_bounds.min.to_array(),
            bounds_max: box_bounds.max.to_array(),
        },
        SceneObjectRecord {
            identity: 8,
            name: "gold-ggx-sphere".to_string(),
            kind: "sphere".to_string(),
            material_index: 4,
            position: [-0.38, 0.33, 0.36],
            bounds_min: [-0.71, 0.0, 0.03],
            bounds_max: [-0.05, 0.66, 0.69],
        },
        SceneObjectRecord {
            identity: 9,
            name: "glass-refraction-sphere".to_string(),
            kind: "sphere".to_string(),
            material_index: 5,
            position: [0.42, 0.36, 0.16],
            bounds_min: [0.06, 0.0, -0.20],
            bounds_max: [0.78, 0.72, 0.52],
        },
    ];

    let mut scene = PhysicalSceneData {
        scene_name: "cornell-box".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 1.0, 3.15],
            target: [0.0, 0.96, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 38.0,
            aperture: 0.01,
            focus_distance: 3.0,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.0, 0.0, 0.0],
            ground_color: [0.0, 0.0, 0.0],
            sun_direction: [0.0, 1.0, 0.0],
            sun_color: [0.0, 0.0, 0.0],
            sun_angular_radius_deg: 1.0,
            is_uniform_furnace: false,
            exposure: 1.0,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

/// Scene 3: Backlit translucent leaf (`thin_translucency = 0.65`) + dense curved pine needle strands.
pub fn build_pine_needles_leaf_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Translucent botanical broadleaf (backlit chlorophyll transmission)
        GpuMaterial {
            base_color_roughness: [0.24, 0.52, 0.12, 0.36],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.45, 0.0, 0.22, 0.3],
            environment_state: [0.15, 0.1, 0.65, 0.0],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 1: Pine needle wax-coated cuticle
        GpuMaterial {
            base_color_roughness: [0.11, 0.29, 0.09, 0.32],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.48, 0.0, 0.35, 0.15],
            environment_state: [0.08, 0.05, 0.22, 0.3],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 2: Woody bark twig
        GpuMaterial {
            base_color_roughness: [0.24, 0.15, 0.09, 0.82],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.1, 0.6, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 3: Forest floor duff ground
        GpuMaterial::matte(0.20, 0.16, 0.11),
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();

    // Ground plane at y = -0.32
    push_quad(
        &mut triangles,
        Vec3::new(-4.0, -0.32, 4.0),
        Vec3::new(4.0, -0.32, 4.0),
        Vec3::new(4.0, -0.32, -4.0),
        Vec3::new(-4.0, -0.32, -4.0),
        3,
        1,
    );

    // Curved translucent broadleaf mesh (14 length segments x 6 width segments) positioned on left/center
    let len_seg = 14usize;
    let wid_seg = 6usize;
    let mut leaf_pts = vec![Vec3::ZERO; (len_seg + 1) * (wid_seg + 1)];
    let mut leaf_aabb = Aabb::empty();
    for i in 0..=len_seg {
        let u = (i as f32) / (len_seg as f32);
        // Organic pointed leaf outline width profile
        let half_w = 0.20 * (u * std::f32::consts::PI).sin().powf(0.75) * (1.0 - 0.18 * u);
        let x = -0.44 + u * 0.62;
        let arch_y = 0.02 + 0.12 * (u * std::f32::consts::PI).sin() - 0.06 * u * u;
        for j in 0..=wid_seg {
            let v = ((j as f32) / (wid_seg as f32)) * 2.0 - 1.0; // -1..1
            let z = v * half_w;
            // Subtle V-fold along midrib + slight gentle wave
            let y = arch_y + 0.028 * v.abs() + 0.008 * (u * 10.0).sin();
            // Tilt leaf toward camera so sun from behind backlights it clearly
            let pt = Vec3::new(x, y + 0.14 + z * 0.55, 0.04 + z * 0.82);
            leaf_aabb.grow_point(pt);
            leaf_pts[i * (wid_seg + 1) + j] = pt;
        }
    }
    for i in 0..len_seg {
        for j in 0..wid_seg {
            let p00 = leaf_pts[i * (wid_seg + 1) + j];
            let p10 = leaf_pts[(i + 1) * (wid_seg + 1) + j];
            let p01 = leaf_pts[i * (wid_seg + 1) + (j + 1)];
            let p11 = leaf_pts[(i + 1) * (wid_seg + 1) + (j + 1)];
            triangles.push(GpuTriangle::from_vertices(p00, p10, p11, 0, 2));
            triangles.push(GpuTriangle::from_vertices(p00, p11, p01, 0, 2));
        }
    }

    // Woody twig spanning right side
    let twig_start = Vec3::new(0.06, 0.08, -0.02);
    let twig_end = Vec3::new(0.60, 0.24, 0.04);
    push_cylinder_mesh(&mut triangles, twig_start, twig_end, 0.014, 10, 2, 3);

    // Dense cluster of 96 curved tapered pine needle strands (3 segments each = 288 curve primitives)
    let needle_count = 96u32;
    let mut pine_aabb = Aabb::empty();
    for k in 0..needle_count {
        let t = (k as f32 + 0.5) / (needle_count as f32);
        let base_pt = twig_start.lerp(twig_end, 0.12 + 0.84 * t);
        let golden_angle = (k as f32) * 2.3999632;
        let radial = Vec3::new(
            0.35 + 0.18 * (k as f32 * 0.7).sin(),
            golden_angle.sin(),
            golden_angle.cos(),
        )
        .normalize();
        let needle_len = 0.16 + 0.07 * hash_3d(k as i32, 7, 13, 42);
        let droop = Vec3::new(0.0, -0.045, 0.0);

        let mut prev = base_pt;
        for seg in 0..3u32 {
            let s0 = (seg as f32) / 3.0;
            let s1 = ((seg + 1) as f32) / 3.0;
            let next = base_pt + radial * (needle_len * s1) + droop * (s1 * s1);
            let r0 = 0.0042 * (1.0 - 0.68 * s0);
            let r1 = 0.0042 * (1.0 - 0.68 * s1);
            let prim = GpuAnalyticPrim::curve_segment(prev, r0, next, r1, 1, 4, s0);
            pine_aabb.grow_aabb(&prim.bounds());
            analytic_prims.push(prim);
            prev = next;
        }
    }

    let objects = vec![
        SceneObjectRecord {
            identity: 2,
            name: "backlit-translucent-leaf".to_string(),
            kind: "mesh".to_string(),
            material_index: 0,
            position: [-0.14, 0.18, 0.04],
            bounds_min: leaf_aabb.min.to_array(),
            bounds_max: leaf_aabb.max.to_array(),
        },
        SceneObjectRecord {
            identity: 4,
            name: "pine-needle-strand-cluster".to_string(),
            kind: "curve_strands".to_string(),
            material_index: 1,
            position: [0.33, 0.16, 0.01],
            bounds_min: pine_aabb.min.to_array(),
            bounds_max: pine_aabb.max.to_array(),
        },
    ];

    let mut scene = PhysicalSceneData {
        scene_name: "pine-needles-leaf".to_string(),
        camera: PhysicalCamera {
            origin: [0.06, 0.24, 1.05],
            target: [0.05, 0.16, 0.02],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 36.0,
            aperture: 0.006,
            focus_distance: 1.02,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.36, 0.56, 0.88],
            ground_color: [0.14, 0.12, 0.09],
            // Low-angle warm sun behind the leaf & needles for strong backlighting
            sun_direction: [-0.28, 0.34, -0.90],
            sun_color: [5.4, 3.8, 2.2],
            sun_angular_radius_deg: 2.5,
            is_uniform_furnace: false,
            exposure: 1.05,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

/// Build deterministic 3D combustion flame + buoyant smoke plume voxel grid (`32 x 48 x 32`).
fn build_campfire_volume() -> VolumeGridData {
    let nx = 32u32;
    let ny = 48u32;
    let nz = 32u32;
    let bmin = [-0.55f32, 0.05, -0.55];
    let bmax = [0.55f32, 1.45, 0.55];
    let mut voxels = vec![[0.0f32; 4]; (nx * ny * nz) as usize];
    let mut majorant = 0.1f32;

    for z in 0..nz {
        let fz = ((z as f32) + 0.5) / (nz as f32);
        let wz = bmin[2] + (bmax[2] - bmin[2]) * fz;
        for y in 0..ny {
            let fy = ((y as f32) + 0.5) / (ny as f32);
            let wy = bmin[1] + (bmax[1] - bmin[1]) * fy;
            for x in 0..nx {
                let fx = ((x as f32) + 0.5) / (nx as f32);
                let wx = bmin[0] + (bmax[0] - bmin[0]) * fx;

                // Slight rising wind curl
                let sway_x = 0.09 * fy * (fy * 5.0).sin();
                let sway_z = 0.05 * fy * (fy * 4.2 + 1.1).cos();
                let radial = ((wx - sway_x).powi(2) + (wz - sway_z).powi(2)).sqrt();
                let turb = fbm_3d(Vec3::new(wx * 5.5, wy * 3.8 - 1.2, wz * 5.5), 99);

                // Combustion flame core in lower 48% of volume
                let flame_radius = 0.24 * (1.0 - fy * 1.65).max(0.0) + 0.08 * turb;
                let flame_mask = ((1.0 - radial / flame_radius.max(0.01)).clamp(0.0, 1.0))
                    * ((1.0 - (fy / 0.52)).clamp(0.0, 1.0)).powf(0.8);

                // Blackbody temperature ramp: white-yellow inner core -> rich orange -> deep red tips
                let core = (flame_mask * 1.4 - 0.35).clamp(0.0, 1.0);
                let emit_r = flame_mask * 26.0 + core * 36.0;
                let emit_g = flame_mask * 9.5 + core * 28.0;
                let emit_b = flame_mask * 1.2 + core * 11.0;

                // Buoyant smoke plume rising above the flame (fy in 0.22..0.98)
                let smoke_radius = 0.18 + 0.30 * fy;
                let smoke_radial = (1.0 - radial / smoke_radius).clamp(0.0, 1.0);
                let smoke_height = ((fy - 0.16) / 0.24).clamp(0.0, 1.0)
                    * ((1.0 - fy) / 0.22).clamp(0.0, 1.0);
                let smoke_density =
                    (smoke_radial * smoke_height * (0.45 + 1.35 * turb) * 3.4).max(0.0);
                let soot_density = flame_mask * 1.4;
                let sigma_t = smoke_density + soot_density;

                majorant = majorant.max(sigma_t);
                let idx = ((z * ny + y) * nx + x) as usize;
                voxels[idx] = [sigma_t, emit_r, emit_g, emit_b];
            }
        }
    }

    VolumeGridData {
        bounds_min: bmin,
        bounds_max: bmax,
        dims: [nx, ny, nz],
        majorant: (majorant * 1.05).max(0.5),
        phase_g: 0.38,
        albedo: [0.64, 0.60, 0.56],
        emission_scale: 1.0,
        voxels,
    }
}

/// Scene 4: Wet porous granite boulders + charred logs + 3D combustion/smoke participating media volume.
pub fn build_campfire_wet_granite_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Wet porous granite (`moisture = 0.85, porosity = 0.75`) -> cavity darkening + wet glaze
        GpuMaterial {
            base_color_roughness: [0.42, 0.40, 0.38, 0.72],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.54, 0.0, 0.1, 0.0],
            environment_state: [0.85, 0.75, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 1: Damp forest soil/gravel floor
        GpuMaterial {
            base_color_roughness: [0.22, 0.18, 0.14, 0.86],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.46, 0.0, 0.0, 0.0],
            environment_state: [0.65, 0.80, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 2: Charred fire log
        GpuMaterial {
            base_color_roughness: [0.05, 0.04, 0.035, 0.90],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.05, 0.85, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 3: Glowing coal ember bed (emissive NEE light source illuminating wet stones + smoke)
        GpuMaterial::emissive(34.0, 11.5, 1.8),
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();
    let mut objects = Vec::new();

    // Damp soil ground
    push_quad(
        &mut triangles,
        Vec3::new(-6.0, 0.0, 6.0),
        Vec3::new(6.0, 0.0, 6.0),
        Vec3::new(6.0, 0.0, -6.0),
        Vec3::new(-6.0, 0.0, -6.0),
        1,
        1,
    );

    // Ring of 7 wet porous granite boulders around the campfire
    let boulder_specs = [
        (Vec3::new(-0.68, 0.16, 0.34), Vec3::new(0.26, 0.19, 0.22), 11u32),
        (Vec3::new(0.66, 0.17, 0.36), Vec3::new(0.28, 0.21, 0.23), 23u32),
        (Vec3::new(-0.78, 0.19, -0.26), Vec3::new(0.30, 0.22, 0.25), 37u32),
        (Vec3::new(0.76, 0.18, -0.28), Vec3::new(0.29, 0.20, 0.24), 53u32),
        (Vec3::new(-0.32, 0.22, -0.72), Vec3::new(0.32, 0.25, 0.26), 67u32),
        (Vec3::new(0.34, 0.20, -0.70), Vec3::new(0.30, 0.23, 0.25), 83u32),
        (Vec3::new(0.02, 0.12, 0.72), Vec3::new(0.22, 0.14, 0.18), 97u32),
    ];
    for (i, (pos, rad, seed)) in boulder_specs.into_iter().enumerate() {
        let oid = (10 + i) as u32;
        let b = push_displaced_boulder(&mut triangles, pos, rad, seed, 0, oid);
        objects.push(SceneObjectRecord {
            identity: oid,
            name: format!("wet-granite-boulder-{}", i + 1),
            kind: "mesh".to_string(),
            material_index: 0,
            position: pos.to_array(),
            bounds_min: b.min.to_array(),
            bounds_max: b.max.to_array(),
        });
    }

    // Crossed charred logs in center
    push_cylinder_mesh(
        &mut triangles,
        Vec3::new(-0.44, 0.07, -0.18),
        Vec3::new(0.38, 0.20, 0.22),
        0.062,
        12,
        2,
        20,
    );
    push_cylinder_mesh(
        &mut triangles,
        Vec3::new(0.42, 0.07, -0.20),
        Vec3::new(-0.34, 0.21, 0.24),
        0.058,
        12,
        2,
        21,
    );
    push_cylinder_mesh(
        &mut triangles,
        Vec3::new(-0.10, 0.06, -0.40),
        Vec3::new(0.08, 0.16, 0.36),
        0.055,
        12,
        2,
        22,
    );

    // Glowing coal ember spheres nestled under logs (gives crisp NEE direct firelight onto wet boulders)
    let embers = [
        (Vec3::new(0.0, 0.08, 0.0), 0.11),
        (Vec3::new(-0.14, 0.06, 0.08), 0.075),
        (Vec3::new(0.15, 0.06, -0.06), 0.08),
        (Vec3::new(0.04, 0.14, -0.02), 0.07),
    ];
    for (i, (p, r)) in embers.into_iter().enumerate() {
        analytic_prims.push(GpuAnalyticPrim::sphere(p, r, 3, (30 + i) as u32));
    }

    objects.push(SceneObjectRecord {
        identity: 40,
        name: "campfire-combustion-smoke-volume".to_string(),
        kind: "volume".to_string(),
        material_index: 3,
        position: [0.0, 0.75, 0.0],
        bounds_min: [-0.55, 0.05, -0.55],
        bounds_max: [0.55, 1.45, 0.55],
    });

    let mut scene = PhysicalSceneData {
        scene_name: "campfire-wet-granite".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.78, 2.35],
            target: [0.0, 0.36, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 40.0,
            aperture: 0.012,
            focus_distance: 2.25,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: Some(build_campfire_volume()),
        environment: EnvironmentSettings {
            // Deep twilight cool blue ambient sky so campfire firelight dominates
            sky_color: [0.035, 0.065, 0.135],
            ground_color: [0.015, 0.02, 0.03],
            sun_direction: [-0.4, 0.25, -0.88],
            sun_color: [0.12, 0.18, 0.34],
            sun_angular_radius_deg: 2.0,
            is_uniform_furnace: false,
            exposure: 1.1,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

pub fn build_preset_scene(name: &str) -> Result<PhysicalSceneData> {
    match name {
        "white-furnace" | "furnace" => Ok(build_white_furnace_scene()),
        "cornell-box" | "cornell" => Ok(build_cornell_box_scene()),
        "pine-needles-leaf" | "leaf" | "pine" => Ok(build_pine_needles_leaf_scene()),
        "campfire-wet-granite" | "campfire" => Ok(build_campfire_wet_granite_scene()),
        other => anyhow::bail!(
            "Unknown preset scene '{other}'. Expected one of: white-furnace, cornell-box, pine-needles-leaf, campfire-wet-granite"
        ),
    }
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
    aperture: Option<f32>,
    #[serde(alias = "focus-distance")]
    focus_distance: Option<f32>,
}

#[derive(Deserialize, Default)]
struct JsonMaterial {
    #[serde(alias = "base-color")]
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
struct JsonCurveStrand {
    p0: Option<JsonVec3>,
    p1: Option<JsonVec3>,
    r0: Option<f32>,
    r1: Option<f32>,
    points: Option<Vec<JsonVec3>>,
    radii: Option<Vec<f32>>,
    #[serde(default, alias = "material-index")]
    material_index: u32,
    #[serde(default, alias = "object-identity", alias = "object_id")]
    object_identity: u32,
}

#[derive(Deserialize, Default)]
struct JsonVolume {
    preset: Option<String>,
    #[serde(alias = "bounds-min")]
    bounds_min: Option<[f32; 3]>,
    #[serde(alias = "bounds-max")]
    bounds_max: Option<[f32; 3]>,
    dims: Option<[u32; 3]>,
    majorant: Option<f32>,
    #[serde(alias = "phase-g")]
    phase_g: Option<f32>,
    albedo: Option<[f32; 3]>,
    #[serde(alias = "emission-scale")]
    emission_scale: Option<f32>,
    voxels: Option<Vec<[f32; 4]>>,
}

#[derive(Deserialize, Default)]
struct JsonEnvironment {
    #[serde(alias = "sky-color")]
    sky_color: Option<[f32; 3]>,
    #[serde(alias = "sky-red")]
    sky_red: Option<f32>,
    #[serde(alias = "sky-green")]
    sky_green: Option<f32>,
    #[serde(alias = "sky-blue")]
    sky_blue: Option<f32>,
    #[serde(alias = "ground-color")]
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
    materials: Vec<JsonMaterial>,
    #[serde(default)]
    triangles: Vec<JsonTriangle>,
    #[serde(default)]
    spheres: Vec<JsonSphere>,
    #[serde(default, alias = "curve-strands", alias = "curves")]
    curve_strands: Vec<JsonCurveStrand>,
    #[serde(default)]
    volumes: Vec<JsonVolume>,
    environment: Option<JsonEnvironment>,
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
                flags_and_extra: [0.0, 1.0, 0.0, 0.0],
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
        if let (Some(p0), Some(p1)) = (strand.p0, strand.p1) {
            analytic_prims.push(GpuAnalyticPrim::curve_segment(
                Vec3::from_array(p0.to_array()),
                strand.r0.unwrap_or(0.005),
                Vec3::from_array(p1.to_array()),
                strand.r1.unwrap_or(0.002),
                mat_idx,
                strand.object_identity,
                0.0,
            ));
        } else if let Some(pts) = strand.points {
            let radii = strand.radii.unwrap_or_default();
            for i in 0..pts.len().saturating_sub(1) {
                let r0 = radii.get(i).copied().unwrap_or(0.004);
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
        let voxels = v.voxels?;
        let dims = v.dims.unwrap_or([16, 16, 16]);
        let expected = (dims[0] * dims[1] * dims[2]) as usize;
        if voxels.len() < expected || expected == 0 {
            return None;
        }
        Some(VolumeGridData {
            bounds_min: v.bounds_min.unwrap_or([-1.0, 0.0, -1.0]),
            bounds_max: v.bounds_max.unwrap_or([1.0, 2.0, 1.0]),
            dims,
            majorant: v.majorant.unwrap_or(2.0).max(0.1),
            phase_g: v.phase_g.unwrap_or(0.2),
            albedo: v.albedo.unwrap_or([0.65, 0.65, 0.65]),
            emission_scale: v.emission_scale.unwrap_or(1.0),
            voxels,
        })
    });

    let env_json = parsed.environment.unwrap_or_default();
    let default_env = EnvironmentSettings::default();
    let environment = EnvironmentSettings {
        sky_color: env_json.sky_color.unwrap_or([
            env_json.sky_red.unwrap_or(default_env.sky_color[0]),
            env_json.sky_green.unwrap_or(default_env.sky_color[1]),
            env_json.sky_blue.unwrap_or(default_env.sky_color[2]),
        ]),
        ground_color: env_json.ground_color.unwrap_or([
            env_json.ground_red.unwrap_or(default_env.ground_color[0]),
            env_json.ground_green.unwrap_or(default_env.ground_color[1]),
            env_json.ground_blue.unwrap_or(default_env.ground_color[2]),
        ]),
        sun_direction: env_json.sun_direction.unwrap_or(default_env.sun_direction),
        sun_color: env_json.sun_color.unwrap_or(default_env.sun_color),
        sun_angular_radius_deg: 2.0,
        is_uniform_furnace: env_json.is_uniform_furnace.unwrap_or(false),
        exposure: env_json.exposure.unwrap_or(1.0),
    };

    let cam_json = parsed.camera.unwrap_or_default();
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
        fov_degrees: cam_json.fov_degrees.unwrap_or(40.0),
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
// Built-in Automated Visual Lab (`--reference-lab`) & `--render-scene`
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct LabSummaryReport {
    width: u32,
    height: u32,
    samples: u32,
    bvh_cpu_verification_matched: usize,
    bvh_cpu_verification_mismatched: usize,
    white_furnace_energy_passed: bool,
    scenes: Vec<RenderMetrics>,
}

pub fn run_reference_lab(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    output_dir: &Path,
    width: u32,
    height: u32,
    samples: u32,
) -> Result<()> {
    std::fs::create_dir_all(output_dir)?;
    let engine = PathTracerEngine::new(device);
    let accum_buf = engine.create_accum_buffer(device, width, height);

    let lab_scenes = [
        ("white-furnace", build_white_furnace_scene(), 10u32),
        ("cornell-box", build_cornell_box_scene(), 10u32),
        ("pine-needles-leaf", build_pine_needles_leaf_scene(), 8u32),
        ("campfire-wet-granite", build_campfire_wet_granite_scene(), 8u32),
    ];

    // Quick deterministic CPU BVH oracle sanity check on Cornell Box before GPU lab
    let cornell_bvh = lab_scenes[1].1.build_bvh();
    let test_rays: Vec<(Vec3, Vec3)> = (0..64)
        .map(|i| {
            let fx = ((i % 8) as f32 / 7.0) * 1.4 - 0.7;
            let fy = ((i / 8) as f32 / 7.0) * 1.4 - 0.7;
            (Vec3::new(0.0, 1.0, 3.0), Vec3::new(fx, fy, -1.8).normalize())
        })
        .collect();
    let (bvh_matched, bvh_mismatched) = crate::bvh::verify_bvh_against_bruteforce(
        &cornell_bvh,
        &lab_scenes[1].1.triangles,
        &lab_scenes[1].1.analytic_prims,
        &test_rays,
    );

    let mut results = Vec::new();
    let mut white_furnace_passed = false;

    for (slug, scene, max_bounces) in &lab_scenes {
        let gpu_scene = GpuSceneBuffers::upload(device, queue, scene);
        let gpu_ms = engine.render_into_accum(
            device,
            queue,
            scene,
            &gpu_scene,
            &accum_buf,
            width,
            height,
            samples,
            *max_bounces,
            [0, 0, width, height],
            true,
        )?;
        let hdr_linear = engine.readback_accum_linear(device, queue, &accum_buf, width, height)?;

        let png_path = output_dir.join(format!("{slug}.png"));
        let hdr_path = output_dir.join(format!("{slug}.hdr"));
        let metrics = save_hdr_and_png(
            &hdr_linear,
            width,
            height,
            scene.environment.exposure,
            &png_path,
            &hdr_path,
            slug,
            "reference",
            samples,
            gpu_ms,
            gpu_scene.bvh_node_count,
            scene.triangles.len(),
            scene.analytic_prims.len(),
        )?;

        if *slug == "white-furnace" {
            white_furnace_passed = metrics.energy_conservation_passed;
        }
        println!(
            "reference-lab {:22} | {:7.1} ms | mean_luma={:.4} | max_err_1={:.4} | nan={} | -> {}",
            slug,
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
        bvh_cpu_verification_matched: bvh_matched,
        bvh_cpu_verification_mismatched: bvh_mismatched,
        white_furnace_energy_passed: white_furnace_passed,
        scenes: results,
    };
    let report_path = output_dir.join("lab-metrics.json");
    std::fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
    println!(
        "reference-lab summary written to {} (white_furnace_passed={}, bvh_oracle={}/{})",
        report_path.display(),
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

    let engine = PathTracerEngine::new(device);
    let gpu_scene = GpuSceneBuffers::upload(device, queue, &scene);
    let accum_buf = engine.create_accum_buffer(device, width, height);
    let gpu_ms = engine.render_into_accum(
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
        mode,
        effective_samples,
        gpu_ms,
        gpu_scene.bvh_node_count,
        scene.triangles.len(),
        scene.analytic_prims.len(),
    )?;
    std::fs::write(&metrics_path, serde_json::to_string_pretty(&metrics)?)?;
    println!(
        "render-scene [{}] {} ({} spp) | {:7.1} ms -> {}",
        mode,
        scene.scene_name,
        effective_samples,
        gpu_ms,
        output_png.display()
    );
    Ok(())
}
