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

const HYBRID_WGSL: &str = r#"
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

struct GBufferPixel {
    pos_t: vec4<f32>,       // xyz = world_pos, w = hit_t (0 = miss)
    norm_mat: vec4<f32>,    // xyz = shading_normal, w = f32(material_index)
    motion_obj: vec4<f32>,  // xy = motion_uv, z = f32(object_id), w = roughness
    albedo_flag: vec4<f32>, // xyz = demod_albedo, w = bypass_demod (1.0 = glass/mirror/emissive/sky)
}

struct RestirPixel {
    curr_reservoir: vec4<f32>, // x = light_idx_f32, y = w_sum, z = M, w = W_out
    prev_reservoir: vec4<f32>, // promoted from curr_reservoir in temporal pass
    noisy_radiance: vec4<f32>, // xyz = direct + 1-bounce GI HDR, w = 1.0
}

struct HybridUniforms {
    cam_origin_fov: vec4<f32>,
    cam_forward_aspect: vec4<f32>,
    cam_right_pad: vec4<f32>,
    cam_up_pad: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    viewport_frame: vec4<u32>,
    counts_flags: vec4<u32>,
    sky_color_sun_rad: vec4<f32>,
    ground_color_pad: vec4<f32>,
    sun_dir_enabled: vec4<f32>,
    sun_color_exposure: vec4<f32>,
}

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
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
}

fn luma_of(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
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

fn ggx_g1(cos_theta: f32, alpha: f32) -> f32 {
    let ct = max(cos_theta, 1e-4);
    let tan2 = (1.0 - ct * ct) / (ct * ct);
    return 1.0 / (1.0 + 0.5 * (sqrt(1.0 + alpha * alpha * tan2) - 1.0));
}

fn eval_brdf_simple(
    n: vec3<f32>,
    wo: vec3<f32>,
    wi: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ior: f32,
) -> vec3<f32> {
    let nol = max(dot(n, wi), 0.0);
    if (nol <= 1e-5) {
        return vec3<f32>(0.0);
    }
    let nov = max(dot(n, wo), 1e-4);
    let h = normalize(wo + wi);
    let noh = max(dot(n, h), 1e-4);
    let voh = max(dot(wo, h), 1e-4);
    let alpha = max(roughness * roughness, 0.004);
    let f0_d = pow((ior - 1.0) / max(ior + 1.0, 1e-4), 2.0);
    let f0 = mix(vec3<f32>(f0_d), albedo, metallic);
    let f = fresnel_schlick(voh, f0);
    let spec = f * ggx_d(noh, alpha) * ggx_g1(nol, alpha) * ggx_g1(nov, alpha) / max(4.0 * nov * nol, 1e-4);
    let diff = (vec3<f32>(1.0) - f) * (1.0 - metallic) * albedo * INV_PI;
    return (diff + spec) * nol;
}

fn eval_env(u: HybridUniforms, rd: vec3<f32>) -> vec3<f32> {
    if (u.counts_flags.y == 1u) {
        return u.sky_color_sun_rad.xyz;
    }
    let t = clamp(0.5 * (rd.y + 1.0), 0.0, 1.0);
    var env = mix(u.ground_color_pad.xyz, u.sky_color_sun_rad.xyz, smoothstep(0.0, 0.65, t));
    if (u.sun_dir_enabled.w > 0.5) {
        let sun_d = normalize(u.sun_dir_enabled.xyz);
        let ca = dot(rd, sun_d);
        if (ca >= u.sky_color_sun_rad.w) {
            env = env + u.sun_color_exposure.xyz * 20.0;
        }
    }
    return env;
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

struct HitInfo {
    t: f32,
    normal: vec3<f32>,
    material_index: u32,
    object_id: u32,
    hit: u32,
}

// Pass 1 bindings (G-Buffer Visibility)
@group(0) @binding(0) var<uniform> u_rt: HybridUniforms;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<GpuBvhNode>;
@group(0) @binding(2) var<storage, read> prim_refs: array<GpuPrimitiveRef>;
@group(0) @binding(3) var<storage, read> triangles: array<GpuTriangle>;
@group(0) @binding(4) var<storage, read> analytic_prims: array<GpuAnalyticPrim>;
@group(0) @binding(5) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(6) var<storage, read_write> gbuf_out: array<GBufferPixel>;

fn trace_bvh(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> HitInfo {
    var best: HitInfo;
    best.t = t_max;
    best.normal = vec3<f32>(0.0, 1.0, 0.0);
    best.material_index = 0u;
    best.object_id = 0u;
    best.hit = 0u;

    let inv_rd = vec3<f32>(
        select(1e12, 1.0 / rd.x, abs(rd.x) > 1e-9),
        select(1e12, 1.0 / rd.y, abs(rd.y) > 1e-9),
        select(1e12, 1.0 / rd.z, abs(rd.z) > 1e-9)
    );

    var stack: array<u32, 64>;
    var sp = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node = bvh_nodes[stack[sp]];
        if (intersect_aabb(ro, inv_rd, node.bounds_min, node.bounds_max, t_min, best.t) >= 1e29) {
            continue;
        }
        if (node.prim_count > 0u) {
            let first = node.left_first;
            for (var i = 0u; i < node.prim_count; i = i + 1u) {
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
                                    let n = normalize(tri.n0 * w_b + tri.n1 * max(u_b, 0.0) + tri.n2 * max(v_b, 0.0));
                                    best.t = t;
                                    best.normal = select(-n, n, dot(rd, n) < 0.0);
                                    best.material_index = tri.material_index;
                                    best.object_id = tri.object_id;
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
                            let n = normalize((ro + rd * t) - sp_p.p0);
                            best.t = t;
                            best.normal = select(-n, n, dot(rd, n) < 0.0);
                            best.material_index = sp_p.material_index;
                            best.object_id = sp_p.object_id;
                            best.hit = 1u;
                        }
                    }
                } else {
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
                                    let axis_pt = cv.p0 + ba * clamp(y / baba, 0.0, 1.0);
                                    let n = normalize((ro + rd * t) - axis_pt);
                                    best.t = t;
                                    best.normal = select(-n, n, dot(rd, n) < 0.0);
                                    best.material_index = cv.material_index;
                                    best.object_id = cv.object_id;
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
            let hl = tl < 1e29;
            let hr = tr < 1e29;
            if (hl && hr) {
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
            } else if (hl && sp < 64u) {
                stack[sp] = left;
                sp = sp + 1u;
            } else if (hr && sp < 64u) {
                stack[sp] = right;
                sp = sp + 1u;
            }
        }
    }
    return best;
}

@compute @workgroup_size(8, 8, 1)
fn cs_gbuffer_visibility(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u_rt.viewport_frame.x;
    let height = u_rt.viewport_frame.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    let idx = gid.y * width + gid.x;
    let frame = u_rt.viewport_frame.z;
    var seed = pcg_hash(idx * 17u + frame * 977u + 13u);
    let jx = rand_f32(&seed);
    let jy = rand_f32(&seed);

    let uv = vec2<f32>((f32(gid.x) + jx) / f32(width), (f32(gid.y) + jy) / f32(height));
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;

    let ro = u_rt.cam_origin_fov.xyz;
    let tan_fov = u_rt.cam_origin_fov.w;
    let aspect = u_rt.cam_forward_aspect.w;
    let rd = normalize(
        u_rt.cam_forward_aspect.xyz
            + u_rt.cam_right_pad.xyz * (ndc_x * aspect * tan_fov)
            + u_rt.cam_up_pad.xyz * (ndc_y * tan_fov)
    );

    let hit = trace_bvh(ro, rd, 1e-4, 1e6);
    var px: GBufferPixel;
    if (hit.hit == 0u) {
        px.pos_t = vec4<f32>(rd, 0.0);
        px.norm_mat = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        px.motion_obj = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        px.albedo_flag = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    } else {
        let wp = ro + rd * hit.t;
        let prev_clip = u_rt.prev_view_proj * vec4<f32>(wp, 1.0);
        var motion = vec2<f32>(0.0, 0.0);
        if (abs(prev_clip.w) > 1e-5) {
            let prev_ndc = prev_clip.xy / prev_clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            motion = prev_uv - uv;
        }
        let mat = materials[hit.material_index];
        let wetness = clamp(mat.environment_state.x, 0.0, 1.0);
        let porosity = clamp(mat.environment_state.y, 0.0, 1.0);
        let albedo = mat.base_color_roughness.xyz * (1.0 - 0.55 * wetness * porosity);
        let roughness = clamp(mat.base_color_roughness.w * (1.0 - 0.65 * wetness), 0.02, 1.0);
        let metallic = clamp(mat.emission_metallic.w, 0.0, 1.0);
        let transmission = clamp(mat.optics.y, 0.0, 1.0);
        let em_sum = (mat.emission_metallic.x + mat.emission_metallic.y + mat.emission_metallic.z) * max(mat.flags_and_extra.y, 0.0);
        let is_diffuse_demod = (transmission < 0.05) && (metallic < 0.5) && (em_sum < 1e-4) && (roughness > 0.12);

        px.pos_t = vec4<f32>(wp, hit.t);
        px.norm_mat = vec4<f32>(hit.normal, f32(hit.material_index));
        px.motion_obj = vec4<f32>(motion.x, motion.y, f32(hit.object_id), roughness);
        if (is_diffuse_demod) {
            px.albedo_flag = vec4<f32>(max(albedo, vec3<f32>(0.03)), 0.0);
        } else {
            px.albedo_flag = vec4<f32>(1.0, 1.0, 1.0, 1.0);
        }
    }
    gbuf_out[idx] = px;
}
"#;

const RESTIR_WGSL: &str = r#"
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

struct GBufferPixel {
    pos_t: vec4<f32>,
    norm_mat: vec4<f32>,
    motion_obj: vec4<f32>,
    albedo_flag: vec4<f32>,
}

struct RestirPixel {
    curr_reservoir: vec4<f32>,
    prev_reservoir: vec4<f32>,
    noisy_radiance: vec4<f32>,
}

struct HybridUniforms {
    cam_origin_fov: vec4<f32>,
    cam_forward_aspect: vec4<f32>,
    cam_right_pad: vec4<f32>,
    cam_up_pad: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    viewport_frame: vec4<u32>,
    counts_flags: vec4<u32>,
    sky_color_sun_rad: vec4<f32>,
    ground_color_pad: vec4<f32>,
    sun_dir_enabled: vec4<f32>,
    sun_color_exposure: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: HybridUniforms;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<GpuBvhNode>;
@group(0) @binding(2) var<storage, read> prim_refs: array<GpuPrimitiveRef>;
@group(0) @binding(3) var<storage, read> triangles: array<GpuTriangle>;
@group(0) @binding(4) var<storage, read> analytic_prims: array<GpuAnalyticPrim>;
@group(0) @binding(5) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(6) var<storage, read> emissive_lights: array<GpuEmissiveLight>;
@group(0) @binding(7) var<storage, read> gbuf_pixels: array<GBufferPixel>;
@group(0) @binding(8) var<storage, read_write> restir_pixels: array<RestirPixel>;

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
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
}

fn luma_of(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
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

fn ggx_g1(cos_theta: f32, alpha: f32) -> f32 {
    let ct = max(cos_theta, 1e-4);
    let tan2 = (1.0 - ct * ct) / (ct * ct);
    return 1.0 / (1.0 + 0.5 * (sqrt(1.0 + alpha * alpha * tan2) - 1.0));
}

fn eval_brdf(
    n: vec3<f32>,
    wo: vec3<f32>,
    wi: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ior: f32,
) -> vec3<f32> {
    let nol = max(dot(n, wi), 0.0);
    if (nol <= 1e-5) {
        return vec3<f32>(0.0);
    }
    let nov = max(dot(n, wo), 1e-4);
    let h = normalize(wo + wi);
    let noh = max(dot(n, h), 1e-4);
    let voh = max(dot(wo, h), 1e-4);
    let alpha = max(roughness * roughness, 0.004);
    let f0_d = pow((ior - 1.0) / max(ior + 1.0, 1e-4), 2.0);
    let f0 = mix(vec3<f32>(f0_d), albedo, metallic);
    let f = fresnel_schlick(voh, f0);
    let spec = f * ggx_d(noh, alpha) * ggx_g1(nol, alpha) * ggx_g1(nov, alpha) / max(4.0 * nov * nol, 1e-4);
    let diff = (vec3<f32>(1.0) - f) * (1.0 - metallic) * albedo * INV_PI;
    return (diff + spec) * nol;
}

fn eval_env(rd: vec3<f32>) -> vec3<f32> {
    if (u.counts_flags.y == 1u) {
        return u.sky_color_sun_rad.xyz;
    }
    let t = clamp(0.5 * (rd.y + 1.0), 0.0, 1.0);
    var env = mix(u.ground_color_pad.xyz, u.sky_color_sun_rad.xyz, smoothstep(0.0, 0.65, t));
    if (u.sun_dir_enabled.w > 0.5) {
        let sun_d = normalize(u.sun_dir_enabled.xyz);
        let ca = dot(rd, sun_d);
        if (ca >= u.sky_color_sun_rad.w) {
            env = env + u.sun_color_exposure.xyz * 20.0;
        }
    }
    return env;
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

struct HitInfo {
    t: f32,
    normal: vec3<f32>,
    material_index: u32,
    hit: u32,
}

fn trace_bvh(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> HitInfo {
    var best: HitInfo;
    best.t = t_max;
    best.normal = vec3<f32>(0.0, 1.0, 0.0);
    best.material_index = 0u;
    best.hit = 0u;

    let inv_rd = vec3<f32>(
        select(1e12, 1.0 / rd.x, abs(rd.x) > 1e-9),
        select(1e12, 1.0 / rd.y, abs(rd.y) > 1e-9),
        select(1e12, 1.0 / rd.z, abs(rd.z) > 1e-9)
    );
    var stack: array<u32, 64>;
    var sp = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node = bvh_nodes[stack[sp]];
        if (intersect_aabb(ro, inv_rd, node.bounds_min, node.bounds_max, t_min, best.t) >= 1e29) {
            continue;
        }
        if (node.prim_count > 0u) {
            let first = node.left_first;
            for (var i = 0u; i < node.prim_count; i = i + 1u) {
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
                                    let n = normalize(tri.n0 * w_b + tri.n1 * max(u_b, 0.0) + tri.n2 * max(v_b, 0.0));
                                    best.t = t;
                                    best.normal = select(-n, n, dot(rd, n) < 0.0);
                                    best.material_index = tri.material_index;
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
                            let n = normalize((ro + rd * t) - sp_p.p0);
                            best.t = t;
                            best.normal = select(-n, n, dot(rd, n) < 0.0);
                            best.material_index = sp_p.material_index;
                            best.hit = 1u;
                        }
                    }
                }
            }
        } else {
            let left = node.left_first;
            let right = left + 1u;
            let tl = intersect_aabb(ro, inv_rd, bvh_nodes[left].bounds_min, bvh_nodes[left].bounds_max, t_min, best.t);
            let tr = intersect_aabb(ro, inv_rd, bvh_nodes[right].bounds_min, bvh_nodes[right].bounds_max, t_min, best.t);
            let hl = tl < 1e29;
            let hr = tr < 1e29;
            if (hl && hr && sp + 2u <= 64u) {
                if (tl < tr) {
                    stack[sp] = right;
                    stack[sp + 1u] = left;
                } else {
                    stack[sp] = left;
                    stack[sp + 1u] = right;
                }
                sp = sp + 2u;
            } else if (hl && sp < 64u) {
                stack[sp] = left;
                sp = sp + 1u;
            } else if (hr && sp < 64u) {
                stack[sp] = right;
                sp = sp + 1u;
            }
        }
    }
    return best;
}

fn sample_light_point(l_idx: u32, u1: f32, u2: f32) -> mat3x3<f32> {
    // Returns col0 = pos, col1 = normal, col2 = vec3(area, 0, 0)
    let light = emissive_lights[l_idx];
    var lp = light.p0;
    var ln = vec3<f32>(0.0, -1.0, 0.0);
    if (light.light_type == 0u) {
        let su0 = sqrt(max(u1, 0.0));
        let b0 = 1.0 - su0;
        let b1 = u2 * su0;
        let b2 = 1.0 - b0 - b1;
        lp = light.p0 * b0 + light.p1 * b1 + light.p2 * b2;
        ln = normalize(cross(light.p1 - light.p0, light.p2 - light.p0));
    } else {
        let z = 1.0 - 2.0 * u1;
        let rs = sqrt(max(0.0, 1.0 - z * z));
        let phi = TWO_PI * u2;
        ln = vec3<f32>(rs * cos(phi), rs * sin(phi), z);
        lp = light.p0 + ln * light.radius;
    }
    return mat3x3<f32>(lp, ln, vec3<f32>(light.area, 0.0, 0.0));
}

fn shade_secondary_hit(
    ro: vec3<f32>,
    rd: vec3<f32>,
    hit: HitInfo,
    seed: ptr<function, u32>,
    allow_indirect: bool,
) -> vec3<f32> {
    let bm = materials[hit.material_index];
    let bp = ro + rd * hit.t;
    let bn = hit.normal;
    let b_wet = clamp(bm.environment_state.x, 0.0, 1.0);
    let b_por = clamp(bm.environment_state.y, 0.0, 1.0);
    let b_alb = bm.base_color_roughness.xyz * (1.0 - 0.55 * b_wet * b_por);
    var b_rad = bm.emission_metallic.xyz * max(bm.flags_and_extra.y, 0.0);

    let num_lights = u.counts_flags.x;
    if (num_lights > 0u) {
        let bl = min(u32(rand_f32(seed) * f32(num_lights)), num_lights - 1u);
        let lp_info = sample_light_point(bl, rand_f32(seed), rand_f32(seed));
        let to_l = lp_info[0] - bp;
        let d2 = max(dot(to_l, to_l), 1e-5);
        let dist = sqrt(d2);
        let l_dir = to_l / dist;
        let nol = max(dot(bn, l_dir), 0.0);
        let cos_l = abs(dot(lp_info[1], -l_dir));
        if (nol > 1e-4 && cos_l > 1e-4) {
            let sh = trace_bvh(bp + bn * 4e-4, l_dir, 1e-4, dist - 8e-4);
            if (sh.hit == 0u) {
                b_rad = b_rad + b_alb * INV_PI * nol * emissive_lights[bl].emission * (lp_info[2].x * cos_l * f32(num_lights) / d2);
            }
        }
    }

    if (u.sun_dir_enabled.w > 0.5) {
        let sun_d = normalize(u.sun_dir_enabled.xyz);
        let nol = max(dot(bn, sun_d), 0.0);
        if (nol > 1e-4) {
            let sh = trace_bvh(bp + bn * 4e-4, sun_d, 1e-4, 1e5);
            if (sh.hit == 0u) {
                b_rad = b_rad + b_alb * INV_PI * nol * u.sun_color_exposure.xyz;
            }
        }
    }

    if (allow_indirect) {
        let onb = make_onb(bn);
        let gi_rd = normalize(onb * sample_cosine_hemisphere(rand_f32(seed), rand_f32(seed)));
        let gi_h = trace_bvh(bp + bn * 4e-4, gi_rd, 1e-4, 1e5);
        if (gi_h.hit == 0u) {
            b_rad = b_rad + b_alb * eval_env(gi_rd);
        } else {
            let gm = materials[gi_h.material_index];
            let gp = (bp + bn * 4e-4) + gi_rd * gi_h.t;
            let gn = gi_h.normal;
            var g_rad = gm.emission_metallic.xyz * max(gm.flags_and_extra.y, 0.0);
            if (num_lights > 0u) {
                let gl = min(u32(rand_f32(seed) * f32(num_lights)), num_lights - 1u);
                let lp2 = sample_light_point(gl, rand_f32(seed), rand_f32(seed));
                let to_l2 = lp2[0] - gp;
                let d2_2 = max(dot(to_l2, to_l2), 1e-5);
                let dist2 = sqrt(d2_2);
                let l_dir2 = to_l2 / dist2;
                let nol2 = max(dot(gn, l_dir2), 0.0);
                let cos_l2 = abs(dot(lp2[1], -l_dir2));
                if (nol2 > 1e-4 && cos_l2 > 1e-4) {
                    let sh2 = trace_bvh(gp + gn * 4e-4, l_dir2, 1e-4, dist2 - 8e-4);
                    if (sh2.hit == 0u) {
                        g_rad = g_rad + gm.base_color_roughness.xyz * INV_PI * nol2 * emissive_lights[gl].emission * (lp2[2].x * cos_l2 * f32(num_lights) / d2_2);
                    }
                }
            }
            b_rad = b_rad + b_alb * min(g_rad, vec3<f32>(10.0));
        }
    }

    return min(b_rad, vec3<f32>(16.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_restir_di_gi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.viewport_frame.x;
    let height = u.viewport_frame.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    let idx = gid.y * width + gid.x;
    let frame = u.viewport_frame.z;
    var seed = pcg_hash(idx * 3571u + frame * 7919u + 104729u);

    let g = gbuf_pixels[idx];
    if (g.pos_t.w <= 0.0) {
        let env_c = eval_env(normalize(g.pos_t.xyz));
        restir_pixels[idx].curr_reservoir = vec4<f32>(0.0);
        restir_pixels[idx].noisy_radiance = vec4<f32>(env_c, 1.0);
        return;
    }

    let wp = g.pos_t.xyz;
    let n = normalize(g.norm_mat.xyz);
    let mat_idx = u32(g.norm_mat.w + 0.5);
    let mat = materials[mat_idx];
    let wo = normalize(u.cam_origin_fov.xyz - wp);

    let wetness = clamp(mat.environment_state.x, 0.0, 1.0);
    let porosity = clamp(mat.environment_state.y, 0.0, 1.0);
    let albedo = mat.base_color_roughness.xyz * (1.0 - 0.55 * wetness * porosity);
    let roughness = clamp(mat.base_color_roughness.w * (1.0 - 0.65 * wetness), 0.02, 1.0);
    let metallic = clamp(mat.emission_metallic.w, 0.0, 1.0);
    let ior = max(mat.optics.x, 1.0);
    let transmission = clamp(mat.optics.y, 0.0, 1.0);

    var radiance = mat.emission_metallic.xyz * max(mat.flags_and_extra.y, 0.0);
    let num_lights = u.counts_flags.x;

    // Genuine Snell dielectric glass refraction + Fresnel reflection blend for transmissive surfaces
    if (transmission > 0.05) {
        let cos_i = max(dot(n, wo), 0.0);
        let eta_in = 1.0 / ior;
        let f_r = fresnel_dielectric(cos_i, eta_in);

        // Specular Fresnel reflection ray
        let refl_rd = normalize(reflect(-wo, n));
        let refl_ro = wp + n * 5e-4;
        let refl_h = trace_bvh(refl_ro, refl_rd, 1e-4, 1e5);
        var refl_rad = eval_env(refl_rd);
        if (refl_h.hit != 0u) {
            refl_rad = shade_secondary_hit(refl_ro, refl_rd, refl_h, &seed, true);
        }

        // Refracted Snell transmission ray (entry + exit for solids, direct for thin sheets, TIR bounce)
        var refr_rad = refl_rad;
        let in_rd_raw = refract(-wo, n, eta_in);
        if (dot(in_rd_raw, in_rd_raw) > 1e-5) {
            let in_rd = normalize(in_rd_raw);
            let in_ro = wp - n * 5e-4;
            let exit_h = trace_bvh(in_ro, in_rd, 2e-3, 1e5);
            if (exit_h.hit == 0u) {
                refr_rad = eval_env(in_rd);
            } else if (exit_h.material_index == mat_idx) {
                let exit_p = in_ro + in_rd * exit_h.t;
                let out_n = exit_h.normal;
                let out_rd_raw = refract(in_rd, out_n, ior);
                if (dot(out_rd_raw, out_rd_raw) > 1e-5) {
                    let bg_rd = normalize(out_rd_raw);
                    let bg_ro = exit_p - out_n * 5e-4;
                    let bg_h = trace_bvh(bg_ro, bg_rd, 1e-4, 1e5);
                    if (bg_h.hit == 0u) {
                        refr_rad = eval_env(bg_rd);
                    } else {
                        refr_rad = shade_secondary_hit(bg_ro, bg_rd, bg_h, &seed, true);
                    }
                } else {
                    // Total internal reflection inside solid -> second bounce exit
                    let tir_rd = normalize(reflect(in_rd, out_n));
                    let tir_ro = exit_p + out_n * 5e-4;
                    let exit2 = trace_bvh(tir_ro, tir_rd, 2e-3, 1e5);
                    if (exit2.hit != 0u) {
                        let p2 = tir_ro + tir_rd * exit2.t;
                        let out2 = refract(tir_rd, exit2.normal, ior);
                        if (dot(out2, out2) > 1e-5) {
                            let bg_rd = normalize(out2);
                            let bg_ro = p2 - exit2.normal * 5e-4;
                            let bg_h = trace_bvh(bg_ro, bg_rd, 1e-4, 1e5);
                            if (bg_h.hit == 0u) {
                                refr_rad = eval_env(bg_rd);
                            } else {
                                refr_rad = shade_secondary_hit(bg_ro, bg_rd, bg_h, &seed, false);
                            }
                        } else {
                            refr_rad = refl_rad;
                        }
                    } else {
                        refr_rad = eval_env(tir_rd);
                    }
                }
            } else {
                refr_rad = shade_secondary_hit(in_ro, in_rd, exit_h, &seed, true);
            }
            refr_rad = refr_rad * mix(vec3<f32>(1.0), albedo, 0.15);
        }

        let glass_rad = mix(refr_rad, refl_rad, f_r);
        if (transmission >= 0.95) {
            restir_pixels[idx].curr_reservoir = vec4<f32>(0.0);
            restir_pixels[idx].noisy_radiance = vec4<f32>(max(radiance + glass_rad, vec3<f32>(0.0)), 1.0);
            return;
        }
        radiance = radiance + glass_rad * transmission;
    }

    let opaque_weight = clamp(1.0 - transmission, 0.0, 1.0);

    // ReSTIR DI: M=4 candidate RIS + temporal reservoir reuse
    var res_light = 0u;
    var res_w_sum = 0.0;
    var res_m = 0.0;
    var res_u1 = 0.5;
    var res_u2 = 0.5;
    var res_phat = 0.0;

    if (num_lights > 0u && opaque_weight > 0.01) {
        let p_src = 1.0 / f32(num_lights);
        for (var c = 0u; c < 4u; c = c + 1u) {
            let cand_l = min(u32(rand_f32(&seed) * f32(num_lights)), num_lights - 1u);
            let su1 = rand_f32(&seed);
            let su2 = rand_f32(&seed);
            let lp_info = sample_light_point(cand_l, su1, su2);
            let to_l = lp_info[0] - wp;
            let d2 = max(dot(to_l, to_l), 1e-5);
            let l_dir = to_l / sqrt(d2);
            let cos_l = abs(dot(lp_info[1], -l_dir));
            let brdf = eval_brdf(n, wo, l_dir, albedo, roughness, metallic, ior);
            let light_e = emissive_lights[cand_l].emission;
            let contrib = brdf * light_e * (lp_info[2].x * cos_l / d2);
            let p_hat = luma_of(contrib);
            let w_i = p_hat / max(p_src, 1e-6);
            res_w_sum = res_w_sum + w_i;
            res_m = res_m + 1.0;
            if (rand_f32(&seed) * max(res_w_sum, 1e-8) < w_i) {
                res_light = cand_l;
                res_u1 = su1;
                res_u2 = su2;
                res_phat = p_hat;
            }
        }

        // Temporal reservoir reuse from previous frame via motion vectors
        if (u.viewport_frame.w == 0u) {
            let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(width), (f32(gid.y) + 0.5) / f32(height));
            let prev_uv = uv + g.motion_obj.xy;
            if (prev_uv.x >= 0.0 && prev_uv.x < 1.0 && prev_uv.y >= 0.0 && prev_uv.y < 1.0) {
                let px_p = min(u32(prev_uv.x * f32(width)), width - 1u);
                let py_p = min(u32(prev_uv.y * f32(height)), height - 1u);
                let prev_res = restir_pixels[py_p * width + px_p].prev_reservoir;
                if (prev_res.z > 0.0 && prev_res.w > 0.0) {
                    let prev_m = min(prev_res.z, 20.0);
                    let prev_l = min(u32(prev_res.x + 0.5), num_lights - 1u);
                    let su1 = rand_f32(&seed);
                    let su2 = rand_f32(&seed);
                    let lp_info = sample_light_point(prev_l, su1, su2);
                    let to_l = lp_info[0] - wp;
                    let d2 = max(dot(to_l, to_l), 1e-5);
                    let l_dir = to_l / sqrt(d2);
                    let cos_l = abs(dot(lp_info[1], -l_dir));
                    let brdf = eval_brdf(n, wo, l_dir, albedo, roughness, metallic, ior);
                    let p_hat_prev = luma_of(brdf * emissive_lights[prev_l].emission * (lp_info[2].x * cos_l / d2));
                    let w_prev = p_hat_prev * prev_res.w * prev_m;
                    res_w_sum = res_w_sum + w_prev;
                    res_m = res_m + prev_m;
                    if (rand_f32(&seed) * max(res_w_sum, 1e-8) < w_prev) {
                        res_light = prev_l;
                        res_u1 = su1;
                        res_u2 = su2;
                        res_phat = p_hat_prev;
                    }
                }
            }
        }

        let big_w = select(0.0, res_w_sum / max(res_m * res_phat, 1e-6), res_phat > 1e-6);
        if (big_w > 0.0) {
            let lp_info = sample_light_point(res_light, res_u1, res_u2);
            let to_l = lp_info[0] - wp;
            let d2 = max(dot(to_l, to_l), 1e-5);
            let dist = sqrt(d2);
            let l_dir = to_l / dist;
            let vis = trace_bvh(wp + n * 4e-4, l_dir, 1e-4, dist - 8e-4);
            if (vis.hit == 0u) {
                let cos_l = abs(dot(lp_info[1], -l_dir));
                let brdf = eval_brdf(n, wo, l_dir, albedo, roughness, metallic, ior);
                let direct_c = brdf * emissive_lights[res_light].emission * (lp_info[2].x * cos_l / d2) * big_w;
                radiance = radiance + min(direct_c, vec3<f32>(16.0)) * opaque_weight;
            }
        }
        restir_pixels[idx].curr_reservoir = vec4<f32>(f32(res_light), res_w_sum, min(res_m, 20.0), big_w);
    } else {
        restir_pixels[idx].curr_reservoir = vec4<f32>(0.0);
    }

    // Direct sunlight NEE for outdoor real-time scenes
    if (u.sun_dir_enabled.w > 0.5 && opaque_weight > 0.01) {
        let sun_d = normalize(u.sun_dir_enabled.xyz);
        if (dot(n, sun_d) > 1e-4) {
            let vis = trace_bvh(wp + n * 4e-4, sun_d, 1e-4, 1e5);
            if (vis.hit == 0u) {
                let brdf = eval_brdf(n, wo, sun_d, albedo, roughness, metallic, ior);
                radiance = radiance + brdf * u.sun_color_exposure.xyz * opaque_weight;
            }
        }
    }

    // 1-Bounce Indirect GI + Metallic Reflection ray
    if (opaque_weight > 0.01) {
        let sec_ro = wp + n * 4e-4;
        var sec_rd = n;
        var sec_weight = albedo;
        if (metallic > 0.5 || roughness < 0.2) {
            let refl = reflect(-wo, n);
            let onb_r = make_onb(refl);
            let jitter = sample_cosine_hemisphere(rand_f32(&seed), rand_f32(&seed));
            sec_rd = normalize(mix(refl, onb_r * jitter, roughness * roughness));
            sec_weight = mix(vec3<f32>(0.04), albedo, metallic);
        } else {
            let onb = make_onb(n);
            sec_rd = normalize(onb * sample_cosine_hemisphere(rand_f32(&seed), rand_f32(&seed)));
            sec_weight = albedo;
        }

        let bounce_hit = trace_bvh(sec_ro, sec_rd, 1e-4, 1e5);
        if (bounce_hit.hit == 0u) {
            radiance = radiance + sec_weight * eval_env(sec_rd) * opaque_weight;
        } else {
            let b_rad = shade_secondary_hit(sec_ro, sec_rd, bounce_hit, &seed, false);
            radiance = radiance + sec_weight * b_rad * opaque_weight;
        }
    }

    // Albedo-demodulate diffuse lighting before temporal accumulation + A-Trous denoising
    let demod_rad = max(radiance, vec3<f32>(0.0)) / max(g.albedo_flag.xyz, vec3<f32>(0.03));
    restir_pixels[idx].noisy_radiance = vec4<f32>(demod_rad, 1.0);
}
"#;

const SVGF_TEMPORAL_WGSL: &str = r#"
struct GBufferPixel {
    pos_t: vec4<f32>,
    norm_mat: vec4<f32>,
    motion_obj: vec4<f32>,
    albedo_flag: vec4<f32>,
}

struct RestirPixel {
    curr_reservoir: vec4<f32>,
    prev_reservoir: vec4<f32>,
    noisy_radiance: vec4<f32>,
}

struct HybridUniforms {
    cam_origin_fov: vec4<f32>,
    cam_forward_aspect: vec4<f32>,
    cam_right_pad: vec4<f32>,
    cam_up_pad: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    viewport_frame: vec4<u32>,
    counts_flags: vec4<u32>,
    sky_color_sun_rad: vec4<f32>,
    ground_color_pad: vec4<f32>,
    sun_dir_enabled: vec4<f32>,
    sun_color_exposure: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: HybridUniforms;
@group(0) @binding(1) var<storage, read> gbuf_curr: array<GBufferPixel>;
@group(0) @binding(2) var<storage, read> gbuf_prev: array<GBufferPixel>;
@group(0) @binding(3) var<storage, read_write> restir_pixels: array<RestirPixel>;
@group(0) @binding(4) var<storage, read> history_in: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> moments_in: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> history_out: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> moments_out: array<vec4<f32>>;

fn luma_of(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn cs_svgf_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.viewport_frame.x;
    let height = u.viewport_frame.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    let idx = gid.y * width + gid.x;
    let g = gbuf_curr[idx];
    let curr_rgb = restir_pixels[idx].noisy_radiance.xyz;
    // Promote reservoir for next frame's temporal ReSTIR reuse
    restir_pixels[idx].prev_reservoir = restir_pixels[idx].curr_reservoir;

    let curr_luma = luma_of(curr_rgb);
    var accum_rgb = curr_rgb;
    var history_len = 1.0;
    var m1 = curr_luma;
    var m2 = curr_luma * curr_luma;

    if (u.viewport_frame.w == 0u && g.pos_t.w > 0.0) {
        // Compute 3x3 neighborhood mean & stddev over matching object_id & demod class
        var n_sum = curr_rgb;
        var n_sq = curr_rgb * curr_rgb;
        var n_cnt = 1.0;
        let obj_c = g.motion_obj.z;
        let cls_c = g.albedo_flag.w;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                let nx = i32(gid.x) + dx;
                let ny = i32(gid.y) + dy;
                if (nx < 0 || ny < 0 || nx >= i32(width) || ny >= i32(height)) {
                    continue;
                }
                let nidx = u32(ny) * width + u32(nx);
                let gn = gbuf_curr[nidx];
                if (gn.pos_t.w > 0.0 && abs(gn.motion_obj.z - obj_c) < 0.5 && abs(gn.albedo_flag.w - cls_c) < 0.5) {
                    let c_n = restir_pixels[nidx].noisy_radiance.xyz;
                    n_sum = n_sum + c_n;
                    n_sq = n_sq + c_n * c_n;
                    n_cnt = n_cnt + 1.0;
                }
            }
        }
        let n_mean = n_sum / n_cnt;
        let n_var = max(n_sq / n_cnt - n_mean * n_mean, vec3<f32>(0.0));
        let n_sigma = sqrt(n_var);
        let clamp_min = max(n_mean - n_sigma * 1.5, vec3<f32>(0.0));
        let clamp_max = n_mean + n_sigma * 1.5;

        let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(width), (f32(gid.y) + 0.5) / f32(height));
        let prev_uv = uv + g.motion_obj.xy;
        if (prev_uv.x >= 0.0 && prev_uv.x < 1.0 && prev_uv.y >= 0.0 && prev_uv.y < 1.0) {
            let px_p = min(u32(prev_uv.x * f32(width)), width - 1u);
            let py_p = min(u32(prev_uv.y * f32(height)), height - 1u);
            let pidx = py_p * width + px_p;
            let gp = gbuf_prev[pidx];
            let depth_ok = gp.pos_t.w > 0.0 && abs(gp.pos_t.w - g.pos_t.w) / max(g.pos_t.w, 0.05) < 0.06;
            let norm_ok = dot(normalize(g.norm_mat.xyz), normalize(gp.norm_mat.xyz)) > 0.90;
            let obj_ok = abs(g.motion_obj.z - gp.motion_obj.z) < 0.5;
            if (depth_ok && norm_ok && obj_ok) {
                let prev_h = history_in[pidx];
                let prev_m = moments_in[pidx];
                history_len = min(prev_h.w + 1.0, 32.0);
                let min_alpha = select(0.06, 0.10, g.albedo_flag.w > 0.5);
                let alpha = max(min_alpha, 1.0 / history_len);
                let clamped_prev = clamp(prev_h.xyz, clamp_min, clamp_max);
                accum_rgb = mix(clamped_prev, curr_rgb, alpha);
                m1 = mix(prev_m.x, curr_luma, alpha);
                m2 = mix(prev_m.y, curr_luma * curr_luma, alpha);
            }
        }
    }

    let variance = max(0.0, m2 - m1 * m1);
    history_out[idx] = vec4<f32>(accum_rgb, history_len);
    moments_out[idx] = vec4<f32>(m1, m2, variance, g.pos_t.w);
}
"#;

const SVGF_ATROUS_WGSL: &str = r#"
struct GBufferPixel {
    pos_t: vec4<f32>,
    norm_mat: vec4<f32>,
    motion_obj: vec4<f32>,
    albedo_flag: vec4<f32>,
}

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

@group(0) @binding(0) var<uniform> u: AtrousUniforms;
@group(0) @binding(1) var<storage, read> gbuf: array<GBufferPixel>;
@group(0) @binding(2) var<storage, read> moments: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> color_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> color_out: array<vec4<f32>>;

fn luma_of(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn cs_svgf_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let center_c = color_in[idx];
    let g_c = gbuf[idx];
    if (g_c.pos_t.w <= 0.0) {
        color_out[idx] = vec4<f32>(center_c.xyz, 1.0);
        return;
    }

    // Preserve razor-sharp refractions, mirror reflections, and emitters without spatial smearing
    if (g_c.albedo_flag.w > 0.5) {
        color_out[idx] = vec4<f32>(center_c.xyz, 1.0);
        return;
    }

    let n_c = normalize(g_c.norm_mat.xyz);
    let z_c = g_c.pos_t.w;
    let obj_c = g_c.motion_obj.z;
    let l_c = luma_of(center_c.xyz);

    // 3x3 Gaussian-filtered spatial variance estimate for stable edge-stopping guidance
    var var_sum = moments[idx].z * 4.0;
    var var_w = 4.0;
    for (var vy = -1; vy <= 1; vy = vy + 1) {
        for (var vx = -1; vx <= 1; vx = vx + 1) {
            if (vx == 0 && vy == 0) {
                continue;
            }
            let mx = i32(gid.x) + vx;
            let my = i32(gid.y) + vy;
            if (mx >= 0 && my >= 0 && mx < i32(u.width) && my < i32(u.height)) {
                let gw = select(1.0, 2.0, vx == 0 || vy == 0);
                var_sum = var_sum + moments[u32(my) * u.width + u32(mx)].z * gw;
                var_w = var_w + gw;
            }
        }
    }
    let filtered_var = max(var_sum / max(var_w, 1.0), 1e-4);
    let sigma_l = sqrt(filtered_var) * u.phi_color;

    let step = i32(u.step_size);
    var w_kernel = array<f32, 3>(1.0, 2.0 / 3.0, 1.0 / 6.0);
    var sum_rgb = center_c.xyz;
    var sum_w = 1.0;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let nx = i32(gid.x) + dx * step;
            let ny = i32(gid.y) + dy * step;
            if (nx < 0 || ny < 0 || nx >= i32(u.width) || ny >= i32(u.height)) {
                continue;
            }
            let nidx = u32(ny) * u.width + u32(nx);
            let g_q = gbuf[nidx];
            if (g_q.pos_t.w <= 0.0 || abs(g_q.motion_obj.z - obj_c) > 0.5 || g_q.albedo_flag.w > 0.5) {
                continue;
            }
            let n_q = normalize(g_q.norm_mat.xyz);
            let w_n = pow(max(dot(n_c, n_q), 0.0), u.phi_normal);
            let w_z = exp(-abs(z_c - g_q.pos_t.w) / max(u.phi_depth * z_c, 1e-3));
            let c_q = color_in[nidx].xyz;
            let w_l = exp(-abs(l_c - luma_of(c_q)) / max(sigma_l, 0.06));
            let kw = w_kernel[u32(abs(dx))] * w_kernel[u32(abs(dy))];
            let w = kw * w_n * w_z * w_l;
            sum_rgb = sum_rgb + c_q * w;
            sum_w = sum_w + w;
        }
    }

    var filtered = sum_rgb / max(sum_w, 1e-5);
    if (u.remodulate_flag != 0u) {
        filtered = filtered * g_c.albedo_flag.xyz;
    }
    color_out[idx] = vec4<f32>(filtered, 1.0);
}
"#;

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
    let luma_frames: Vec<Vec<f32>> = frames_linear
        .iter()
        .map(|frame| {
            frame
                .iter()
                .map(|px| {
                    let srgb = acescg_tonemap_srgb(Vec3::new(px[0], px[1], px[2]), exposure);
                    (0.2126 * (srgb[0] as f32)
                        + 0.7152 * (srgb[1] as f32)
                        + 0.0722 * (srgb[2] as f32))
                        / 255.0
                })
                .collect()
        })
        .collect();

    let n_pix = luma_frames[0].len();
    if n_pix == 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut count = 0u64;
    for t in 1..(luma_frames.len() - 1) {
        let prev = &luma_frames[t - 1];
        let curr = &luma_frames[t];
        let next = &luma_frames[t + 1];
        for i in 0..n_pix {
            sum += ((prev[i] - 2.0 * curr[i] + next[i]).abs()) as f64;
            count += 1;
        }
    }
    ((sum / (count.max(1) as f64)) / 6.0f64.sqrt()) as f32
}

/// Compute RMS and PSNR (dB) between two linear HDR frames after identical ACEScg sRGB transfer.
pub fn compute_rms_and_psnr(
    reference_linear: &[[f32; 4]],
    candidate_linear: &[[f32; 4]],
    exposure: f32,
) -> (f32, f32) {
    let n = reference_linear.len().min(candidate_linear.len());
    if n == 0 {
        return (0.0, 100.0);
    }
    let mut mse = 0.0f64;
    for i in 0..n {
        let a = acescg_tonemap_srgb(
            Vec3::new(
                reference_linear[i][0],
                reference_linear[i][1],
                reference_linear[i][2],
            ),
            exposure,
        );
        let b = acescg_tonemap_srgb(
            Vec3::new(
                candidate_linear[i][0],
                candidate_linear[i][1],
                candidate_linear[i][2],
            ),
            exposure,
        );
        for c in 0..3 {
            let diff = ((a[c] as f64) - (b[c] as f64)) / 255.0;
            mse += diff * diff;
        }
    }
    mse /= (n * 3) as f64;
    let rms = mse.sqrt() as f32;
    let psnr = if mse > 1e-12 {
        (10.0 * (1.0 / mse).log10()) as f32
    } else {
        100.0
    };
    (rms, psnr)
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
