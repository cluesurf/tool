use anyhow::Result;
use glam::Vec3;

use crate::bvh::{Aabb, GpuAnalyticPrim, GpuTriangle};
use crate::path_tracer::{
    EnvironmentSettings, GpuMaterial, PhysicalCamera, PhysicalSceneData, SceneObjectRecord,
    VolumeGridData,
};

pub const ALL_REFERENCE_LAB_SCENES: [&str; 20] = [
    "white-furnace",
    "cornell-box",
    "rough-metal-spheres",
    "glass-caustics",
    "backlit-leaf",
    "pine-needles",
    "moving-grass",
    "bark-closeup",
    "wet-granite",
    "candle",
    "campfire",
    "smoke-shaft",
    "forest-canopy",
    "creek",
    "snow-field",
    "human-skin",
    "hair-fur",
    "twilight-forest",
    "mountain-flythrough",
    "microscopic-zoom",
];

// ---------------------------------------------------------------------------
// Deterministic procedural geometry & noise helpers
// ---------------------------------------------------------------------------

pub fn push_quad(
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

pub fn push_oriented_box(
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
        (4, 5, 6, 7),
        (1, 0, 3, 2),
        (5, 1, 2, 6),
        (0, 4, 7, 3),
        (7, 6, 2, 3),
        (0, 1, 5, 4),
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

pub fn hash_3d(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x.wrapping_mul(374761393) as u32)
        ^ (y.wrapping_mul(668265263) as u32)
        ^ (z.wrapping_mul(2147483647) as u32)
        ^ seed.wrapping_mul(1274126177);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) as f32) / (u32::MAX as f32)
}

pub fn smooth_noise_3d(p: Vec3, seed: u32) -> f32 {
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

pub fn fbm_3d(mut p: Vec3, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    for oct in 0..4 {
        sum += amp * smooth_noise_3d(p, seed + oct * 31);
        p *= 2.07;
        amp *= 0.5;
    }
    sum
}

pub fn push_displaced_boulder(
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
            if p.y < 0.02 {
                p.y *= 0.35;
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

pub fn push_cylinder_mesh(
    triangles: &mut Vec<GpuTriangle>,
    a: Vec3,
    b: Vec3,
    radius_a: f32,
    radius_b: f32,
    segments: usize,
    material_index: u32,
    object_id: u32,
    capped: bool,
) -> Aabb {
    let axis = (b - a).normalize_or_zero();
    let ref_v = if axis.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let t1 = axis.cross(ref_v).normalize();
    let t2 = axis.cross(t1).normalize();
    let mut aabb = Aabb::empty();
    for i in 0..segments {
        let a0 = (i as f32) * std::f32::consts::TAU / (segments as f32);
        let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (segments as f32);
        let n0 = (t1 * a0.cos() + t2 * a0.sin()).normalize();
        let n1 = (t1 * a1.cos() + t2 * a1.sin()).normalize();
        let p00 = a + n0 * radius_a;
        let p01 = a + n1 * radius_a;
        let p10 = b + n0 * radius_b;
        let p11 = b + n1 * radius_b;
        aabb.grow_point(p00);
        aabb.grow_point(p01);
        aabb.grow_point(p10);
        aabb.grow_point(p11);
        triangles.push(
            GpuTriangle::from_vertices(p00, p10, p11, material_index, object_id)
                .with_normals(n0, n0, n1),
        );
        triangles.push(
            GpuTriangle::from_vertices(p00, p11, p01, material_index, object_id)
                .with_normals(n0, n1, n1),
        );
        if capped {
            triangles.push(
                GpuTriangle::from_vertices(b, p10, p11, material_index, object_id)
                    .with_normals(axis, axis, axis),
            );
            triangles.push(
                GpuTriangle::from_vertices(a, p01, p00, material_index, object_id)
                    .with_normals(-axis, -axis, -axis),
            );
        }
    }
    aabb
}

fn push_cone_mesh(
    triangles: &mut Vec<GpuTriangle>,
    base_center: Vec3,
    apex: Vec3,
    radius: f32,
    segments: usize,
    material_index: u32,
    object_id: u32,
) -> Aabb {
    let axis = (apex - base_center).normalize_or_zero();
    let ref_v = if axis.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let t1 = axis.cross(ref_v).normalize();
    let t2 = axis.cross(t1).normalize();
    let mut aabb = Aabb::empty();
    aabb.grow_point(apex);
    for i in 0..segments {
        let a0 = (i as f32) * std::f32::consts::TAU / (segments as f32);
        let a1 = ((i + 1) as f32) * std::f32::consts::TAU / (segments as f32);
        let p0 = base_center + (t1 * a0.cos() + t2 * a0.sin()) * radius;
        let p1 = base_center + (t1 * a1.cos() + t2 * a1.sin()) * radius;
        aabb.grow_point(p0);
        aabb.grow_point(p1);
        triangles.push(GpuTriangle::from_vertices(
            p0,
            p1,
            apex,
            material_index,
            object_id,
        ));
    }
    aabb
}

fn push_heightfield_grid(
    triangles: &mut Vec<GpuTriangle>,
    nx: usize,
    nz: usize,
    x_min: f32,
    x_max: f32,
    z_min: f32,
    z_max: f32,
    height_fn: impl Fn(f32, f32) -> f32,
    material_fn: impl Fn(f32, f32, f32) -> u32,
    object_id: u32,
) -> Aabb {
    let mut pts = vec![Vec3::ZERO; (nx + 1) * (nz + 1)];
    let mut normals = vec![Vec3::Y; (nx + 1) * (nz + 1)];
    let mut aabb = Aabb::empty();
    for iz in 0..=nz {
        let vz = (iz as f32) / (nz as f32);
        let z = z_min + (z_max - z_min) * vz;
        for ix in 0..=nx {
            let vx = (ix as f32) / (nx as f32);
            let x = x_min + (x_max - x_min) * vx;
            let y = height_fn(x, z);
            let p = Vec3::new(x, y, z);
            aabb.grow_point(p);
            pts[iz * (nx + 1) + ix] = p;
        }
    }
    for iz in 0..=nz {
        for ix in 0..=nx {
            let xm = ix.saturating_sub(1);
            let xp = (ix + 1).min(nx);
            let zm = iz.saturating_sub(1);
            let zp = (iz + 1).min(nz);
            let dx = pts[iz * (nx + 1) + xp] - pts[iz * (nx + 1) + xm];
            let dz = pts[zp * (nx + 1) + ix] - pts[zm * (nx + 1) + ix];
            let n = dz.cross(dx).normalize_or_zero();
            normals[iz * (nx + 1) + ix] = if n.length_squared() > 0.5 { n } else { Vec3::Y };
        }
    }
    for iz in 0..nz {
        for ix in 0..nx {
            let i00 = iz * (nx + 1) + ix;
            let i10 = i00 + 1;
            let i01 = (iz + 1) * (nx + 1) + ix;
            let i11 = i01 + 1;
            let c = (pts[i00] + pts[i10] + pts[i01] + pts[i11]) * 0.25;
            let mat = material_fn(c.x, c.y, c.z);
            triangles.push(
                GpuTriangle::from_vertices(pts[i00], pts[i01], pts[i10], mat, object_id)
                    .with_normals(normals[i00], normals[i01], normals[i10]),
            );
            triangles.push(
                GpuTriangle::from_vertices(pts[i10], pts[i01], pts[i11], mat, object_id)
                    .with_normals(normals[i10], normals[i01], normals[i11]),
            );
        }
    }
    aabb
}

// ---------------------------------------------------------------------------
// 1. white-furnace
// ---------------------------------------------------------------------------

pub fn build_white_furnace_scene() -> PhysicalSceneData {
    let materials = vec![
        GpuMaterial::ideal_lambertian(1.0, 1.0, 1.0),
        GpuMaterial {
            base_color_roughness: [1.0, 1.0, 1.0, 0.45],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.0, 0.0, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        GpuMaterial::metal(1.0, 1.0, 1.0, 0.35),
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

// ---------------------------------------------------------------------------
// 2. cornell-box
// ---------------------------------------------------------------------------

pub fn build_cornell_box_scene() -> PhysicalSceneData {
    let materials = vec![
        GpuMaterial::matte(0.73, 0.72, 0.70),
        GpuMaterial::matte(0.65, 0.06, 0.05),
        GpuMaterial::matte(0.12, 0.45, 0.15),
        GpuMaterial::emissive(18.0, 15.2, 11.2),
        GpuMaterial::metal(0.95, 0.75, 0.34, 0.14),
        GpuMaterial::glass_dispersive(0.98, 0.99, 1.0, 1.52, 0.02, 55.0),
        GpuMaterial::matte(0.70, 0.69, 0.66),
    ];

    let mut triangles = Vec::new();
    push_quad(
        &mut triangles,
        Vec3::new(-1.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(-1.0, 0.0, -1.0),
        0,
        1,
    );
    push_quad(
        &mut triangles,
        Vec3::new(-1.0, 2.0, -1.0),
        Vec3::new(1.0, 2.0, -1.0),
        Vec3::new(1.0, 2.0, 1.0),
        Vec3::new(-1.0, 2.0, 1.0),
        0,
        2,
    );
    push_quad(
        &mut triangles,
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(1.0, 2.0, -1.0),
        Vec3::new(-1.0, 2.0, -1.0),
        0,
        3,
    );
    push_quad(
        &mut triangles,
        Vec3::new(-1.0, 0.0, 1.0),
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(-1.0, 2.0, -1.0),
        Vec3::new(-1.0, 2.0, 1.0),
        1,
        4,
    );
    push_quad(
        &mut triangles,
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 2.0, 1.0),
        Vec3::new(1.0, 2.0, -1.0),
        2,
        5,
    );
    push_quad(
        &mut triangles,
        Vec3::new(-0.34, 1.994, -0.34),
        Vec3::new(0.34, 1.994, -0.34),
        Vec3::new(0.34, 1.994, 0.34),
        Vec3::new(-0.34, 1.994, 0.34),
        3,
        6,
    );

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

// ---------------------------------------------------------------------------
// 3. rough-metal-spheres
// ---------------------------------------------------------------------------

pub fn build_rough_metal_spheres_scene() -> PhysicalSceneData {
    let materials = vec![
        GpuMaterial::matte(0.28, 0.29, 0.31),           // 0: neutral studio floor
        GpuMaterial::matte(0.18, 0.19, 0.21),           // 1: dark studio backdrop
        GpuMaterial::metal(0.92, 0.93, 0.95, 0.04),     // 2: chrome r=0.04
        GpuMaterial::metal(0.96, 0.76, 0.34, 0.18),     // 3: gold r=0.18
        GpuMaterial::metal(0.94, 0.56, 0.42, 0.35),     // 4: copper r=0.35
        GpuMaterial::metal(0.64, 0.61, 0.56, 0.58),     // 5: titanium r=0.58
        GpuMaterial::metal(0.54, 0.56, 0.59, 0.85),     // 6: iron r=0.85
        GpuMaterial::emissive(16.0, 15.6, 14.8),        // 7: overhead studio softbox
        GpuMaterial::emissive(11.0, 7.6, 4.4),          // 8: warm rim strip light
    ];

    let mut triangles = Vec::new();
    // Neutral floor
    push_quad(
        &mut triangles,
        Vec3::new(-5.0, 0.0, 4.0),
        Vec3::new(5.0, 0.0, 4.0),
        Vec3::new(5.0, 0.0, -3.0),
        Vec3::new(-5.0, 0.0, -3.0),
        0,
        1,
    );
    // Studio back wall
    push_quad(
        &mut triangles,
        Vec3::new(-5.0, 0.0, -2.4),
        Vec3::new(5.0, 0.0, -2.4),
        Vec3::new(5.0, 4.5, -2.4),
        Vec3::new(-5.0, 4.5, -2.4),
        1,
        2,
    );
    // Overhead softbox strip
    push_quad(
        &mut triangles,
        Vec3::new(-2.4, 2.8, -0.5),
        Vec3::new(2.4, 2.8, -0.5),
        Vec3::new(2.4, 2.8, 0.7),
        Vec3::new(-2.4, 2.8, 0.7),
        7,
        3,
    );
    // Warm side rim light
    push_quad(
        &mut triangles,
        Vec3::new(3.1, 0.5, -1.6),
        Vec3::new(3.1, 0.5, 0.8),
        Vec3::new(3.1, 2.1, 0.8),
        Vec3::new(3.1, 2.1, -1.6),
        8,
        4,
    );

    let specs = [
        (-1.60f32, 2u32, "chrome-r004"),
        (-0.80f32, 3u32, "gold-r018"),
        (0.00f32, 4u32, "copper-r035"),
        (0.80f32, 5u32, "titanium-r058"),
        (1.60f32, 6u32, "iron-r085"),
    ];
    let radius = 0.34f32;
    let mut analytic_prims = Vec::new();
    let mut objects = Vec::new();
    for (idx, (x, mat, name)) in specs.into_iter().enumerate() {
        let oid = (10 + idx) as u32;
        let center = Vec3::new(x, radius, 0.0);
        analytic_prims.push(GpuAnalyticPrim::sphere(center, radius, mat, oid));
        objects.push(SceneObjectRecord {
            identity: oid,
            name: name.to_string(),
            kind: "sphere".to_string(),
            material_index: mat,
            position: center.to_array(),
            bounds_min: [x - radius, 0.0, -radius],
            bounds_max: [x + radius, 2.0 * radius, radius],
        });
    }

    let mut scene = PhysicalSceneData {
        scene_name: "rough-metal-spheres".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 1.05, 4.2],
            target: [0.0, 0.38, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 36.0,
            aperture: 0.008,
            focus_distance: 4.2,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.14, 0.17, 0.22],
            ground_color: [0.08, 0.08, 0.09],
            sun_direction: [-0.6, 0.65, 0.45],
            sun_color: [1.4, 1.35, 1.25],
            sun_angular_radius_deg: 2.0,
            is_uniform_furnace: false,
            exposure: 1.0,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 4. glass-caustics (Dispersive flint prism + glass sphere + glass lens)
// ---------------------------------------------------------------------------

pub fn build_glass_caustics_scene() -> PhysicalSceneData {
    let materials = vec![
        GpuMaterial::matte(0.76, 0.75, 0.73),                            // 0: matte neutral table
        GpuMaterial::matte(0.14, 0.15, 0.18),                            // 1: dark studio back wall
        GpuMaterial::glass_dispersive(0.99, 0.995, 1.0, 1.66, 0.01, 20.0), // 2: high-dispersion flint prism
        GpuMaterial::glass_dispersive(0.98, 0.99, 1.0, 1.54, 0.01, 42.0),  // 3: crystal sphere
        GpuMaterial::glass_dispersive(0.98, 0.995, 1.0, 1.58, 0.01, 30.0), // 4: biconvex glass lens
        GpuMaterial::emissive(28.0, 27.0, 25.5),                         // 5: overhead crisp studio light
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();
    let mut objects = Vec::new();

    // Matte table
    push_quad(
        &mut triangles,
        Vec3::new(-4.0, 0.0, 3.0),
        Vec3::new(4.0, 0.0, 3.0),
        Vec3::new(4.0, 0.0, -3.0),
        Vec3::new(-4.0, 0.0, -3.0),
        0,
        1,
    );
    // Dark backdrop so refractive highlights & caustics pop
    push_quad(
        &mut triangles,
        Vec3::new(-4.0, 0.0, -2.2),
        Vec3::new(4.0, 0.0, -2.2),
        Vec3::new(4.0, 3.6, -2.2),
        Vec3::new(-4.0, 3.6, -2.2),
        1,
        2,
    );
    // Crisp overhead studio lamp
    push_quad(
        &mut triangles,
        Vec3::new(-0.45, 2.6, -0.45),
        Vec3::new(0.45, 2.6, -0.45),
        Vec3::new(0.45, 2.6, 0.45),
        Vec3::new(-0.45, 2.6, 0.45),
        5,
        3,
    );

    // 60-degree equilateral triangular crystal prism resting on left-center of table
    let px = -0.62f32;
    let pz0 = -0.34f32;
    let pz1 = 0.34f32;
    let half_base = 0.28f32;
    let prism_h = 0.48f32;
    let a0 = Vec3::new(px - half_base, 0.002, pz0);
    let b0 = Vec3::new(px + half_base, 0.002, pz0);
    let c0 = Vec3::new(px, prism_h, pz0);
    let a1 = Vec3::new(px - half_base, 0.002, pz1);
    let b1 = Vec3::new(px + half_base, 0.002, pz1);
    let c1 = Vec3::new(px, prism_h, pz1);
    // Front & back triangles
    triangles.push(GpuTriangle::from_vertices(a1, b1, c1, 2, 10));
    triangles.push(GpuTriangle::from_vertices(b0, a0, c0, 2, 10));
    // 3 rectangular prism sides
    push_quad(&mut triangles, a0, a1, c1, c0, 2, 10);
    push_quad(&mut triangles, b1, b0, c0, c1, 2, 10);
    push_quad(&mut triangles, a1, a0, b0, b1, 2, 10);
    objects.push(SceneObjectRecord {
        identity: 10,
        name: "flint-glass-prism".to_string(),
        kind: "mesh".to_string(),
        material_index: 2,
        position: [px, 0.24, 0.0],
        bounds_min: [px - half_base, 0.0, pz0],
        bounds_max: [px + half_base, prism_h, pz1],
    });

    // Clear crystal glass sphere in center
    let sp_c = Vec3::new(0.08, 0.32, 0.04);
    analytic_prims.push(GpuAnalyticPrim::sphere(sp_c, 0.32, 3, 11));
    objects.push(SceneObjectRecord {
        identity: 11,
        name: "crystal-glass-sphere".to_string(),
        kind: "sphere".to_string(),
        material_index: 3,
        position: sp_c.to_array(),
        bounds_min: [sp_c.x - 0.32, 0.0, sp_c.z - 0.32],
        bounds_max: [sp_c.x + 0.32, 0.64, sp_c.z + 0.32],
    });

    // Biconvex glass lens resting upright on right
    let lx = 0.74f32;
    let ly = 0.30f32;
    let lz = 0.0f32;
    let lens_r = 0.26f32;
    let lens_thick = 0.09f32;
    let rings = 8usize;
    let segs = 20usize;
    for side in [-1.0f32, 1.0f32] {
        for r_i in 0..rings {
            let f0 = (r_i as f32) / (rings as f32);
            let f1 = ((r_i + 1) as f32) / (rings as f32);
            let rad0 = f0 * lens_r;
            let rad1 = f1 * lens_r;
            let z_off0 = side * lens_thick * (1.0 - f0 * f0);
            let z_off1 = side * lens_thick * (1.0 - f1 * f1);
            for s_i in 0..segs {
                let ang0 = (s_i as f32) * std::f32::consts::TAU / (segs as f32);
                let ang1 = ((s_i + 1) as f32) * std::f32::consts::TAU / (segs as f32);
                let p00 = Vec3::new(lx + rad0 * ang0.cos(), ly + rad0 * ang0.sin(), lz + z_off0);
                let p01 = Vec3::new(lx + rad0 * ang1.cos(), ly + rad0 * ang1.sin(), lz + z_off0);
                let p10 = Vec3::new(lx + rad1 * ang0.cos(), ly + rad1 * ang0.sin(), lz + z_off1);
                let p11 = Vec3::new(lx + rad1 * ang1.cos(), ly + rad1 * ang1.sin(), lz + z_off1);
                if side > 0.0 {
                    if r_i > 0 {
                        triangles.push(GpuTriangle::from_vertices(p00, p10, p11, 4, 12));
                    }
                    triangles.push(GpuTriangle::from_vertices(p00, p11, p01, 4, 12));
                } else {
                    if r_i > 0 {
                        triangles.push(GpuTriangle::from_vertices(p00, p11, p10, 4, 12));
                    }
                    triangles.push(GpuTriangle::from_vertices(p00, p01, p11, 4, 12));
                }
            }
        }
    }
    objects.push(SceneObjectRecord {
        identity: 12,
        name: "biconvex-glass-lens".to_string(),
        kind: "mesh".to_string(),
        material_index: 4,
        position: [lx, ly, lz],
        bounds_min: [lx - lens_r, ly - lens_r, lz - lens_thick],
        bounds_max: [lx + lens_r, ly + lens_r, lz + lens_thick],
    });

    let mut scene = PhysicalSceneData {
        scene_name: "glass-caustics".to_string(),
        camera: PhysicalCamera {
            origin: [0.05, 1.08, 2.45],
            target: [0.05, 0.24, 0.08],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 38.0,
            aperture: 0.006,
            focus_distance: 2.5,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.06, 0.07, 0.09],
            ground_color: [0.04, 0.04, 0.05],
            // Tight intense directional beam from upper back-left to drive sharp dispersion caustics
            sun_direction: [-0.42, 0.72, -0.55],
            sun_color: [9.5, 9.2, 8.8],
            sun_angular_radius_deg: 1.0,
            is_uniform_furnace: false,
            exposure: 1.05,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 5. backlit-leaf
// ---------------------------------------------------------------------------

pub fn build_backlit_leaf_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Translucent botanical broadleaf blade
        GpuMaterial {
            base_color_roughness: [0.22, 0.56, 0.11, 0.34],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.45, 0.0, 0.24, 0.35],
            environment_state: [0.12, 0.08, 0.74, 0.0],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 1: Slightly denser central midrib and lateral veins
        GpuMaterial {
            base_color_roughness: [0.34, 0.52, 0.15, 0.42],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.46, 0.0, 0.18, 0.2],
            environment_state: [0.10, 0.10, 0.42, 0.0],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 2: Forest floor ground
        GpuMaterial::matte(0.16, 0.13, 0.09),
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();

    push_quad(
        &mut triangles,
        Vec3::new(-4.0, -0.35, 4.0),
        Vec3::new(4.0, -0.35, 4.0),
        Vec3::new(4.0, -0.35, -4.0),
        Vec3::new(-4.0, -0.35, -4.0),
        2,
        1,
    );

    let len_seg = 24usize;
    let wid_seg = 12usize;
    let mut leaf_pts = vec![Vec3::ZERO; (len_seg + 1) * (wid_seg + 1)];
    let mut leaf_aabb = Aabb::empty();

    let eval_leaf = |u: f32, v: f32| -> Vec3 {
        let half_w = 0.26 * (u * std::f32::consts::PI).sin().powf(0.72) * (1.0 - 0.15 * u);
        let x = -0.38 + u * 0.76;
        let arch_y = 0.04 + 0.14 * (u * std::f32::consts::PI).sin() - 0.07 * u * u;
        let z = v * half_w;
        // Subtle lateral vein corrugation + midrib V-fold
        let vein_wave = 0.0045 * ((u * 26.0 - v.abs() * 7.5).sin());
        let y = arch_y + 0.032 * v.abs() + vein_wave;
        Vec3::new(x, y + 0.16 + z * 0.62, 0.02 + z * 0.78)
    };

    for i in 0..=len_seg {
        let u = (i as f32) / (len_seg as f32);
        for j in 0..=wid_seg {
            let v = ((j as f32) / (wid_seg as f32)) * 2.0 - 1.0;
            let pt = eval_leaf(u, v);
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

    // Petiole stem + midrib curve + 10 pairs of lateral veins
    let stem_base = eval_leaf(0.0, 0.0) + Vec3::new(-0.16, -0.05, 0.0);
    let stem_join = eval_leaf(0.0, 0.0);
    analytic_prims.push(GpuAnalyticPrim::curve_segment(
        stem_base, 0.0085, stem_join, 0.0068, 1, 3, 0.0,
    ));
    for s in 0..12 {
        let u0 = (s as f32) / 12.0;
        let u1 = ((s + 1) as f32) / 12.0;
        let p0 = eval_leaf(u0, 0.0);
        let p1 = eval_leaf(u1, 0.0);
        let r0 = 0.0062 * (1.0 - 0.78 * u0);
        let r1 = 0.0062 * (1.0 - 0.78 * u1);
        analytic_prims.push(GpuAnalyticPrim::curve_segment(p0, r0, p1, r1, 1, 3, u0));
    }
    for k in 1..10 {
        let u_root = (k as f32) * 0.092;
        for side in [-1.0f32, 1.0f32] {
            let p0 = eval_leaf(u_root, 0.0);
            let p1 = eval_leaf((u_root + 0.06).min(0.96), side * 0.48);
            let p2 = eval_leaf((u_root + 0.12).min(0.98), side * 0.88);
            analytic_prims.push(GpuAnalyticPrim::curve_segment(
                p0, 0.0032, p1, 0.0020, 1, 3, 0.0,
            ));
            analytic_prims.push(GpuAnalyticPrim::curve_segment(
                p1, 0.0020, p2, 0.0010, 1, 3, 0.5,
            ));
        }
    }

    let objects = vec![SceneObjectRecord {
        identity: 2,
        name: "veined-backlit-leaf".to_string(),
        kind: "mesh".to_string(),
        material_index: 0,
        position: [0.0, 0.24, 0.02],
        bounds_min: leaf_aabb.min.to_array(),
        bounds_max: leaf_aabb.max.to_array(),
    }];

    let mut scene = PhysicalSceneData {
        scene_name: "backlit-leaf".to_string(),
        camera: PhysicalCamera {
            origin: [0.02, 0.28, 0.92],
            target: [0.0, 0.22, 0.02],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 35.0,
            aperture: 0.008,
            focus_distance: 0.90,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.22, 0.42, 0.72],
            ground_color: [0.10, 0.09, 0.06],
            sun_direction: [-0.15, 0.28, -0.95],
            sun_color: [6.5, 4.6, 2.4],
            sun_angular_radius_deg: 2.2,
            is_uniform_furnace: false,
            exposure: 1.05,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 6. pine-needles (420+ tapered 3D curved Ponderosa pine needle strands)
// ---------------------------------------------------------------------------

pub fn build_pine_needles_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Ponderosa pine needle waxy cuticle
        GpuMaterial {
            base_color_roughness: [0.10, 0.28, 0.08, 0.30],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.48, 0.0, 0.36, 0.16],
            environment_state: [0.06, 0.05, 0.26, 0.35],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 1: Sun-warmed younger pine needles
        GpuMaterial {
            base_color_roughness: [0.16, 0.36, 0.10, 0.28],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.47, 0.0, 0.32, 0.22],
            environment_state: [0.05, 0.05, 0.34, 0.3],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 2: Woody scaly pine shoot
        GpuMaterial {
            base_color_roughness: [0.26, 0.15, 0.08, 0.82],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.08, 0.65, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 3: Forest floor duff
        GpuMaterial::matte(0.18, 0.14, 0.10),
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();

    push_quad(
        &mut triangles,
        Vec3::new(-4.0, -0.45, 4.0),
        Vec3::new(4.0, -0.45, 4.0),
        Vec3::new(4.0, -0.45, -4.0),
        Vec3::new(-4.0, -0.45, -4.0),
        3,
        1,
    );

    let shoots = [
        (Vec3::new(-0.42, 0.02, -0.02), Vec3::new(0.42, 0.18, 0.04), 0.017f32, 0.011f32, 180u32),
        (Vec3::new(-0.08, 0.09, 0.01), Vec3::new(0.28, 0.36, -0.10), 0.012f32, 0.008f32, 130u32),
        (Vec3::new(-0.18, 0.07, 0.00), Vec3::new(-0.46, 0.30, 0.14), 0.012f32, 0.008f32, 120u32),
    ];

    let mut pine_aabb = Aabb::empty();
    let mut needle_global = 0u32;
    for (s_idx, (a, b, ra, rb, count)) in shoots.into_iter().enumerate() {
        let sb = push_cylinder_mesh(&mut triangles, a, b, ra, rb, 10, 2, (2 + s_idx) as u32, true);
        pine_aabb.grow_aabb(&sb);
        let axis = (b - a).normalize();
        let ref_v = if axis.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        let t1 = axis.cross(ref_v).normalize();
        let t2 = axis.cross(t1).normalize();

        for k in 0..count {
            let t = (k as f32 + 0.5) / (count as f32);
            let base_pt = a.lerp(b, 0.10 + 0.88 * t);
            let golden = (needle_global as f32) * 2.3999632;
            let spread = 0.52 + 0.30 * hash_3d(needle_global as i32, 3, 19, 77);
            let radial = (axis * spread + (t1 * golden.cos() + t2 * golden.sin())).normalize();
            let needle_len = 0.14 + 0.08 * hash_3d(needle_global as i32, 7, 13, 42);
            let droop = Vec3::new(0.0, -0.048, 0.0);
            let mat = if t > 0.72 { 1u32 } else { 0u32 };

            let mut prev = base_pt;
            for seg in 0..3u32 {
                let s0 = (seg as f32) / 3.0;
                let s1 = ((seg + 1) as f32) / 3.0;
                let next = base_pt + radial * (needle_len * s1) + droop * (s1 * s1);
                let r0 = 0.0026 * (1.0 - 0.72 * s0);
                let r1 = 0.0026 * (1.0 - 0.72 * s1);
                let prim = GpuAnalyticPrim::curve_segment(prev, r0, next, r1, mat, 10, s0);
                pine_aabb.grow_aabb(&prim.bounds());
                analytic_prims.push(prim);
                prev = next;
            }
            needle_global += 1;
        }
    }

    let objects = vec![SceneObjectRecord {
        identity: 10,
        name: "ponderosa-pine-needles-430".to_string(),
        kind: "curve_strands".to_string(),
        material_index: 0,
        position: [0.0, 0.16, 0.0],
        bounds_min: pine_aabb.min.to_array(),
        bounds_max: pine_aabb.max.to_array(),
    }];

    let mut scene = PhysicalSceneData {
        scene_name: "pine-needles".to_string(),
        camera: PhysicalCamera {
            origin: [0.04, 0.24, 0.96],
            target: [0.02, 0.16, 0.02],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 38.0,
            aperture: 0.006,
            focus_distance: 0.94,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.34, 0.56, 0.90],
            ground_color: [0.14, 0.12, 0.09],
            sun_direction: [-0.36, 0.44, -0.82],
            sun_color: [5.2, 3.9, 2.4],
            sun_angular_radius_deg: 2.2,
            is_uniform_furnace: false,
            exposure: 1.05,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 7. moving-grass (Wind-parameterized tapered grass blade field)
// ---------------------------------------------------------------------------

pub fn build_moving_grass_scene_at(time_seconds: f32) -> PhysicalSceneData {
    let materials = vec![
        // 0: Fresh meadow grass blade
        GpuMaterial {
            base_color_roughness: [0.15, 0.44, 0.08, 0.36],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.45, 0.0, 0.18, 0.2],
            environment_state: [0.10, 0.05, 0.55, 0.2],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 1: Sun-tipped golden-green blade
        GpuMaterial {
            base_color_roughness: [0.32, 0.48, 0.10, 0.42],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.45, 0.0, 0.14, 0.2],
            environment_state: [0.05, 0.05, 0.50, 0.2],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 2: Rich dark loam soil
        GpuMaterial {
            base_color_roughness: [0.14, 0.10, 0.07, 0.90],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.46, 0.0, 0.0, 0.0],
            environment_state: [0.25, 0.75, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();

    push_heightfield_grid(
        &mut triangles,
        18,
        18,
        -2.4,
        2.4,
        -2.4,
        2.4,
        |x, z| 0.03 * (x * 1.4).sin() * (z * 1.2).cos(),
        |_, _, _| 2u32,
        1,
    );

    let mut grass_aabb = Aabb::empty();
    let blade_count = 360u32;
    for i in 0..blade_count {
        let gx = ((i % 20) as f32 / 19.0) * 1.8 - 0.9;
        let gz = ((i / 20) as f32 / 17.0) * 1.6 - 0.8;
        let jx = (hash_3d(i as i32, 11, 3, 17) - 0.5) * 0.09;
        let jz = (hash_3d(i as i32, 23, 7, 29) - 0.5) * 0.09;
        let bx = gx + jx;
        let bz = gz + jz;
        let by = 0.03 * (bx * 1.4).sin() * (bz * 1.2).cos();
        let base_pt = Vec3::new(bx, by, bz);

        let blade_h = 0.24 + 0.20 * hash_3d(i as i32, 5, 19, 61);
        let static_lean_x = (hash_3d(i as i32, 13, 2, 41) - 0.5) * 0.14;
        let static_lean_z = (hash_3d(i as i32, 31, 9, 43) - 0.5) * 0.14;
        let gust_phase = time_seconds * 2.4 + bx * 2.8 + bz * 1.6;
        let wind_x = 0.11 * (0.65 + 0.35 * gust_phase.sin());
        let wind_z = 0.035 * (gust_phase * 1.3 + 0.7).cos();
        let mat = if i % 5 == 0 { 1u32 } else { 0u32 };

        let mut prev = base_pt;
        for seg in 0..4u32 {
            let s0 = (seg as f32) / 4.0;
            let s1 = ((seg + 1) as f32) / 4.0;
            let bend = s1 * s1;
            let next = base_pt
                + Vec3::new(
                    (static_lean_x + wind_x) * bend,
                    blade_h * s1 * (1.0 - 0.16 * bend),
                    (static_lean_z + wind_z) * bend,
                );
            let r0 = 0.0085 * (1.0 - 0.88 * s0);
            let r1 = 0.0085 * (1.0 - 0.88 * s1);
            let prim = GpuAnalyticPrim::curve_segment(prev, r0, next, r1, mat, 2, s0);
            grass_aabb.grow_aabb(&prim.bounds());
            analytic_prims.push(prim);
            prev = next;
        }
    }

    let objects = vec![SceneObjectRecord {
        identity: 2,
        name: "moving-grass-field".to_string(),
        kind: "curve_strands".to_string(),
        material_index: 0,
        position: [0.0, 0.18, 0.0],
        bounds_min: grass_aabb.min.to_array(),
        bounds_max: grass_aabb.max.to_array(),
    }];

    let mut scene = PhysicalSceneData {
        scene_name: "moving-grass".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.42, 1.55],
            target: [0.0, 0.16, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 38.0,
            aperture: 0.009,
            focus_distance: 1.5,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.38, 0.62, 0.94],
            ground_color: [0.16, 0.18, 0.10],
            sun_direction: [-0.52, 0.56, -0.64],
            sun_color: [4.8, 4.1, 2.9],
            sun_angular_radius_deg: 2.0,
            is_uniform_furnace: false,
            exposure: 1.0,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

pub fn build_moving_grass_scene() -> PhysicalSceneData {
    build_moving_grass_scene_at(0.0)
}

// ---------------------------------------------------------------------------
// 8. bark-closeup (Micro-displaced Ponderosa pine bark slab + lichen patches)
// ---------------------------------------------------------------------------

pub fn build_bark_closeup_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Warm cinnamon Ponderosa bark plate
        GpuMaterial {
            base_color_roughness: [0.42, 0.22, 0.12, 0.82],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.05, 0.72, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 1: Deep charcoal-brown bark fissure
        GpuMaterial {
            base_color_roughness: [0.07, 0.045, 0.032, 0.94],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.15, 0.85, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 2: Pale wolf-lichen / sage lichen patches
        GpuMaterial {
            base_color_roughness: [0.46, 0.58, 0.24, 0.88],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.46, 0.0, 0.0, 0.15],
            environment_state: [0.08, 0.60, 0.08, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
    ];

    let mut triangles = Vec::new();
    let nx = 52usize;
    let ny = 52usize;
    let w = 0.84f32;
    let h = 0.72f32;
    let mut pts = vec![Vec3::ZERO; (nx + 1) * (ny + 1)];
    let mut normals = vec![Vec3::Z; (nx + 1) * (ny + 1)];
    let mut relief = vec![0.0f32; (nx + 1) * (ny + 1)];
    let mut lichen = vec![0.0f32; (nx + 1) * (ny + 1)];
    let mut aabb = Aabb::empty();

    for iy in 0..=ny {
        let vy = (iy as f32) / (ny as f32);
        let y = (vy - 0.5) * h;
        for ix in 0..=nx {
            let vx = (ix as f32) / (nx as f32);
            let x = (vx - 0.5) * w;
            // Curved trunk cylinder backing + vertical elongated plate-and-fissure ridges
            let curve_z = -0.22 * x * x;
            let warp = 0.16 * fbm_3d(Vec3::new(x * 3.5, y * 1.4, 0.5), 19);
            let plate_n = fbm_3d(Vec3::new((x + warp) * 9.5, y * 2.2, 1.7), 41);
            let micro = fbm_3d(Vec3::new(x * 26.0, y * 16.0, 3.3), 73);
            // Sharp V-grooves with flat-topped jigsaw bark plates
            let ridge = ((plate_n - 0.34) * 3.6).clamp(0.0, 1.0).powf(0.55);
            let z = curve_z + ridge * 0.055 + micro * 0.012;
            let lich = fbm_3d(Vec3::new(x * 5.2 + 2.1, y * 5.2 - 1.4, 0.8), 113);

            let idx = iy * (nx + 1) + ix;
            let p = Vec3::new(x, y, z);
            pts[idx] = p;
            relief[idx] = ridge;
            lichen[idx] = lich;
            aabb.grow_point(p);
        }
    }

    for iy in 0..=ny {
        for ix in 0..=nx {
            let xm = ix.saturating_sub(1);
            let xp = (ix + 1).min(nx);
            let ym = iy.saturating_sub(1);
            let yp = (iy + 1).min(ny);
            let dx = pts[iy * (nx + 1) + xp] - pts[iy * (nx + 1) + xm];
            let dy = pts[yp * (nx + 1) + ix] - pts[ym * (nx + 1) + ix];
            let n = dx.cross(dy).normalize_or_zero();
            normals[iy * (nx + 1) + ix] = if n.length_squared() > 0.5 { n } else { Vec3::Z };
        }
    }

    for iy in 0..ny {
        for ix in 0..nx {
            let i00 = iy * (nx + 1) + ix;
            let i10 = i00 + 1;
            let i01 = (iy + 1) * (nx + 1) + ix;
            let i11 = i01 + 1;
            let r_avg = 0.25 * (relief[i00] + relief[i10] + relief[i01] + relief[i11]);
            let l_avg = 0.25 * (lichen[i00] + lichen[i10] + lichen[i01] + lichen[i11]);
            let mat = if r_avg < 0.26 {
                1u32
            } else if l_avg > 0.64 {
                2u32
            } else {
                0u32
            };
            triangles.push(
                GpuTriangle::from_vertices(pts[i00], pts[i10], pts[i11], mat, 1)
                    .with_normals(normals[i00], normals[i10], normals[i11]),
            );
            triangles.push(
                GpuTriangle::from_vertices(pts[i00], pts[i11], pts[i01], mat, 1)
                    .with_normals(normals[i00], normals[i11], normals[i01]),
            );
        }
    }

    let objects = vec![SceneObjectRecord {
        identity: 1,
        name: "ponderosa-bark-slab".to_string(),
        kind: "mesh".to_string(),
        material_index: 0,
        position: [0.0, 0.0, 0.0],
        bounds_min: aabb.min.to_array(),
        bounds_max: aabb.max.to_array(),
    }];

    let mut scene = PhysicalSceneData {
        scene_name: "bark-closeup".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.02, 0.88],
            target: [0.0, 0.0, 0.02],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 38.0,
            aperture: 0.005,
            focus_distance: 0.86,
        },
        objects,
        triangles,
        analytic_prims: Vec::new(),
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.28, 0.44, 0.72],
            ground_color: [0.12, 0.10, 0.08],
            // Strong grazing raking sun from upper-left to sculpt deep bark shadows
            sun_direction: [-0.82, 0.34, 0.46],
            sun_color: [4.6, 3.8, 2.8],
            sun_angular_radius_deg: 1.8,
            is_uniform_furnace: false,
            exposure: 1.05,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 9. wet-granite (Row of 5 porous granite boulders across 0.0 -> 1.0 moisture)
// ---------------------------------------------------------------------------

pub fn build_wet_granite_scene() -> PhysicalSceneData {
    let mut materials = vec![GpuMaterial {
        base_color_roughness: [0.24, 0.22, 0.20, 0.84],
        emission_metallic: [0.0, 0.0, 0.0, 0.0],
        optics: [1.48, 0.0, 0.0, 0.0],
        environment_state: [0.35, 0.70, 0.0, 0.0],
        flags_and_extra: [0.0, 1.0, 0.0, 0.0],
    }];

    let moistures = [0.0f32, 0.25, 0.50, 0.75, 1.0];
    for &m in &moistures {
        materials.push(GpuMaterial {
            base_color_roughness: [0.46, 0.44, 0.42, 0.82],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.54, 0.0, 0.05, 0.0],
            environment_state: [m, 0.88, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        });
    }

    let mut triangles = Vec::new();
    let mut objects = Vec::new();

    push_quad(
        &mut triangles,
        Vec3::new(-5.0, 0.0, 4.0),
        Vec3::new(5.0, 0.0, 4.0),
        Vec3::new(5.0, 0.0, -4.0),
        Vec3::new(-5.0, 0.0, -4.0),
        0,
        1,
    );

    for (idx, &m) in moistures.iter().enumerate() {
        let x = -1.52 + (idx as f32) * 0.76;
        let pos = Vec3::new(x, 0.24, 0.0);
        let rad = Vec3::new(0.28, 0.24, 0.25);
        let mat_idx = (idx + 1) as u32;
        let oid = (10 + idx) as u32;
        let b = push_displaced_boulder(&mut triangles, pos, rad, 17 + (idx as u32) * 19, mat_idx, oid);
        objects.push(SceneObjectRecord {
            identity: oid,
            name: format!("granite-moisture-{:03}", (m * 100.0) as u32),
            kind: "mesh".to_string(),
            material_index: mat_idx,
            position: pos.to_array(),
            bounds_min: b.min.to_array(),
            bounds_max: b.max.to_array(),
        });
    }

    let mut scene = PhysicalSceneData {
        scene_name: "wet-granite".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.92, 3.65],
            target: [0.0, 0.24, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 38.0,
            aperture: 0.008,
            focus_distance: 3.6,
        },
        objects,
        triangles,
        analytic_prims: Vec::new(),
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.42, 0.62, 0.92],
            ground_color: [0.14, 0.13, 0.12],
            sun_direction: [-0.45, 0.68, -0.58],
            sun_color: [4.2, 3.7, 3.1],
            sun_angular_radius_deg: 2.0,
            is_uniform_furnace: false,
            exposure: 1.05,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 10. candle (Subsurface beeswax cylinder + small bright flame emitter)
// ---------------------------------------------------------------------------

pub fn build_candle_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Dark wooden tabletop
        GpuMaterial {
            base_color_roughness: [0.16, 0.10, 0.06, 0.48],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.22, 0.0],
            environment_state: [0.0, 0.2, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 1: Dark plaster alcove wall
        GpuMaterial::matte(0.14, 0.13, 0.12),
        // 2: Translucent warm beeswax cylinder (strong subsurface + warm translucency)
        GpuMaterial {
            base_color_roughness: [0.92, 0.78, 0.56, 0.36],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.44, 0.0, 0.18, 0.85],
            environment_state: [0.0, 0.0, 0.38, 0.0],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 3: Brass candlestick saucer
        GpuMaterial::metal(0.86, 0.64, 0.28, 0.26),
        // 4: Charred cotton wick
        GpuMaterial::matte(0.03, 0.025, 0.02),
        // 5: Bright small blackbody candle flame emitter (tests NEE + MIS variance)
        GpuMaterial::emissive(78.0, 42.0, 9.5),
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();

    // Tabletop and dark alcove backdrop
    push_quad(
        &mut triangles,
        Vec3::new(-2.5, 0.0, 2.0),
        Vec3::new(2.5, 0.0, 2.0),
        Vec3::new(2.5, 0.0, -1.2),
        Vec3::new(-2.5, 0.0, -1.2),
        0,
        1,
    );
    push_quad(
        &mut triangles,
        Vec3::new(-2.5, 0.0, -0.95),
        Vec3::new(2.5, 0.0, -0.95),
        Vec3::new(2.5, 2.5, -0.95),
        Vec3::new(-2.5, 2.5, -0.95),
        1,
        2,
    );

    // Brass saucer
    push_cylinder_mesh(
        &mut triangles,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.028, 0.0),
        0.18,
        0.21,
        24,
        3,
        3,
        true,
    );
    // Beeswax pillar
    let wax_aabb = push_cylinder_mesh(
        &mut triangles,
        Vec3::new(0.0, 0.028, 0.0),
        Vec3::new(0.0, 0.44, 0.0),
        0.095,
        0.090,
        28,
        2,
        4,
        true,
    );
    // Wick
    analytic_prims.push(GpuAnalyticPrim::curve_segment(
        Vec3::new(0.0, 0.44, 0.0),
        0.0035,
        Vec3::new(0.005, 0.475, 0.0),
        0.0022,
        4,
        5,
        0.0,
    ));
    // Teardrop flame emitter (stacked analytic spheres for smooth small area emitter)
    analytic_prims.push(GpuAnalyticPrim::sphere(Vec3::new(0.004, 0.505, 0.0), 0.024, 5, 6));
    analytic_prims.push(GpuAnalyticPrim::sphere(Vec3::new(0.006, 0.542, 0.0), 0.015, 5, 7));

    let objects = vec![
        SceneObjectRecord {
            identity: 4,
            name: "beeswax-candle-pillar".to_string(),
            kind: "mesh".to_string(),
            material_index: 2,
            position: [0.0, 0.23, 0.0],
            bounds_min: wax_aabb.min.to_array(),
            bounds_max: wax_aabb.max.to_array(),
        },
        SceneObjectRecord {
            identity: 6,
            name: "candle-flame-emitter".to_string(),
            kind: "sphere".to_string(),
            material_index: 5,
            position: [0.004, 0.505, 0.0],
            bounds_min: [-0.02, 0.48, -0.024],
            bounds_max: [0.028, 0.557, 0.024],
        },
    ];

    let mut scene = PhysicalSceneData {
        scene_name: "candle".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.42, 1.32],
            target: [0.0, 0.30, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 36.0,
            aperture: 0.010,
            focus_distance: 1.30,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.012, 0.016, 0.028],
            ground_color: [0.008, 0.008, 0.01],
            sun_direction: [0.0, 1.0, 0.0],
            sun_color: [0.0, 0.0, 0.0],
            sun_angular_radius_deg: 1.0,
            is_uniform_furnace: false,
            exposure: 1.25,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 11. campfire (Heterogeneous combustion volume + logs + embers + wet stones)
// ---------------------------------------------------------------------------

pub fn build_campfire_volume() -> VolumeGridData {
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

                let sway_x = 0.09 * fy * (fy * 5.0).sin();
                let sway_z = 0.05 * fy * (fy * 4.2 + 1.1).cos();
                let radial = ((wx - sway_x).powi(2) + (wz - sway_z).powi(2)).sqrt();
                let turb = fbm_3d(Vec3::new(wx * 5.5, wy * 3.8 - 1.2, wz * 5.5), 99);

                let flame_radius = 0.24 * (1.0 - fy * 1.65).max(0.0) + 0.08 * turb;
                let flame_mask = ((1.0 - radial / flame_radius.max(0.01)).clamp(0.0, 1.0))
                    * ((1.0 - (fy / 0.52)).clamp(0.0, 1.0)).powf(0.8);

                let core = (flame_mask * 1.4 - 0.35).clamp(0.0, 1.0);
                let emit_r = flame_mask * 26.0 + core * 36.0;
                let emit_g = flame_mask * 9.5 + core * 28.0;
                let emit_b = flame_mask * 1.2 + core * 11.0;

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

pub fn build_campfire_wet_granite_scene() -> PhysicalSceneData {
    let materials = vec![
        GpuMaterial {
            base_color_roughness: [0.42, 0.40, 0.38, 0.72],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.54, 0.0, 0.1, 0.0],
            environment_state: [0.85, 0.75, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        GpuMaterial {
            base_color_roughness: [0.22, 0.18, 0.14, 0.86],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.46, 0.0, 0.0, 0.0],
            environment_state: [0.65, 0.80, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        GpuMaterial {
            base_color_roughness: [0.05, 0.04, 0.035, 0.90],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.05, 0.85, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        GpuMaterial::emissive(34.0, 11.5, 1.8),
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();
    let mut objects = Vec::new();

    push_quad(
        &mut triangles,
        Vec3::new(-6.0, 0.0, 6.0),
        Vec3::new(6.0, 0.0, 6.0),
        Vec3::new(6.0, 0.0, -6.0),
        Vec3::new(-6.0, 0.0, -6.0),
        1,
        1,
    );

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

    push_cylinder_mesh(
        &mut triangles,
        Vec3::new(-0.44, 0.07, -0.18),
        Vec3::new(0.38, 0.20, 0.22),
        0.062,
        0.056,
        12,
        2,
        20,
        true,
    );
    push_cylinder_mesh(
        &mut triangles,
        Vec3::new(0.42, 0.07, -0.20),
        Vec3::new(-0.34, 0.21, 0.24),
        0.058,
        0.052,
        12,
        2,
        21,
        true,
    );
    push_cylinder_mesh(
        &mut triangles,
        Vec3::new(-0.10, 0.06, -0.40),
        Vec3::new(0.08, 0.16, 0.36),
        0.055,
        0.050,
        12,
        2,
        22,
        true,
    );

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
        scene_name: "campfire".to_string(),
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

// ---------------------------------------------------------------------------
// 12. smoke-shaft (Dark chamber + skylight slit + Tyndall god-ray smoke volume)
// ---------------------------------------------------------------------------

fn build_smoke_shaft_volume() -> VolumeGridData {
    let nx = 32u32;
    let ny = 40u32;
    let nz = 32u32;
    let bmin = [-1.4f32, 0.05, -1.4];
    let bmax = [1.4f32, 2.55, 1.4];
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

                let turb = fbm_3d(Vec3::new(wx * 2.2, wy * 1.8, wz * 2.2), 211);
                let wisps = fbm_3d(Vec3::new(wx * 5.0 + 1.3, wy * 3.5, wz * 5.0), 307);
                let radial = (wx * wx + wz * wz).sqrt();
                let env_mask = (1.0 - radial / 1.55).clamp(0.0, 1.0);
                let sigma_t = (0.35 + 1.35 * turb * wisps) * env_mask;
                majorant = majorant.max(sigma_t);
                voxels[((z * ny + y) * nx + x) as usize] = [sigma_t, 0.0, 0.0, 0.0];
            }
        }
    }

    VolumeGridData {
        bounds_min: bmin,
        bounds_max: bmax,
        dims: [nx, ny, nz],
        majorant: (majorant * 1.05).max(0.4),
        phase_g: 0.68,
        albedo: [0.86, 0.84, 0.82],
        emission_scale: 0.0,
        voxels,
    }
}

pub fn build_smoke_shaft_scene() -> PhysicalSceneData {
    let materials = vec![
        GpuMaterial::matte(0.14, 0.14, 0.15), // 0: dark architectural concrete walls
        GpuMaterial::matte(0.22, 0.21, 0.20), // 1: stone floor
        GpuMaterial::matte(0.32, 0.30, 0.28), // 2: stone plinth in shaft
    ];

    let mut triangles = Vec::new();
    // Floor
    push_quad(
        &mut triangles,
        Vec3::new(-1.8, 0.0, 2.2),
        Vec3::new(1.8, 0.0, 2.2),
        Vec3::new(1.8, 0.0, -1.8),
        Vec3::new(-1.8, 0.0, -1.8),
        1,
        1,
    );
    // Back, left, right walls
    push_quad(
        &mut triangles,
        Vec3::new(-1.8, 0.0, -1.8),
        Vec3::new(1.8, 0.0, -1.8),
        Vec3::new(1.8, 2.8, -1.8),
        Vec3::new(-1.8, 2.8, -1.8),
        0,
        2,
    );
    push_quad(
        &mut triangles,
        Vec3::new(-1.8, 0.0, 2.2),
        Vec3::new(-1.8, 0.0, -1.8),
        Vec3::new(-1.8, 2.8, -1.8),
        Vec3::new(-1.8, 2.8, 2.2),
        0,
        3,
    );
    push_quad(
        &mut triangles,
        Vec3::new(1.8, 0.0, -1.8),
        Vec3::new(1.8, 0.0, 2.2),
        Vec3::new(1.8, 2.8, 2.2),
        Vec3::new(1.8, 2.8, -1.8),
        0,
        4,
    );
    // Split ceiling leaving narrow skylight slit x in [-0.22, 0.22], z in [-0.65, 0.55]
    push_quad(
        &mut triangles,
        Vec3::new(-1.8, 2.8, -1.8),
        Vec3::new(-0.22, 2.8, -1.8),
        Vec3::new(-0.22, 2.8, 2.2),
        Vec3::new(-1.8, 2.8, 2.2),
        0,
        5,
    );
    push_quad(
        &mut triangles,
        Vec3::new(0.22, 2.8, -1.8),
        Vec3::new(1.8, 2.8, -1.8),
        Vec3::new(1.8, 2.8, 2.2),
        Vec3::new(0.22, 2.8, 2.2),
        0,
        6,
    );
    push_quad(
        &mut triangles,
        Vec3::new(-0.22, 2.8, -1.8),
        Vec3::new(0.22, 2.8, -1.8),
        Vec3::new(0.22, 2.8, -0.65),
        Vec3::new(-0.22, 2.8, -0.65),
        0,
        7,
    );
    push_quad(
        &mut triangles,
        Vec3::new(-0.22, 2.8, 0.55),
        Vec3::new(0.22, 2.8, 0.55),
        Vec3::new(0.22, 2.8, 2.2),
        Vec3::new(-0.22, 2.8, 2.2),
        0,
        8,
    );
    // Stone plinth catching the god-ray
    let plinth_b = push_oriented_box(
        &mut triangles,
        Vec3::new(0.35, 0.24, -0.15),
        Vec3::new(0.26, 0.24, 0.26),
        0.22,
        2,
        9,
    );

    let objects = vec![
        SceneObjectRecord {
            identity: 9,
            name: "chamber-stone-plinth".to_string(),
            kind: "mesh".to_string(),
            material_index: 2,
            position: [0.35, 0.24, -0.15],
            bounds_min: plinth_b.min.to_array(),
            bounds_max: plinth_b.max.to_array(),
        },
        SceneObjectRecord {
            identity: 10,
            name: "tyndall-smoke-column".to_string(),
            kind: "volume".to_string(),
            material_index: 0,
            position: [0.0, 1.3, 0.0],
            bounds_min: [-1.4, 0.05, -1.4],
            bounds_max: [1.4, 2.55, 1.4],
        },
    ];

    let mut scene = PhysicalSceneData {
        scene_name: "smoke-shaft".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 1.15, 2.45],
            target: [0.08, 1.05, -0.2],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 44.0,
            aperture: 0.0,
            focus_distance: 2.5,
        },
        objects,
        triangles,
        analytic_prims: Vec::new(),
        materials,
        lights: Vec::new(),
        volume: Some(build_smoke_shaft_volume()),
        environment: EnvironmentSettings {
            sky_color: [0.10, 0.16, 0.26],
            ground_color: [0.02, 0.02, 0.02],
            // Angled bright beam entering through the narrow skylight slit
            sun_direction: [-0.28, 0.94, -0.18],
            sun_color: [16.0, 14.5, 12.2],
            sun_angular_radius_deg: 1.4,
            is_uniform_furnace: false,
            exposure: 1.15,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 13. forest-canopy (Overhead pine boughs casting dappled light onto mossy floor)
// ---------------------------------------------------------------------------

fn build_forest_mist_volume() -> VolumeGridData {
    let nx = 24u32;
    let ny = 24u32;
    let nz = 24u32;
    let bmin = [-2.8f32, 0.05, -2.8];
    let bmax = [2.8f32, 3.2, 2.8];
    let mut voxels = vec![[0.0f32; 4]; (nx * ny * nz) as usize];
    let mut majorant = 0.08f32;

    for z in 0..nz {
        let wz = bmin[2] + (bmax[2] - bmin[2]) * (((z as f32) + 0.5) / (nz as f32));
        for y in 0..ny {
            let fy = ((y as f32) + 0.5) / (ny as f32);
            let wy = bmin[1] + (bmax[1] - bmin[1]) * fy;
            for x in 0..nx {
                let wx = bmin[0] + (bmax[0] - bmin[0]) * (((x as f32) + 0.5) / (nx as f32));
                let n = fbm_3d(Vec3::new(wx * 0.9, wy * 0.8, wz * 0.9), 401);
                let sigma_t = (0.06 + 0.16 * n) * (1.0 - 0.35 * fy);
                majorant = majorant.max(sigma_t);
                voxels[((z * ny + y) * nx + x) as usize] = [sigma_t, 0.0, 0.0, 0.0];
            }
        }
    }

    VolumeGridData {
        bounds_min: bmin,
        bounds_max: bmax,
        dims: [nx, ny, nz],
        majorant: (majorant * 1.05).max(0.1),
        phase_g: 0.62,
        albedo: [0.85, 0.88, 0.86],
        emission_scale: 0.0,
        voxels,
    }
}

pub fn build_forest_canopy_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Mossy forest floor
        GpuMaterial {
            base_color_roughness: [0.16, 0.28, 0.09, 0.88],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.46, 0.0, 0.0, 0.0],
            environment_state: [0.30, 0.72, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 1: Pine duff soil
        GpuMaterial::matte(0.22, 0.15, 0.09),
        // 2: Pine trunk / bough bark
        GpuMaterial::matte(0.24, 0.14, 0.09),
        // 3: Canopy pine needles (translucent green)
        GpuMaterial {
            base_color_roughness: [0.11, 0.30, 0.08, 0.36],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.46, 0.0, 0.2, 0.2],
            environment_state: [0.05, 0.05, 0.45, 0.2],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 4: Moss-draped forest boulder
        GpuMaterial {
            base_color_roughness: [0.28, 0.30, 0.25, 0.80],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.5, 0.0, 0.0, 0.0],
            environment_state: [0.35, 0.70, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();
    let mut objects = Vec::new();

    push_heightfield_grid(
        &mut triangles,
        28,
        28,
        -4.5,
        4.5,
        -4.5,
        4.5,
        |x, z| 0.12 * fbm_3d(Vec3::new(x * 0.7, 0.0, z * 0.7), 503),
        |x, _, z| {
            if fbm_3d(Vec3::new(x * 1.4, 0.5, z * 1.4), 509) > 0.48 {
                0
            } else {
                1
            }
        },
        1,
    );

    // Flanking pine tree trunks
    let trunks = [
        (Vec3::new(-1.8, 0.0, -1.6), Vec3::new(-1.75, 4.4, -1.55), 0.24f32, 0.18f32),
        (Vec3::new(1.9, 0.0, -1.9), Vec3::new(1.85, 4.6, -1.85), 0.26f32, 0.19f32),
        (Vec3::new(-2.4, 0.0, 0.6), Vec3::new(-2.3, 4.2, 0.65), 0.22f32, 0.16f32),
        (Vec3::new(2.2, 0.0, 0.4), Vec3::new(2.1, 4.3, 0.45), 0.23f32, 0.17f32),
    ];
    for (idx, (a, b, ra, rb)) in trunks.into_iter().enumerate() {
        let tb = push_cylinder_mesh(&mut triangles, a, b, ra, rb, 12, 2, (10 + idx) as u32, false);
        objects.push(SceneObjectRecord {
            identity: (10 + idx) as u32,
            name: format!("canopy-pine-trunk-{}", idx + 1),
            kind: "mesh".to_string(),
            material_index: 2,
            position: a.to_array(),
            bounds_min: tb.min.to_array(),
            bounds_max: tb.max.to_array(),
        });
    }

    // Overhead branching boughs with needle clusters forming natural light gaps
    let boughs = [
        (Vec3::new(-1.75, 2.35, -1.55), Vec3::new(-0.20, 2.15, -0.45)),
        (Vec3::new(1.85, 2.55, -1.85), Vec3::new(0.28, 2.25, -0.35)),
        (Vec3::new(-2.3, 2.25, 0.65), Vec3::new(-0.35, 2.05, 0.25)),
        (Vec3::new(2.1, 2.40, 0.45), Vec3::new(0.32, 2.10, 0.30)),
        (Vec3::new(-1.5, 2.95, -0.9), Vec3::new(0.45, 2.75, -0.95)),
        (Vec3::new(1.5, 3.05, -0.6), Vec3::new(-0.40, 2.85, 0.10)),
    ];
    let mut needle_id = 0u32;
    for (b_i, (a, b)) in boughs.into_iter().enumerate() {
        push_cylinder_mesh(&mut triangles, a, b, 0.055, 0.022, 8, 2, (20 + b_i) as u32, true);
        // Cluster of foliage discs + 55 curve needle sprays per bough
        for k in 0..55u32 {
            let t = (k as f32 + 0.5) / 55.0;
            let root = a.lerp(b, 0.15 + 0.85 * t);
            let ang = (needle_id as f32) * 2.3999632;
            let spread = Vec3::new(ang.cos(), -0.25 + 0.45 * hash_3d(needle_id as i32, 3, 7, 19), ang.sin()).normalize();
            let len = 0.28 + 0.18 * hash_3d(needle_id as i32, 9, 11, 23);
            let mid = root + spread * (len * 0.55);
            let tip = root + spread * len + Vec3::new(0.0, -0.06, 0.0);
            analytic_prims.push(GpuAnalyticPrim::curve_segment(root, 0.018, mid, 0.012, 3, 30, 0.0));
            analytic_prims.push(GpuAnalyticPrim::curve_segment(mid, 0.012, tip, 0.004, 3, 30, 0.5));
            needle_id += 1;
        }
    }

    // Forest floor boulders + fallen log
    push_displaced_boulder(&mut triangles, Vec3::new(-0.55, 0.18, -0.35), Vec3::new(0.32, 0.22, 0.28), 31, 4, 40);
    push_displaced_boulder(&mut triangles, Vec3::new(0.68, 0.14, 0.18), Vec3::new(0.24, 0.17, 0.22), 47, 4, 41);
    push_cylinder_mesh(
        &mut triangles,
        Vec3::new(-0.95, 0.12, 0.42),
        Vec3::new(0.55, 0.09, -0.78),
        0.095,
        0.075,
        12,
        2,
        42,
        true,
    );

    let mut scene = PhysicalSceneData {
        scene_name: "forest-canopy".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.85, 2.65],
            target: [0.0, 0.72, -0.5],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 46.0,
            aperture: 0.008,
            focus_distance: 2.6,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: Some(build_forest_mist_volume()),
        environment: EnvironmentSettings {
            sky_color: [0.30, 0.52, 0.88],
            ground_color: [0.10, 0.14, 0.07],
            sun_direction: [-0.30, 0.88, -0.38],
            sun_color: [7.8, 6.4, 4.2],
            sun_angular_radius_deg: 1.8,
            is_uniform_furnace: false,
            exposure: 1.05,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 14. creek (Shallow dielectric capillary-rippled water over submerged pebbles)
// ---------------------------------------------------------------------------

pub fn build_creek_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Clear shallow creek water (IOR 1.333, gentle Beer-Lambert turquoise tint)
        GpuMaterial::glass_dispersive(0.76, 0.95, 0.93, 1.333, 0.015, 55.8),
        // 1: Submerged wet sandy creek bed
        GpuMaterial {
            base_color_roughness: [0.34, 0.28, 0.21, 0.82],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.48, 0.0, 0.0, 0.0],
            environment_state: [0.95, 0.65, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 2: Wet dark basalt river pebble
        GpuMaterial {
            base_color_roughness: [0.30, 0.31, 0.33, 0.58],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.54, 0.0, 0.18, 0.0],
            environment_state: [0.95, 0.72, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 3: Warm ochre river cobble
        GpuMaterial {
            base_color_roughness: [0.48, 0.36, 0.24, 0.64],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.52, 0.0, 0.14, 0.0],
            environment_state: [0.90, 0.65, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 4: Wet bank mossy rock
        GpuMaterial {
            base_color_roughness: [0.36, 0.38, 0.32, 0.74],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.52, 0.0, 0.10, 0.0],
            environment_state: [0.80, 0.78, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
    ];

    let mut triangles = Vec::new();
    let mut objects = Vec::new();

    // Sculpted creek channel bed dipping to y = -0.22 in center, rising to banks at |x| > 0.9
    push_heightfield_grid(
        &mut triangles,
        32,
        32,
        -2.4,
        2.4,
        -2.4,
        2.4,
        |x, z| {
            let channel = ((x.abs() - 0.85) / 0.85).clamp(-1.0, 1.0);
            let base_y = -0.18 + 0.28 * (channel * 0.5 + 0.5).powf(1.6);
            base_y + 0.04 * fbm_3d(Vec3::new(x * 2.2, 0.0, z * 2.2), 601)
        },
        |x, _, _| if x.abs() > 1.05 { 4 } else { 1 },
        1,
    );

    // Capillary-rippled transparent creek water surface at y ~ 0.08
    let water_aabb = push_heightfield_grid(
        &mut triangles,
        36,
        36,
        -1.25,
        1.25,
        -2.2,
        2.2,
        |x, z| {
            0.08
                + 0.008 * (x * 9.0 + z * 5.0).sin()
                + 0.005 * (z * 14.0 - x * 6.5).cos()
                + 0.004 * (x * 19.0 + z * 17.0).sin()
        },
        |_, _, _| 0u32,
        2,
    );
    objects.push(SceneObjectRecord {
        identity: 2,
        name: "creek-capillary-water-surface".to_string(),
        kind: "mesh".to_string(),
        material_index: 0,
        position: [0.0, 0.08, 0.0],
        bounds_min: water_aabb.min.to_array(),
        bounds_max: water_aabb.max.to_array(),
    });

    // Submerged river pebbles on creek bed + wet bank boulders
    for i in 0..22u32 {
        let px = (hash_3d(i as i32, 3, 17, 613) - 0.5) * 1.45;
        let pz = (hash_3d(i as i32, 7, 29, 617) - 0.5) * 2.4;
        let rx = 0.06 + 0.08 * hash_3d(i as i32, 11, 5, 619);
        let ry = 0.04 + 0.04 * hash_3d(i as i32, 13, 7, 631);
        let rz = 0.06 + 0.07 * hash_3d(i as i32, 19, 11, 641);
        let mat = if i % 3 == 0 { 3u32 } else { 2u32 };
        push_displaced_boulder(
            &mut triangles,
            Vec3::new(px, -0.09, pz),
            Vec3::new(rx, ry, rz),
            700 + i * 13,
            mat,
            10 + i,
        );
    }
    for (idx, (bx, bz)) in [(-1.28, -0.6), (-1.18, 0.45), (1.24, -0.35), (1.32, 0.55)]
        .into_iter()
        .enumerate()
    {
        push_displaced_boulder(
            &mut triangles,
            Vec3::new(bx, 0.16, bz),
            Vec3::new(0.32, 0.24, 0.28),
            800 + (idx as u32) * 17,
            4,
            50 + (idx as u32),
        );
    }

    let mut scene = PhysicalSceneData {
        scene_name: "creek".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.92, 2.25],
            target: [0.0, 0.02, -0.15],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 42.0,
            aperture: 0.006,
            focus_distance: 2.3,
        },
        objects,
        triangles,
        analytic_prims: Vec::new(),
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.36, 0.62, 0.96],
            ground_color: [0.16, 0.15, 0.12],
            sun_direction: [0.46, 0.66, -0.59],
            sun_color: [5.4, 4.6, 3.5],
            sun_angular_radius_deg: 2.0,
            is_uniform_furnace: false,
            exposure: 1.0,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 15. snow-field (Sculpted snowdrifts + low golden sun + cool blue skylight)
// ---------------------------------------------------------------------------

pub fn build_snow_field_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Fresh alpine powder snow (high albedo, subsurface multiple scattering)
        GpuMaterial {
            base_color_roughness: [0.94, 0.96, 0.99, 0.42],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.31, 0.0, 0.12, 0.72],
            environment_state: [0.0, 0.0, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 1: Dark frost-rimmed alpine basalt outcrop
        GpuMaterial {
            base_color_roughness: [0.18, 0.19, 0.22, 0.84],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.54, 0.0, 0.0, 0.0],
            environment_state: [0.15, 0.65, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
    ];

    let mut triangles = Vec::new();
    let snow_aabb = push_heightfield_grid(
        &mut triangles,
        44,
        44,
        -5.0,
        5.0,
        -5.0,
        5.0,
        |x, z| {
            let drift1 = 0.34 * ((x * 0.72 + z * 0.45).sin() * 0.5 + 0.5).powf(1.4);
            let drift2 = 0.20 * ((x * 1.45 - z * 0.85).cos() * 0.5 + 0.5);
            let sastrugi = 0.11 * fbm_3d(Vec3::new(x * 1.8, 0.0, z * 0.65), 727);
            drift1 + drift2 + sastrugi - 0.18
        },
        |_, _, _| 0u32,
        1,
    );

    let rock_b = push_displaced_boulder(
        &mut triangles,
        Vec3::new(-0.92, 0.14, -0.55),
        Vec3::new(0.38, 0.26, 0.32),
        733,
        1,
        2,
    );
    push_displaced_boulder(
        &mut triangles,
        Vec3::new(1.15, 0.10, -1.35),
        Vec3::new(0.45, 0.28, 0.36),
        739,
        1,
        3,
    );

    let objects = vec![
        SceneObjectRecord {
            identity: 1,
            name: "sculpted-snow-drifts".to_string(),
            kind: "mesh".to_string(),
            material_index: 0,
            position: [0.0, 0.15, 0.0],
            bounds_min: snow_aabb.min.to_array(),
            bounds_max: snow_aabb.max.to_array(),
        },
        SceneObjectRecord {
            identity: 2,
            name: "alpine-basalt-outcrop".to_string(),
            kind: "mesh".to_string(),
            material_index: 1,
            position: [-0.92, 0.14, -0.55],
            bounds_min: rock_b.min.to_array(),
            bounds_max: rock_b.max.to_array(),
        },
    ];

    let mut scene = PhysicalSceneData {
        scene_name: "snow-field".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.95, 3.10],
            target: [0.0, 0.28, -0.60],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 42.0,
            aperture: 0.008,
            focus_distance: 3.1,
        },
        objects,
        triangles,
        analytic_prims: Vec::new(),
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            // Deep cobalt winter skylight filling shadows cool blue
            sky_color: [0.22, 0.46, 0.96],
            ground_color: [0.55, 0.64, 0.80],
            // Low golden sun raking across snowdrift crests
            sun_direction: [-0.84, 0.22, -0.49],
            sun_color: [5.6, 3.3, 1.6],
            sun_angular_radius_deg: 2.0,
            is_uniform_furnace: false,
            exposure: 0.92,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 16. human-skin (Organic sculpted bust with layered subsurface scattering)
// ---------------------------------------------------------------------------

pub fn build_human_skin_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Warm layered subsurface skin (epidermal oil clearcoat + dermal scatter)
        GpuMaterial {
            base_color_roughness: [0.76, 0.52, 0.42, 0.40],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.40, 0.0, 0.16, 0.82],
            environment_state: [0.04, 0.02, 0.18, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
        // 1: Dark matte studio cyclorama
        GpuMaterial::matte(0.09, 0.095, 0.11),
        // 2: Warm studio key softbox
        GpuMaterial::emissive(14.5, 12.2, 9.8),
        // 3: Cool studio rim light (highlights subsurface silhouette)
        GpuMaterial::emissive(9.0, 11.5, 16.0),
    ];

    let mut triangles = Vec::new();
    let mut aabb = Aabb::empty();

    // Backdrop wall & floor
    push_quad(
        &mut triangles,
        Vec3::new(-3.0, -0.45, -1.2),
        Vec3::new(3.0, -0.45, -1.2),
        Vec3::new(3.0, 2.2, -1.2),
        Vec3::new(-3.0, 2.2, -1.2),
        1,
        1,
    );
    // Key light (front-left)
    push_quad(
        &mut triangles,
        Vec3::new(-1.35, 0.15, 0.55),
        Vec3::new(-0.95, 0.15, 1.15),
        Vec3::new(-0.95, 1.05, 1.15),
        Vec3::new(-1.35, 1.05, 0.55),
        2,
        2,
    );
    // Cool rim light (back-right)
    push_quad(
        &mut triangles,
        Vec3::new(0.85, 0.20, -0.75),
        Vec3::new(1.25, 0.20, -0.25),
        Vec3::new(1.25, 1.15, -0.25),
        Vec3::new(0.85, 1.15, -0.75),
        3,
        3,
    );

    // Parametric smooth organic sculpted head (cranium, cheeks, brow, nose bridge, chin)
    let stacks = 28usize;
    let slices = 36usize;
    let head_center = Vec3::new(0.0, 0.34, 0.0);
    let mut grid = vec![Vec3::ZERO; (stacks + 1) * (slices + 1)];
    for st in 0..=stacks {
        let v = (st as f32) / (stacks as f32);
        let theta = v * std::f32::consts::PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        for sl in 0..=slices {
            let u = (sl as f32) / (slices as f32);
            let phi = u * std::f32::consts::TAU;
            let dx = sin_t * phi.sin();
            let dy = cos_t;
            let dz = sin_t * phi.cos(); // +Z faces camera
            // Cranium ellipsoid with tapered jaw
            let jaw_taper = if dy < 0.0 { 1.0 + 0.26 * dy } else { 1.0 };
            let mut rx = 0.155 * jaw_taper;
            let ry = 0.205;
            let mut rz = 0.178 * (0.94 + 0.06 * (dy * 0.5 + 0.5));
            // Subtle nose ridge on +Z face
            let nose_mask = (dz.max(0.0)).powf(12.0) * (1.0 - ((dy + 0.05) / 0.28).abs()).clamp(0.0, 1.0);
            rz += 0.036 * nose_mask;
            // Subtle brow ridge
            let brow_mask = (dz.max(0.0)).powf(5.0) * (1.0 - ((dy - 0.24) / 0.14).abs()).clamp(0.0, 1.0);
            rz += 0.014 * brow_mask;
            // Cheekbone contour
            let cheek_mask = (dx.abs() * dz.max(0.0)).powf(2.0) * (1.0 - ((dy + 0.08) / 0.26).abs()).clamp(0.0, 1.0);
            rx += 0.015 * cheek_mask;

            let p = head_center + Vec3::new(dx * rx, dy * ry, dz * rz);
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
            let n00 = (grid[i00] - head_center).normalize_or_zero();
            let n10 = (grid[i10] - head_center).normalize_or_zero();
            let n01 = (grid[i01] - head_center).normalize_or_zero();
            let n11 = (grid[i11] - head_center).normalize_or_zero();
            if st > 0 {
                triangles.push(
                    GpuTriangle::from_vertices(grid[i00], grid[i01], grid[i10], 0, 10)
                        .with_normals(n00, n01, n10),
                );
            }
            if st + 1 < stacks {
                triangles.push(
                    GpuTriangle::from_vertices(grid[i10], grid[i01], grid[i11], 0, 10)
                        .with_normals(n10, n01, n11),
                );
            }
        }
    }
    // Smooth neck + rounded shoulders bust base
    let neck_b = push_cylinder_mesh(
        &mut triangles,
        Vec3::new(0.0, 0.02, -0.015),
        Vec3::new(0.0, 0.19, -0.01),
        0.082,
        0.072,
        24,
        0,
        10,
        true,
    );
    aabb.grow_aabb(&neck_b);
    let shoulder_b = push_displaced_boulder(
        &mut triangles,
        Vec3::new(0.0, -0.08, -0.02),
        Vec3::new(0.32, 0.14, 0.15),
        1,
        0,
        10,
    );
    aabb.grow_aabb(&shoulder_b);

    let objects = vec![SceneObjectRecord {
        identity: 10,
        name: "sculpted-human-skin-bust".to_string(),
        kind: "mesh".to_string(),
        material_index: 0,
        position: [0.0, 0.25, 0.0],
        bounds_min: aabb.min.to_array(),
        bounds_max: aabb.max.to_array(),
    }];

    let mut scene = PhysicalSceneData {
        scene_name: "human-skin".to_string(),
        camera: PhysicalCamera {
            origin: [0.10, 0.34, 1.08],
            target: [0.0, 0.28, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 34.0,
            aperture: 0.010,
            focus_distance: 1.05,
        },
        objects,
        triangles,
        analytic_prims: Vec::new(),
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.04, 0.045, 0.06],
            ground_color: [0.02, 0.02, 0.025],
            sun_direction: [0.0, 1.0, 0.0],
            sun_color: [0.0, 0.0, 0.0],
            sun_angular_radius_deg: 1.0,
            is_uniform_furnace: false,
            exposure: 1.1,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 17. hair-fur (280+ smooth flowing tapered hair/fur curve strands over scalp)
// ---------------------------------------------------------------------------

pub fn build_hair_fur_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Glossy chestnut-auburn hair fiber (dual-lobe specular + fiber sheen)
        GpuMaterial {
            base_color_roughness: [0.24, 0.11, 0.055, 0.24],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.55, 0.0, 0.48, 0.10],
            environment_state: [0.0, 0.0, 0.14, 0.78],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 1: Warmer sunlit highlight strands
        GpuMaterial {
            base_color_roughness: [0.38, 0.18, 0.08, 0.22],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.55, 0.0, 0.52, 0.12],
            environment_state: [0.0, 0.0, 0.18, 0.80],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 2: Dark matte scalp form
        GpuMaterial::matte(0.06, 0.04, 0.03),
        // 3: Studio backdrop
        GpuMaterial::matte(0.11, 0.11, 0.13),
        // 4: Overhead warm key strip (draws crisp Kajiya-Kay / Marschner ribbon highlight)
        GpuMaterial::emissive(16.0, 14.2, 11.8),
        // 5: Cool back rim light
        GpuMaterial::emissive(10.0, 12.2, 16.5),
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();

    push_quad(
        &mut triangles,
        Vec3::new(-2.5, -0.5, -1.1),
        Vec3::new(2.5, -0.5, -1.1),
        Vec3::new(2.5, 2.0, -1.1),
        Vec3::new(-2.5, 2.0, -1.1),
        3,
        1,
    );
    push_quad(
        &mut triangles,
        Vec3::new(-0.9, 1.35, 0.15),
        Vec3::new(0.9, 1.35, 0.15),
        Vec3::new(0.9, 1.35, 0.75),
        Vec3::new(-0.9, 1.35, 0.75),
        4,
        2,
    );
    push_quad(
        &mut triangles,
        Vec3::new(0.75, 0.1, -0.75),
        Vec3::new(1.15, 0.1, -0.35),
        Vec3::new(1.15, 1.05, -0.35),
        Vec3::new(0.75, 1.05, -0.75),
        5,
        3,
    );

    // Curved scalp dome sphere
    let scalp_c = Vec3::new(0.0, 0.24, 0.0);
    let scalp_r = 0.20f32;
    analytic_prims.push(GpuAnalyticPrim::sphere(scalp_c, scalp_r, 2, 10));

    // 300 smooth flowing tapered hair/fur curve strands (4 segments each = 1200 primitives)
    let mut hair_aabb = Aabb::empty();
    let strand_count = 300u32;
    for i in 0..strand_count {
        let u = (i as f32 + 0.5) / (strand_count as f32);
        let theta = 0.08 + u.sqrt() * 1.15;
        let phi = (i as f32) * 2.3999632;
        let dir = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
        let root = scalp_c + dir * (scalp_r + 0.002);
        let outward = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
        let tangent = Vec3::new(-outward.z, 0.0, outward.x);
        let length = 0.34 + 0.18 * hash_3d(i as i32, 7, 13, 811);
        let wave_freq = 9.0 + 4.0 * hash_3d(i as i32, 17, 23, 821);
        let wave_phase = hash_3d(i as i32, 29, 31, 823) * std::f32::consts::TAU;
        let mat = if i % 4 == 0 { 1u32 } else { 0u32 };

        let mut prev = root;
        for seg in 0..4u32 {
            let s0 = (seg as f32) / 4.0;
            let s1 = ((seg + 1) as f32) / 4.0;
            let wave = 0.018 * (s1 * wave_freq + wave_phase).sin();
            let drape_out = outward * (0.14 * s1.powf(0.75)) + tangent * wave;
            let drape_down = Vec3::new(0.0, -length * s1 * s1, 0.0) + dir * (0.045 * s1);
            let next = root + drape_out + drape_down;
            let r0 = 0.0042 * (1.0 - 0.72 * s0);
            let r1 = 0.0042 * (1.0 - 0.72 * s1);
            let prim = GpuAnalyticPrim::curve_segment(prev, r0, next, r1, mat, 11, s0);
            hair_aabb.grow_aabb(&prim.bounds());
            analytic_prims.push(prim);
            prev = next;
        }
    }

    let objects = vec![SceneObjectRecord {
        identity: 11,
        name: "flowing-hair-fur-strands-300".to_string(),
        kind: "curve_strands".to_string(),
        material_index: 0,
        position: [0.0, 0.22, 0.0],
        bounds_min: hair_aabb.min.to_array(),
        bounds_max: hair_aabb.max.to_array(),
    }];

    let mut scene = PhysicalSceneData {
        scene_name: "hair-fur".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.26, 1.02],
            target: [0.0, 0.16, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 38.0,
            aperture: 0.006,
            focus_distance: 1.0,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.05, 0.06, 0.08],
            ground_color: [0.02, 0.02, 0.025],
            sun_direction: [-0.4, 0.7, 0.5],
            sun_color: [1.6, 1.4, 1.2],
            sun_angular_radius_deg: 2.0,
            is_uniform_furnace: false,
            exposure: 1.15,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 18. twilight-forest (HDR twilight clearing + pine silhouettes + campfire)
// ---------------------------------------------------------------------------

pub fn build_twilight_forest_scene() -> PhysicalSceneData {
    let mut scene = build_campfire_wet_granite_scene();
    scene.scene_name = "twilight-forest".to_string();

    // Append dark silhouette pine bark & conifer needle materials
    let mat_trunk = scene.materials.len() as u32;
    scene.materials.push(GpuMaterial::matte(0.08, 0.055, 0.04));
    let mat_pine = scene.materials.len() as u32;
    scene.materials.push(GpuMaterial {
        base_color_roughness: [0.045, 0.11, 0.055, 0.74],
        emission_metallic: [0.0, 0.0, 0.0, 0.0],
        optics: [1.46, 0.0, 0.0, 0.0],
        environment_state: [0.25, 0.30, 0.0, 0.0],
        flags_and_extra: [0.0, 1.0, 0.0, 0.0],
    });

    // Ring of tall twilight pine silhouettes framing the clearing
    let tree_positions = [
        (-2.8f32, -2.6f32, 4.4f32),
        (-1.4, -3.5, 5.2),
        (0.2, -3.9, 5.0),
        (1.6, -3.4, 4.8),
        (2.9, -2.5, 4.5),
        (-3.4, -1.0, 4.2),
        (3.4, -0.9, 4.1),
    ];
    for (idx, (tx, tz, height)) in tree_positions.into_iter().enumerate() {
        let oid = (100 + idx) as u32;
        push_cylinder_mesh(
            &mut scene.triangles,
            Vec3::new(tx, 0.0, tz),
            Vec3::new(tx, height * 0.72, tz),
            0.14,
            0.05,
            8,
            mat_trunk,
            oid,
            false,
        );
        for tier in 0..4 {
            let f = (tier as f32) / 4.0;
            let base_y = height * (0.20 + 0.18 * f);
            let apex_y = base_y + height * 0.34;
            let radius = (0.95 - 0.18 * (tier as f32)).max(0.32);
            push_cone_mesh(
                &mut scene.triangles,
                Vec3::new(tx, base_y, tz),
                Vec3::new(tx, apex_y, tz),
                radius,
                10,
                mat_pine,
                oid,
            );
        }
    }

    scene.camera = PhysicalCamera {
        origin: [0.0, 0.92, 2.95],
        target: [0.0, 0.62, -0.5],
        up: [0.0, 1.0, 0.0],
        fov_degrees: 46.0,
        aperture: 0.010,
        focus_distance: 2.8,
    };
    scene.environment = EnvironmentSettings {
        sky_color: [0.032, 0.072, 0.195],
        ground_color: [0.010, 0.014, 0.024],
        sun_direction: [0.35, 0.14, -0.92],
        sun_color: [0.18, 0.24, 0.48],
        sun_angular_radius_deg: 2.2,
        is_uniform_furnace: false,
        exposure: 1.15,
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 19. mountain-flythrough (Multiscale alpine volcanic peak + forested ridges)
// ---------------------------------------------------------------------------

pub fn build_mountain_flythrough_scene() -> PhysicalSceneData {
    let materials = vec![
        // 0: Alpine valley water / glacial tarn
        GpuMaterial::glass_dispersive(0.45, 0.72, 0.88, 1.333, 0.04, 55.0),
        // 1: Lower forested conifer slopes
        GpuMaterial::matte(0.08, 0.17, 0.07),
        // 2: Mid-elevation dark volcanic basalt rock
        GpuMaterial::matte(0.24, 0.22, 0.21),
        // 3: High-altitude sunlit glacial snowcap
        GpuMaterial {
            base_color_roughness: [0.90, 0.93, 0.97, 0.46],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.31, 0.0, 0.06, 0.45],
            environment_state: [0.0, 0.0, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
    ];

    let mut triangles = Vec::new();
    let peak_x = 0.0f32;
    let peak_z = -6.0f32;

    let terrain_aabb = push_heightfield_grid(
        &mut triangles,
        64,
        64,
        -24.0,
        24.0,
        -26.0,
        14.0,
        |x, z| {
            let dx = x - peak_x;
            let dz = z - peak_z;
            let dist = (dx * dx + dz * dz).sqrt();
            // Stratovolcano cone + secondary sub-peak shoulder
            let main_cone = 11.5 * (-dist * 0.095).exp();
            let sub_dx = x + 6.2;
            let sub_dz = z + 3.2;
            let sub_cone = 5.4 * (-(sub_dx * sub_dx + sub_dz * sub_dz).sqrt() * 0.16).exp();
            // Radial eroded glacier gullies
            let angle = dz.atan2(dx);
            let ridge_noise = fbm_3d(Vec3::new(x * 0.18, 0.0, z * 0.18), 911);
            let gullies = 0.65 * (angle * 9.0 + ridge_noise * 3.0).sin().abs() * (dist * 0.14).clamp(0.0, 1.0);
            let foothill = 1.8 * fbm_3d(Vec3::new(x * 0.11, 0.5, z * 0.11), 919);
            (main_cone + sub_cone + foothill - gullies).max(0.0)
        },
        |x, y, z| {
            let snow_line = 5.6 + 1.1 * fbm_3d(Vec3::new(x * 0.35, y * 0.2, z * 0.35), 929);
            let tree_line = 3.2 + 0.6 * fbm_3d(Vec3::new(x * 0.4, 0.0, z * 0.4), 937);
            if y >= snow_line {
                3
            } else if y >= tree_line {
                2
            } else {
                1
            }
        },
        1,
    );

    // Subtle alpine valley tarn
    push_quad(
        &mut triangles,
        Vec3::new(-4.5, 0.55, 1.5),
        Vec3::new(4.5, 0.55, 1.5),
        Vec3::new(4.5, 0.55, 7.5),
        Vec3::new(-4.5, 0.55, 7.5),
        0,
        2,
    );

    let objects = vec![SceneObjectRecord {
        identity: 1,
        name: "alpine-stratovolcano-terrain".to_string(),
        kind: "mesh".to_string(),
        material_index: 3,
        position: [peak_x, 5.5, peak_z],
        bounds_min: terrain_aabb.min.to_array(),
        bounds_max: terrain_aabb.max.to_array(),
    }];

    let mut scene = PhysicalSceneData {
        scene_name: "mountain-flythrough".to_string(),
        camera: PhysicalCamera {
            origin: [1.5, 4.6, 13.8],
            target: [0.0, 4.4, -6.0],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 44.0,
            aperture: 0.0,
            focus_distance: 20.0,
        },
        objects,
        triangles,
        analytic_prims: Vec::new(),
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.24, 0.50, 0.95],
            ground_color: [0.16, 0.20, 0.18],
            sun_direction: [-0.68, 0.42, 0.60],
            sun_color: [5.4, 4.2, 2.8],
            sun_angular_radius_deg: 1.6,
            is_uniform_furnace: false,
            exposure: 0.95,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// 20. microscopic-zoom (1 mm macro dewdrop resting on moss/bark micro-ridges)
// ---------------------------------------------------------------------------

pub fn build_microscopic_zoom_scene() -> PhysicalSceneData {
    // Represented at 100x macro scale (0.14 scene units = 1.4 mm physical dewdrop)
    // so ray epsilon 1e-4 stays 1400x smaller than the droplet radius with crisp thin-lens DOF.
    let materials = vec![
        // 0: Pure translucent water dewdrop (IOR 1.333, Abbe 55.8)
        GpuMaterial::glass_dispersive(0.96, 0.99, 1.0, 1.333, 0.01, 55.8),
        // 1: Micro-cellular lush green moss cushion
        GpuMaterial {
            base_color_roughness: [0.18, 0.46, 0.10, 0.68],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.46, 0.0, 0.14, 0.35],
            environment_state: [0.45, 0.40, 0.36, 0.0],
            flags_and_extra: [1.0, 1.0, 0.0, 0.0],
        },
        // 2: Dark wet bark micro-ridge substrate
        GpuMaterial {
            base_color_roughness: [0.22, 0.13, 0.08, 0.76],
            emission_metallic: [0.0, 0.0, 0.0, 0.0],
            optics: [1.50, 0.0, 0.12, 0.0],
            environment_state: [0.65, 0.72, 0.0, 0.0],
            flags_and_extra: [0.0, 1.0, 0.0, 0.0],
        },
    ];

    let mut triangles = Vec::new();
    let mut analytic_prims = Vec::new();

    // Micro-ridged bark/moss substrate
    let sub_aabb = push_heightfield_grid(
        &mut triangles,
        36,
        36,
        -0.85,
        0.85,
        -0.85,
        0.85,
        |x, z| {
            let cell = 0.032 * fbm_3d(Vec3::new(x * 11.0, 0.0, z * 11.0), 971);
            let ridge = 0.022 * ((x * 16.0).sin() * (z * 12.0).cos());
            cell + ridge - 0.02
        },
        |x, y, z| {
            if y > 0.005 || fbm_3d(Vec3::new(x * 7.0, 0.5, z * 7.0), 977) > 0.45 {
                1
            } else {
                2
            }
        },
        1,
    );

    // Primary 1.4 mm dewdrop + two tiny 0.45 mm satellite micro-droplets
    let main_drop = Vec3::new(0.0, 0.145, 0.02);
    analytic_prims.push(GpuAnalyticPrim::sphere(main_drop, 0.145, 0, 2));
    analytic_prims.push(GpuAnalyticPrim::sphere(Vec3::new(-0.22, 0.055, 0.10), 0.048, 0, 3));
    analytic_prims.push(GpuAnalyticPrim::sphere(Vec3::new(0.21, 0.050, -0.06), 0.042, 0, 4));

    // Tiny velvet moss micro-fibrils around the dewdrop
    for i in 0..140u32 {
        let ang = (i as f32) * 2.3999632;
        let dist = 0.16 + 0.52 * ((i as f32 + 0.5) / 140.0).sqrt();
        let bx = ang.cos() * dist;
        let bz = ang.sin() * dist;
        let root = Vec3::new(bx, 0.0, bz);
        let tip = root
            + Vec3::new(
                0.025 * (ang * 2.0).cos(),
                0.045 + 0.035 * hash_3d(i as i32, 3, 7, 983),
                0.025 * (ang * 2.0).sin(),
            );
        analytic_prims.push(GpuAnalyticPrim::curve_segment(
            root, 0.0045, tip, 0.0012, 1, 5, 0.0,
        ));
    }

    let objects = vec![
        SceneObjectRecord {
            identity: 1,
            name: "micro-bark-moss-substrate-1mm".to_string(),
            kind: "mesh".to_string(),
            material_index: 1,
            position: [0.0, 0.0, 0.0],
            bounds_min: sub_aabb.min.to_array(),
            bounds_max: sub_aabb.max.to_array(),
        },
        SceneObjectRecord {
            identity: 2,
            name: "dewdrop-1mm-macro".to_string(),
            kind: "sphere".to_string(),
            material_index: 0,
            position: main_drop.to_array(),
            bounds_min: [-0.145, 0.0, -0.125],
            bounds_max: [0.145, 0.29, 0.165],
        },
    ];

    let mut scene = PhysicalSceneData {
        scene_name: "microscopic-zoom".to_string(),
        camera: PhysicalCamera {
            origin: [0.0, 0.24, 0.78],
            target: [0.0, 0.13, 0.02],
            up: [0.0, 1.0, 0.0],
            fov_degrees: 34.0,
            // Shallow macro thin-lens depth of field locked sharply on the dewdrop front surface
            aperture: 0.042,
            focus_distance: 0.74,
        },
        objects,
        triangles,
        analytic_prims,
        materials,
        lights: Vec::new(),
        volume: None,
        environment: EnvironmentSettings {
            sky_color: [0.40, 0.64, 0.94],
            ground_color: [0.12, 0.20, 0.08],
            sun_direction: [-0.42, 0.56, -0.71],
            sun_color: [6.0, 5.2, 3.8],
            sun_angular_radius_deg: 2.0,
            is_uniform_furnace: false,
            exposure: 1.05,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

// ---------------------------------------------------------------------------
// Backwards-compatible legacy combined preset alias (`pine-needles-leaf`)
// ---------------------------------------------------------------------------

pub fn build_pine_needles_leaf_scene() -> PhysicalSceneData {
    build_pine_needles_scene()
}

/// Resolve any of the 20 canonical Reference Lab scene names (plus concise aliases).
pub fn build_preset_scene(name: &str) -> Result<PhysicalSceneData> {
    match name {
        "white-furnace" | "furnace" => Ok(build_white_furnace_scene()),
        "cornell-box" | "cornell" => Ok(build_cornell_box_scene()),
        "rough-metal-spheres" => Ok(build_rough_metal_spheres_scene()),
        "glass-caustics" => Ok(build_glass_caustics_scene()),
        "backlit-leaf" | "leaf" => Ok(build_backlit_leaf_scene()),
        "pine-needles" | "pine" | "pine-needles-leaf" => Ok(build_pine_needles_scene()),
        "moving-grass" => Ok(build_moving_grass_scene()),
        "bark-closeup" => Ok(build_bark_closeup_scene()),
        "wet-granite" => Ok(build_wet_granite_scene()),
        "candle" => Ok(build_candle_scene()),
        "campfire" | "campfire-wet-granite" => Ok(build_campfire_wet_granite_scene()),
        "smoke-shaft" => Ok(build_smoke_shaft_scene()),
        "forest-canopy" => Ok(build_forest_canopy_scene()),
        "creek" => Ok(build_creek_scene()),
        "snow-field" => Ok(build_snow_field_scene()),
        "human-skin" => Ok(build_human_skin_scene()),
        "hair-fur" => Ok(build_hair_fur_scene()),
        "twilight-forest" => Ok(build_twilight_forest_scene()),
        "mountain-flythrough" => Ok(build_mountain_flythrough_scene()),
        "microscopic-zoom" => Ok(build_microscopic_zoom_scene()),
        other => anyhow::bail!(
            "Unknown preset scene '{other}'. Expected one of: {}",
            ALL_REFERENCE_LAB_SCENES.join(", ")
        ),
    }
}

/// Recommended maximum path bounce depth per canonical reference lab scene.
pub fn recommended_max_bounces(name: &str) -> u32 {
    match name {
        "white-furnace" | "cornell-box" | "glass-caustics" | "creek" | "microscopic-zoom" => 12,
        "candle" | "snow-field" | "human-skin" => 10,
        _ => 8,
    }
}
