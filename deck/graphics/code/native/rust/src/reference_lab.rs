use anyhow::Result;
use glam::Vec3;

use crate::bvh::{GpuAnalyticPrim, GpuTriangle, PRIM_TYPE_CURVE, PRIM_TYPE_SPHERE};
use crate::path_tracer::{
    EnvironmentSettings, GpuMaterial, PhysicalCamera, PhysicalSceneData, SceneObjectRecord,
    VolumeGridData,
};

pub const ALL_REFERENCE_LAB_SCENES: [&str; 20] = [
    "white-furnace", "cornell-box", "rough-metal-spheres", "glass-caustics", "backlit-leaf",
    "pine-needles", "moving-grass", "bark-closeup", "wet-granite", "candle",
    "campfire", "smoke-shaft", "forest-canopy", "creek", "snow-field",
    "human-skin", "hair-fur", "twilight-forest", "mountain-flythrough", "microscopic-zoom",
];

fn hash_3d(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x.wrapping_mul(374761393) as u32)
        ^ (y.wrapping_mul(668265263) as u32)
        ^ (z.wrapping_mul(2147483647) as u32)
        ^ seed.wrapping_mul(1274126177);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) as f32) / (u32::MAX as f32)
}

fn value_noise_3d(p: Vec3, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let (ix, iy, iz) = (i.x as i32, i.y as i32, i.z as i32);
    let c000 = hash_3d(ix, iy, iz, seed);
    let c100 = hash_3d(ix + 1, iy, iz, seed);
    let c010 = hash_3d(ix, iy + 1, iz, seed);
    let c110 = hash_3d(ix + 1, iy + 1, iz, seed);
    let c001 = hash_3d(ix, iy, iz + 1, seed);
    let c101 = hash_3d(ix + 1, iy, iz + 1, seed);
    let c011 = hash_3d(ix, iy + 1, iz + 1, seed);
    let c111 = hash_3d(ix + 1, iy + 1, iz + 1, seed);
    let x00 = c000 + (c100 - c000) * u.x;
    let x10 = c010 + (c110 - c010) * u.x;
    let x01 = c001 + (c101 - c001) * u.x;
    let x11 = c011 + (c111 - c011) * u.x;
    (x00 + (x10 - x00) * u.y) + ((x01 + (x11 - x01) * u.y) - (x00 + (x10 - x00) * u.y)) * u.z
}

fn fbm_3d(p: Vec3, seed: u32) -> f32 {
    value_noise_3d(p, seed) * 0.54
        + value_noise_3d(p * 2.07 + Vec3::new(3.1, -1.7, 2.4), seed + 17) * 0.28
        + value_noise_3d(p * 4.19 + Vec3::new(-2.2, 4.3, -1.9), seed + 37) * 0.13
        + value_noise_3d(p * 8.31 + Vec3::new(1.1, 2.7, 5.2), seed + 73) * 0.05
}

pub fn build_campfire_volume() -> VolumeGridData {
    let (nx, ny, nz) = (32u32, 48u32, 32u32);
    let bmin = [-0.55f32, 0.05, -0.55];
    let bmax = [0.55f32, 1.45, 0.55];
    let mut voxels = vec![[0.0f32; 4]; (nx * ny * nz) as usize];
    let mut majorant = 0.1f32;
    for z in 0..nz {
        let wz = bmin[2] + (bmax[2] - bmin[2]) * ((z as f32) + 0.5) / (nz as f32);
        for y in 0..ny {
            let fy = ((y as f32) + 0.5) / (ny as f32);
            let wy = bmin[1] + (bmax[1] - bmin[1]) * fy;
            for x in 0..nx {
                let wx = bmin[0] + (bmax[0] - bmin[0]) * ((x as f32) + 0.5) / (nx as f32);
                let sway_x = 0.09 * fy * (fy * 5.0).sin();
                let sway_z = 0.05 * fy * (fy * 4.2 + 1.1).cos();
                let radial = ((wx - sway_x).powi(2) + (wz - sway_z).powi(2)).sqrt();
                let turb = fbm_3d(Vec3::new(wx * 5.5, wy * 3.8 - 1.2, wz * 5.5), 99);
                let flame_radius = 0.24 * (1.0 - fy * 1.65).max(0.0) + 0.08 * turb;
                let flame_mask = ((1.0 - radial / flame_radius.max(0.01)).clamp(0.0, 1.0))
                    * ((1.0 - (fy / 0.52)).clamp(0.0, 1.0)).powf(0.8);
                let core = (flame_mask * 1.4 - 0.35).clamp(0.0, 1.0);
                let smoke_radial = (1.0 - radial / (0.18 + 0.30 * fy)).clamp(0.0, 1.0);
                let smoke_height = ((fy - 0.16) / 0.24).clamp(0.0, 1.0) * ((1.0 - fy) / 0.22).clamp(0.0, 1.0);
                let sigma_t = (smoke_radial * smoke_height * (0.45 + 1.35 * turb) * 3.4).max(0.0) + flame_mask * 1.4;
                majorant = majorant.max(sigma_t);
                voxels[((z * ny + y) * nx + x) as usize] = [
                    sigma_t,
                    flame_mask * 26.0 + core * 36.0,
                    flame_mask * 9.5 + core * 28.0,
                    flame_mask * 1.2 + core * 11.0,
                ];
            }
        }
    }
    VolumeGridData {
        bounds_min: bmin, bounds_max: bmax, dims: [nx, ny, nz],
        majorant: (majorant * 1.05).max(0.5), phase_g: 0.38,
        albedo: [0.64, 0.60, 0.56], emission_scale: 1.0, voxels,
    }
}

fn convert_fate_lab_scene(src: crate::LabScene) -> PhysicalSceneData {
    let materials: Vec<GpuMaterial> = src.materials.borrow().iter().map(|m| GpuMaterial {
        base_color_roughness: [m.base_r as f32, m.base_g as f32, m.base_b as f32, m.roughness as f32],
        emission_metallic: [m.emission_r as f32, m.emission_g as f32, m.emission_b as f32, m.metallic as f32],
        optics: [m.ior as f32, m.transmission as f32, m.clearcoat as f32, m.subsurface_weight as f32],
        environment_state: [m.moisture as f32, m.porosity as f32, m.thin_translucency as f32, m.sheen as f32],
        flags_and_extra: [
            if m.thin_translucency > 0.01 { 1.0 } else { 0.0 },
            m.emission_strength as f32, 0.0, m.dispersion as f32,
        ],
    }).collect();

    let sn_rc = crate::smooth_lab_scene_normals(src.clone(), 0.58);
    let sn = sn_rc.borrow();
    let triangles: Vec<GpuTriangle> = src.triangles.borrow().iter().enumerate().map(|(i, t)| {
        let tri = GpuTriangle::from_vertices(Vec3::new(t.v0_x as f32, t.v0_y as f32, t.v0_z as f32), Vec3::new(t.v1_x as f32, t.v1_y as f32, t.v1_z as f32), Vec3::new(t.v2_x as f32, t.v2_y as f32, t.v2_z as f32), t.material_index as u32, (i + 1) as u32);
        let o = i * 9;
        if o + 8 < sn.len() { tri.with_normals(Vec3::new(sn[o] as f32, sn[o+1] as f32, sn[o+2] as f32), Vec3::new(sn[o+3] as f32, sn[o+4] as f32, sn[o+5] as f32), Vec3::new(sn[o+6] as f32, sn[o+7] as f32, sn[o+8] as f32)) } else { tri }
    }).collect();

    let mut objects = Vec::new();
    let analytic_prims: Vec<GpuAnalyticPrim> = src.primitives.borrow().iter().enumerate().map(|(i, p)| {
        let oid = (triangles.len() + i + 1) as u32;
        let prim_type = if p.kind == 1 { PRIM_TYPE_CURVE } else { PRIM_TYPE_SPHERE };
        if i < 16 {
            let r = p.r0.max(p.r1) as f32;
            objects.push(SceneObjectRecord {
                identity: oid, name: format!("{}-prim-{i}", src.name),
                kind: if p.kind == 1 { "curve".to_string() } else { "sphere".to_string() },
                material_index: p.material_index as u32,
                position: [p.p0_x as f32, p.p0_y as f32, p.p0_z as f32],
                bounds_min: [p.p0_x as f32 - r, p.p0_y as f32 - r, p.p0_z as f32 - r],
                bounds_max: [p.p0_x as f32 + r, p.p0_y as f32 + r, p.p0_z as f32 + r],
            });
        }
        GpuAnalyticPrim {
            p0: [p.p0_x as f32, p.p0_y as f32, p.p0_z as f32], r0: p.r0 as f32,
            p1: [p.p1_x as f32, p.p1_y as f32, p.p1_z as f32], r1: p.r1 as f32,
            material_index: p.material_index as u32, object_id: oid, prim_type, segment_t: 0.0,
        }
    }).collect();

    let volume = if src.volume.enabled {
        let mut vol = build_campfire_volume();
        vol.bounds_min = [src.volume.min_x as f32, src.volume.min_y as f32, src.volume.min_z as f32];
        vol.bounds_max = [src.volume.max_x as f32, src.volume.max_y as f32, src.volume.max_z as f32];
        vol.phase_g = src.volume.phase_g as f32;
        vol.emission_scale = src.volume.emission_scale as f32;
        Some(vol)
    } else { None };

    let mut scene = PhysicalSceneData {
        scene_name: src.name,
        camera: PhysicalCamera {
            origin: [src.camera.origin_x as f32, src.camera.origin_y as f32, src.camera.origin_z as f32],
            target: [src.camera.target_x as f32, src.camera.target_y as f32, src.camera.target_z as f32],
            up: [0.0, 1.0, 0.0], fov_degrees: src.camera.fov_degrees as f32,
            aperture: src.camera.aperture as f32, focus_distance: src.camera.focus_distance as f32,
        },
        objects, triangles, analytic_prims, materials, lights: Vec::new(), volume,
        environment: EnvironmentSettings {
            sky_color: [src.environment.sky_r as f32, src.environment.sky_g as f32, src.environment.sky_b as f32],
            ground_color: [src.environment.ground_r as f32, src.environment.ground_g as f32, src.environment.ground_b as f32],
            sun_direction: [src.environment.sun_x as f32, src.environment.sun_y as f32, src.environment.sun_z as f32],
            sun_color: [src.environment.sun_r as f32, src.environment.sun_g as f32, src.environment.sun_b as f32],
            sun_angular_radius_deg: src.environment.sun_radius_degrees as f32,
            is_uniform_furnace: src.environment.uniform_furnace, exposure: src.environment.exposure as f32,
        },
    };
    scene.rebuild_emissive_lights();
    scene
}

pub fn build_cornell_box_scene() -> PhysicalSceneData { convert_fate_lab_scene(crate::build_lab_scene_by_name("cornell-box")) }

pub const EXTENDED_LAB_SCENES: [&str; 8] = [
    "biome-savanna", "biome-cathedral", "biome-coastal", "biome-canyon",
    "hero-forest-floor-1m", "hero-forest-floor-macro", "hero-ponderosa-tree", "hero-volcanic-boulder",
];

pub fn build_preset_scene(name: &str) -> Result<PhysicalSceneData> {
    let canonical = match name {
        "furnace" => "white-furnace", "cornell" => "cornell-box", "leaf" => "backlit-leaf",
        "pine" | "pine-needles-leaf" => "pine-needles", "campfire-wet-granite" => "campfire", other => other,
    };
    if !ALL_REFERENCE_LAB_SCENES.contains(&canonical) && !EXTENDED_LAB_SCENES.contains(&canonical) {
        anyhow::bail!("Unknown preset scene '{name}'");
    }
    Ok(convert_fate_lab_scene(crate::build_lab_scene_by_name(canonical)))
}

pub fn recommended_max_bounces(name: &str) -> u32 {
    match name {
        "white-furnace" | "cornell-box" | "glass-caustics" | "creek" | "microscopic-zoom" | "biome-cathedral" | "biome-canyon" => 12,
        "candle" | "snow-field" | "human-skin" | "biome-coastal" => 10,
        _ => 8,
    }
}
