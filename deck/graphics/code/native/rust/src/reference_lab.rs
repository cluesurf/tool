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

pub fn build_campfire_volume() -> VolumeGridData {
    let g = crate::build_campfire_volume_grid();
    let voxels = g.voxels.borrow().chunks_exact(4)
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32])
        .collect();
    VolumeGridData {
        bounds_min: [g.bounds_min_x as f32, g.bounds_min_y as f32, g.bounds_min_z as f32],
        bounds_max: [g.bounds_max_x as f32, g.bounds_max_y as f32, g.bounds_max_z as f32],
        dims: [g.dimension_x as u32, g.dimension_y as u32, g.dimension_z as u32],
        majorant: g.majorant as f32, phase_g: g.phase_g as f32,
        albedo: [g.albedo_r as f32, g.albedo_g as f32, g.albedo_b as f32],
        emission_scale: g.emission_scale as f32, voxels,
    }
}

fn convert_fate_lab_scene(src: crate::LabScene) -> PhysicalSceneData {
    let materials: Vec<GpuMaterial> = src.materials.borrow().iter().map(|m| GpuMaterial {
        base_color_roughness: [m.base_r as f32, m.base_g as f32, m.base_b as f32, m.roughness as f32],
        emission_metallic: [m.emission_r as f32, m.emission_g as f32, m.emission_b as f32, m.metallic as f32],
        optics: [m.ior as f32, m.transmission as f32, m.clearcoat as f32, m.subsurface_weight as f32],
        environment_state: [m.moisture as f32, m.porosity as f32, m.thin_translucency as f32, m.sheen as f32],
        flags_and_extra: [if m.thin_translucency > 0.01 { 1.0 } else { 0.0 }, m.emission_strength as f32, crate::host_classify_lab_surface_kind(m.name.clone()) as f32, m.dispersion as f32],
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
                material_index: p.material_index as u32, position: [p.p0_x as f32, p.p0_y as f32, p.p0_z as f32],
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
    let volume = src.volume.enabled.then(|| {
        let mut vol = build_campfire_volume();
        vol.bounds_min = [src.volume.min_x as f32, src.volume.min_y as f32, src.volume.min_z as f32];
        vol.bounds_max = [src.volume.max_x as f32, src.volume.max_y as f32, src.volume.max_z as f32];
        vol.phase_g = src.volume.phase_g as f32;
        vol.emission_scale = src.volume.emission_scale as f32;
        vol
    });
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

pub fn build_preset_scene(name: &str) -> Result<PhysicalSceneData> {
    let canonical = crate::canonical_lab_scene_name(name.to_string());
    if !crate::is_known_lab_scene(canonical.clone()) {
        anyhow::bail!("Unknown preset scene '{name}'");
    }
    Ok(convert_fate_lab_scene(crate::build_lab_scene_by_name(&canonical)))
}

pub fn recommended_max_bounces(name: &str) -> u32 {
    crate::recommended_lab_max_bounces(name.to_string()) as u32
}
