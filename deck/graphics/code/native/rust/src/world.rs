use anyhow::{Context, Result};
use glam::{Mat4, Vec3};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

use crate::assets::{
    load_gltf_asset, upload_rgba8_mipmapped, DefaultTextures, GpuMaterial, GpuMeshPrimitive,
    InstanceRaw, LoadedGltfAsset, Vertex,
};
use crate::render_graph::MaterialUniform;
use crate::{resolve_asset_path, CameraKeyframe, CameraPreset};

#[derive(Clone, Debug, Deserialize)]
pub struct LightingManifest {
    pub hdri_path: String, pub sun_intensity: f32, pub ibl_intensity: f32, pub exposure: f32, pub vignette_strength: f32,
    pub fog_color: [f32; 3], pub fog_density: f32, pub cascade_near_extent: f32, pub cascade_far_extent: f32, pub shadow_bias: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TerrainManifest {
    pub pbr_directory: String, pub half_extent: f32, pub grid_resolution: u32, pub uv_repeat: f32,
    pub base_tint: [f32; 3], pub roughness_scale: f32, pub normal_scale: f32,
    pub undulation_primary: f32, pub undulation_secondary: f32, pub flank_start: f32, pub flank_slope: f32, pub flank_maximum: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct HydrologyManifest {
    pub active: bool, pub base_x: f32,
    pub meander_amplitude_primary: f32, pub meander_frequency_primary: f32, pub meander_phase_primary: f32,
    pub meander_amplitude_secondary: f32, pub meander_frequency_secondary: f32, pub meander_phase_secondary: f32,
    pub bend_start_z: f32, pub bend_curvature: f32, pub half_width: f32, pub carve_depth: f32,
    pub water_surface_drop: f32, pub z_minimum: f32, pub z_maximum: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct MassifManifest {
    pub enabled: bool, pub dem_path: String,
    #[serde(default)] pub ortho_path: String,
    #[serde(default)] pub normal_path: String,
    #[serde(default)] pub dark_rock_directory: String,
    #[serde(default)] pub snow_directory: String,
    pub center_x: f32, pub center_z: f32, pub span_x: f32, pub span_z: f32, pub peak_relief: f32, pub base_y: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CampfireManifest {
    pub enabled: bool, pub position: [f32; 3], pub radius: f32, pub flame_height: f32, pub color: [f32; 3], pub intensity: f32,
}

impl Default for CampfireManifest {
    fn default() -> Self {
        Self { enabled: false, position: [0.0; 3], radius: 0.42, flame_height: 0.85, color: [1.0, 0.44, 0.10], intensity: 0.0 }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct SpeciesAssetManifest { pub identifier: String, pub model_path: String, pub mesh_indices: Vec<usize>, pub cast_far_shadow: bool }

#[derive(Clone, Debug, Deserialize)]
pub struct PlacementManifest {
    pub asset_index: usize, pub mesh_index: usize, pub x: f32, pub z: f32, pub sink_offset: f32,
    pub yaw: f32, pub tilt_x: f32, pub tilt_z: f32, pub scale: [f32; 3], pub tint: [f32; 3],
}

#[derive(Clone, Debug, Deserialize)]
pub struct PresetManifest { pub name: String, pub position: [f32; 3], pub target: [f32; 3], pub field_of_view_degrees: f32 }

#[derive(Clone, Debug, Deserialize)]
pub struct KeyframeManifest {
    pub time_normalized: f32, pub stage_name: String, pub position: [f32; 3], pub target: [f32; 3], pub field_of_view_degrees: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct WorldManifest {
    pub name: String, pub crowmark_font_path: String, pub lighting: LightingManifest, pub terrain: TerrainManifest,
    pub hydrology: HydrologyManifest, pub massif: MassifManifest,
    #[serde(default)] pub campfire: CampfireManifest,
    pub assets: Vec<SpeciesAssetManifest>, pub placements: Vec<PlacementManifest>,
    pub presets: Vec<PresetManifest>, pub cinema_keyframes: Vec<KeyframeManifest>,
}

impl WorldManifest {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).with_context(|| format!("Reading pure-Term world manifest {}", path.display()))?;
        serde_json::from_str(&raw).with_context(|| format!("Parsing pure-Term world manifest {}", path.display()))
    }

    pub(crate) fn fate_terrain(&self) -> crate::ManifestTerrain {
        let tr = &self.terrain;
        crate::ManifestTerrain {
            undulation_primary: tr.undulation_primary as f64, undulation_secondary: tr.undulation_secondary as f64,
            flank_start: tr.flank_start as f64, flank_slope: tr.flank_slope as f64, flank_maximum: tr.flank_maximum as f64,
        }
    }

    pub(crate) fn fate_hydrology(&self) -> crate::ManifestHydrology {
        let h = &self.hydrology;
        crate::ManifestHydrology {
            active: h.active, base_x: h.base_x as f64,
            meander_amplitude_primary: h.meander_amplitude_primary as f64, meander_frequency_primary: h.meander_frequency_primary as f64, meander_phase_primary: h.meander_phase_primary as f64,
            meander_amplitude_secondary: h.meander_amplitude_secondary as f64, meander_frequency_secondary: h.meander_frequency_secondary as f64, meander_phase_secondary: h.meander_phase_secondary as f64,
            bend_start_z: h.bend_start_z as f64, bend_curvature: h.bend_curvature as f64,
            half_width: h.half_width as f64, carve_depth: h.carve_depth as f64, water_surface_drop: h.water_surface_drop as f64,
            minimum_z: h.z_minimum as f64, maximum_z: h.z_maximum as f64,
        }
    }

    pub fn creek_center_x(&self, z: f32) -> f32 {
        let h = &self.hydrology;
        crate::eval_manifest_creek_center(
            z as f64, h.base_x as f64, h.meander_amplitude_primary as f64, h.meander_frequency_primary as f64,
            h.meander_phase_primary as f64, h.meander_amplitude_secondary as f64, h.meander_frequency_secondary as f64,
            h.meander_phase_secondary as f64, h.bend_start_z as f64, h.bend_curvature as f64,
        ) as f32
    }

    pub fn terrain_height(&self, x: f32, z: f32) -> f32 {
        crate::eval_manifest_terrain_height(x as f64, z as f64, &self.fate_terrain(), &self.fate_hydrology()) as f32
    }

    pub fn creek_wetness(&self, x: f32, z: f32) -> f32 {
        crate::eval_manifest_creek_wetness(x as f64, z as f64, &self.fate_hydrology()) as f32
    }

    pub fn camera_presets(&self) -> Vec<CameraPreset> {
        self.presets.iter().map(|p| CameraPreset {
            name: p.name.clone(),
            position_x: p.position[0] as f64, position_y: p.position[1] as f64, position_z: p.position[2] as f64,
            target_x: p.target[0] as f64, target_y: p.target[1] as f64, target_z: p.target[2] as f64,
            field_of_view_degrees: p.field_of_view_degrees as f64,
        }).collect()
    }

    pub fn camera_keyframes(&self) -> Vec<CameraKeyframe> {
        self.cinema_keyframes.iter().map(|k| CameraKeyframe {
            time_normalized: k.time_normalized as f64, stage_name: k.stage_name.clone(),
            position_x: k.position[0] as f64, position_y: k.position[1] as f64, position_z: k.position[2] as f64,
            target_x: k.target[0] as f64, target_y: k.target[1] as f64, target_z: k.target[2] as f64,
            field_of_view_degrees: k.field_of_view_degrees as f64,
        }).collect()
    }
}

pub struct DrawBatch {
    pub asset_index: usize, pub primitive_index: usize,
    pub instance_buffer: wgpu::Buffer, pub shadow_c0_buffer: wgpu::Buffer, pub shadow_c1_buffer: wgpu::Buffer,
    pub instance_count: u32, pub instances: Vec<InstanceRaw>, pub batch_center: Vec3,
    pub sphere_cx: Vec<f64>, pub sphere_cy: Vec<f64>, pub sphere_cz: Vec<f64>, pub sphere_r: Vec<f64>,
}

pub struct WorldScene {
    pub lighting: LightingManifest, pub campfire: CampfireManifest, pub campfire_world_pos: Vec3,
    pub asset_cast_far_shadow: Vec<bool>, pub assets: Vec<LoadedGltfAsset>,
    pub terrain_primitive: GpuMeshPrimitive, pub terrain_material: GpuMaterial, pub terrain_instance_buffer: wgpu::Buffer,
    pub water_primitive: Option<GpuMeshPrimitive>, pub water_material: Option<GpuMaterial>,
    pub massif_primitive: Option<GpuMeshPrimitive>, pub massif_material: Option<GpuMaterial>,
    pub campfire_primitive: Option<GpuMeshPrimitive>, pub campfire_material: Option<GpuMaterial>,
    pub batches: Vec<DrawBatch>,
}

fn load_texture_from_path(device: &wgpu::Device, queue: &wgpu::Queue, path: &Path, is_srgb: bool, is_normal: bool) -> Result<wgpu::Texture> {
    let img = image::open(path).with_context(|| format!("Opening texture {}", path.display()))?.to_rgba8();
    Ok(upload_rgba8_mipmapped(device, queue, &path.to_string_lossy(), img.width(), img.height(), &img, is_srgb, is_normal))
}

fn pack_vertices(pos: &[f64], nrm: &[f64], tan: &[f64], uv: &[f64]) -> Vec<Vertex> {
    (0..(pos.len() / 3)).map(|i| Vertex {
        position: [pos[i * 3] as f32, pos[i * 3 + 1] as f32, pos[i * 3 + 2] as f32],
        normal: [nrm[i * 3] as f32, nrm[i * 3 + 1] as f32, nrm[i * 3 + 2] as f32],
        tangent: [tan[i * 4] as f32, tan[i * 4 + 1] as f32, tan[i * 4 + 2] as f32, tan[i * 4 + 3] as f32],
        uv: [uv[i * 2] as f32, uv[i * 2 + 1] as f32],
    }).collect()
}

fn unpack_world_vertex_mesh(mesh: &crate::WorldVertexMesh) -> (Vec<Vertex>, Vec<u32>, Vec3, Vec3) {
    let vertices = pack_vertices(&mesh.positions, &mesh.normals, &mesh.tangents, &mesh.uvs);
    let indices: Vec<u32> = mesh.indices.iter().map(|&idx| idx as u32).collect();
    let min_b = Vec3::new(mesh.minimum_bound_x as f32, mesh.minimum_bound_y as f32, mesh.minimum_bound_z as f32);
    let max_b = Vec3::new(mesh.maximum_bound_x as f32, mesh.maximum_bound_y as f32, mesh.maximum_bound_z as f32);
    (vertices, indices, min_b, max_b)
}

fn upload_mesh_primitive(
    device: &wgpu::Device, queue: &wgpu::Queue, label: &str,
    vertices: &[Vertex], indices: &[u32], min_bounds: Vec3, max_bounds: Vec3,
) -> GpuMeshPrimitive {
    let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{label}.vertices")), size: (vertices.len() * std::mem::size_of::<Vertex>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    queue.write_buffer(&vertex_buffer, 0, bytemuck::cast_slice(vertices));
    let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{label}.indices")), size: (indices.len() * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    queue.write_buffer(&index_buffer, 0, bytemuck::cast_slice(indices));
    let ic = indices.len() as u32;
    GpuMeshPrimitive { vertex_buffer, index_buffer, index_count: ic, lod_ranges: [(0, ic); 5], meshlet_count: 0, material_index: 0, min_bounds, max_bounds }
}

#[allow(clippy::too_many_arguments)]
fn make_world_material(
    device: &wgpu::Device, queue: &wgpu::Queue, material_bgl: &wgpu::BindGroupLayout, defaults: &DefaultTextures,
    label: &str, name: &str, uniform: &MaterialUniform, double_sided: bool,
    base: Option<&wgpu::TextureView>, normal: Option<&wgpu::TextureView>,
    rough: Option<&wgpu::TextureView>, ao: Option<&wgpu::TextureView>,
    sampler: &wgpu::Sampler, owned_textures: Vec<wgpu::Texture>,
) -> GpuMaterial {
    let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{label}.uniform")), size: std::mem::size_of::<MaterialUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    queue.write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(uniform));
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{label}.bg")), layout: material_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(base.unwrap_or(&defaults.white_srgb_view)) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(normal.unwrap_or(&defaults.flat_normal_view)) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(rough.unwrap_or(&defaults.white_linear_view)) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ao.unwrap_or(&defaults.white_linear_view)) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    });
    GpuMaterial { name: name.to_string(), bind_group, is_alpha_masked: false, double_sided, _textures: owned_textures, _uniform_buffer: uniform_buffer }
}

fn build_manifest_terrain(
    device: &wgpu::Device, queue: &wgpu::Queue, material_bgl: &wgpu::BindGroupLayout,
    defaults: &DefaultTextures, manifest: &WorldManifest,
) -> Result<(GpuMeshPrimitive, GpuMaterial)> {
    let tr = &manifest.terrain;
    let pbr_dir = resolve_asset_path(&tr.pbr_directory)?;
    let stem = pbr_dir.file_name().and_then(|s| s.to_str()).unwrap_or("forest_ground_04");
    let mesh = crate::build_manifest_terrain_mesh(
        tr.half_extent as f64, tr.grid_resolution.max(64) as i64, tr.uv_repeat as f64, &manifest.fate_terrain(), &manifest.fate_hydrology(),
    );
    let (mut vertices, indices, min_b, max_b) = unpack_world_vertex_mesh(&mesh);
    if let Some(disp) = image::open(pbr_dir.join(format!("{stem}_disp_2k.png"))).ok().map(|i| i.to_luma8()) {
        let (dw, dh) = (disp.width(), disp.height());
        for v in &mut vertices {
            let (px, py) = (((v.uv[0].fract().max(0.0) * dw as f32) as u32).min(dw - 1), ((v.uv[1].fract().max(0.0) * dh as f32) as u32).min(dh - 1));
            let wetness = (v.tangent[3] - 1.0) * 0.1;
            v.position[1] += ((disp.get_pixel(px, py)[0] as f32) / 255.0 - 0.5) * 0.055 * (1.0 - 0.5 * wetness);
        }
    }
    let primitive = upload_mesh_primitive(device, queue, "world.terrain", &vertices, &indices, min_b - Vec3::Y * 0.1, max_b + Vec3::Y * 0.1);
    let load_opt = |suffix: &str, srgb: bool, norm: bool| load_texture_from_path(device, queue, &pbr_dir.join(format!("{stem}_{suffix}")), srgb, norm).ok();
    let texs = [load_opt("diff_2k.jpg", true, false), load_opt("nor_gl_2k.jpg", false, true), load_opt("rough_2k.jpg", false, false), load_opt("ao_2k.jpg", false, false)];
    let views: Vec<_> = texs.iter().map(|t| t.as_ref().map(|x| x.create_view(&wgpu::TextureViewDescriptor::default()))).collect();
    let uniform = MaterialUniform {
        base_color_factor: [tr.base_tint[0], tr.base_tint[1], tr.base_tint[2], 1.0],
        pbr_factors: [0.0, tr.roughness_scale, tr.normal_scale, 0.98], foliage_params: [0.0, 0.0, 0.0, 30.0], emissive_factor: [0.0, 0.0, 0.0, 1.0],
    };
    let material = make_world_material(
        device, queue, material_bgl, defaults, "world.terrain", "world_terrain", &uniform, false,
        views[0].as_ref(), views[1].as_ref(), views[2].as_ref(), views[3].as_ref(),
        &defaults.material_sampler, texs.into_iter().flatten().collect(),
    );
    Ok((primitive, material))
}

fn build_manifest_water(
    device: &wgpu::Device, queue: &wgpu::Queue, material_bgl: &wgpu::BindGroupLayout,
    defaults: &DefaultTextures, manifest: &WorldManifest,
) -> (GpuMeshPrimitive, GpuMaterial) {
    let mesh = crate::build_manifest_water_mesh(320, 16, &manifest.fate_terrain(), &manifest.fate_hydrology());
    let (vertices, indices, min_b, max_b) = unpack_world_vertex_mesh(&mesh);
    let primitive = upload_mesh_primitive(device, queue, "world.water", &vertices, &indices, min_b, max_b);
    let uniform = MaterialUniform { base_color_factor: [1.0; 4], pbr_factors: [0.0, 0.05, 1.0, 1.0], foliage_params: [0.0, 0.0, 0.0, 10.0], emissive_factor: [0.0, 0.0, 0.0, 1.0] };
    let material = make_world_material(device, queue, material_bgl, defaults, "world.water", "world_flowing_water", &uniform, true, None, None, None, None, &defaults.material_sampler, Vec::new());
    (primitive, material)
}

fn load_binary_dem(path: &Path) -> Result<(usize, usize, Vec<f32>)> {
    let bytes = std::fs::read(path).with_context(|| format!("Reading binary DEM heightfield {}", path.display()))?;
    if bytes.len() < 16 { anyhow::bail!("Binary DEM too small: {}", path.display()); }
    let (width, height) = (u32::from_le_bytes(bytes[0..4].try_into()?) as usize, u32::from_le_bytes(bytes[4..8].try_into()?) as usize);
    let expected = 16 + width * height * 4;
    if bytes.len() < expected { anyhow::bail!("Binary DEM truncated: {} < {expected}", bytes.len()); }
    let grid = (0..width * height).map(|i| f32::from_le_bytes(bytes[16 + i * 4..20 + i * 4].try_into().unwrap())).collect();
    Ok((width, height, grid))
}

fn build_manifest_massif(
    device: &wgpu::Device, queue: &wgpu::Queue, material_bgl: &wgpu::BindGroupLayout,
    defaults: &DefaultTextures, massif: &MassifManifest,
) -> Result<(GpuMeshPrimitive, GpuMaterial)> {
    let (w, h, grid) = load_binary_dem(&resolve_asset_path(&massif.dem_path)?)?;
    let grid_f64: Vec<f64> = grid.iter().map(|&v| v as f64).collect();
    let built = crate::build_shasta_massif_mesh(
        &grid_f64, w as i64, h as i64, 1, massif.center_x as f64, massif.center_z as f64,
        massif.span_x as f64, massif.span_z as f64, massif.base_y as f64, massif.peak_relief as f64,
    );
    let vertices: Vec<Vertex> = (0..(built.positions.len() / 3)).map(|i| {
        let (nx, ny, nz) = (built.normals[i * 3] as f32, built.normals[i * 3 + 1] as f32, built.normals[i * 3 + 2] as f32);
        let tan = Vec3::new(ny, -nx, 0.0).try_normalize().unwrap_or(Vec3::X);
        Vertex {
            position: [built.positions[i * 3] as f32, built.positions[i * 3 + 1] as f32, built.positions[i * 3 + 2] as f32],
            normal: [nx, ny, nz], tangent: [tan.x, tan.y, tan.z, -1.0], uv: [built.uvs[i * 2] as f32, built.uvs[i * 2 + 1] as f32],
        }
    }).collect();
    let indices: Vec<u32> = built.indices.iter().map(|&idx| idx as u32).collect();
    let min_b = Vec3::new(massif.center_x - massif.span_x * 0.5, massif.base_y, massif.center_z - massif.span_z * 0.5);
    let max_b = Vec3::new(massif.center_x + massif.span_x * 0.5, massif.base_y + massif.peak_relief, massif.center_z + massif.span_z * 0.5);
    let primitive = upload_mesh_primitive(device, queue, "world.massif", &vertices, &indices, min_b, max_b);

    let ortho_tex = if !massif.ortho_path.is_empty() { Some(load_texture_from_path(device, queue, &resolve_asset_path(&massif.ortho_path)?, true, false)?) } else { None };
    let normal_tex = if !massif.normal_path.is_empty() { Some(load_texture_from_path(device, queue, &resolve_asset_path(&massif.normal_path)?, false, true)?) } else { None };
    let (ov, nv) = (ortho_tex.as_ref().map(|t| t.create_view(&wgpu::TextureViewDescriptor::default())), normal_tex.as_ref().map(|t| t.create_view(&wgpu::TextureViewDescriptor::default())));
    let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("world.massif.sampler"), address_mode_u: wgpu::AddressMode::ClampToEdge, address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear,
        anisotropy_clamp: 16, ..Default::default()
    });
    let uniform = MaterialUniform { base_color_factor: [1.0; 4], pbr_factors: [0.0, 0.90, 0.95, 1.0], foliage_params: [0.0, 0.0, 0.0, 20.0], emissive_factor: [0.0, 0.0, 0.0, 1.0] };
    let material = make_world_material(
        device, queue, material_bgl, defaults, "world.massif", "world_dem_ortho_massif", &uniform, false,
        ov.as_ref(), nv.as_ref(), None, None, &clamp_sampler, [ortho_tex, normal_tex].into_iter().flatten().collect(),
    );
    Ok((primitive, material))
}

fn build_manifest_campfire(
    device: &wgpu::Device, queue: &wgpu::Queue, material_bgl: &wgpu::BindGroupLayout,
    defaults: &DefaultTextures, manifest: &WorldManifest,
) -> (Vec3, GpuMeshPrimitive, GpuMaterial) {
    let cf = &manifest.campfire;
    let (cx, cz) = (cf.position[0], cf.position[2]);
    let world_center = Vec3::new(cx, manifest.terrain_height(cx, cz) + cf.position[1], cz);
    let hearth = crate::build_world_campfire_hearth(
        cx as f64, cf.position[1] as f64, cz as f64, cf.radius as f64, cf.flame_height as f64, 24,
        &manifest.fate_terrain(), &manifest.fate_hydrology(),
    );
    let vertices = pack_vertices(&hearth.positions.borrow(), &hearth.normals.borrow(), &hearth.tangents.borrow(), &hearth.uvs.borrow());
    let indices: Vec<u32> = hearth.indices.borrow().iter().map(|&idx| idx as u32).collect();
    let min_b = Vec3::new(hearth.minimum_bound_x as f32, hearth.minimum_bound_y as f32, hearth.minimum_bound_z as f32);
    let max_b = Vec3::new(hearth.maximum_bound_x as f32, hearth.maximum_bound_y as f32, hearth.maximum_bound_z as f32);
    let primitive = upload_mesh_primitive(device, queue, "world.campfire", &vertices, &indices, min_b, max_b);
    let uniform = MaterialUniform {
        base_color_factor: [cf.color[0], cf.color[1], cf.color[2], 1.0], pbr_factors: [0.0, 1.0, 1.0, 1.0],
        foliage_params: [0.0, 0.0, 0.0, 40.0], emissive_factor: [hearth.box_half_radius as f32, hearth.box_height as f32, cf.flame_height, 1.0],
    };
    let material = make_world_material(device, queue, material_bgl, defaults, "world.campfire", "world_campfire_flames", &uniform, true, None, None, None, None, &defaults.material_sampler, Vec::new());
    (world_center, primitive, material)
}

impl WorldScene {
    pub fn from_manifest(
        device: &wgpu::Device, queue: &wgpu::Queue, material_bgl: &wgpu::BindGroupLayout,
        defaults: &DefaultTextures, manifest: &WorldManifest,
    ) -> Result<Self> {
        let mut assets = Vec::with_capacity(manifest.assets.len());
        let mut asset_cast_far_shadow = Vec::with_capacity(manifest.assets.len());
        for spec in &manifest.assets {
            let filter = if spec.mesh_indices.is_empty() { None } else { Some(spec.mesh_indices.as_slice()) };
            let resolved_model = resolve_asset_path(&spec.model_path)?;
            assets.push(load_gltf_asset(device, queue, material_bgl, defaults, &resolved_model, filter)?);
            asset_cast_far_shadow.push(spec.cast_far_shadow);
        }

        let (terrain_primitive, terrain_material) = build_manifest_terrain(device, queue, material_bgl, defaults, manifest)?;
        let (water_primitive, water_material) = if manifest.hydrology.active {
            let (p, m) = build_manifest_water(device, queue, material_bgl, defaults, manifest); (Some(p), Some(m))
        } else { (None, None) };
        let (massif_primitive, massif_material) = if manifest.massif.enabled {
            let (p, m) = build_manifest_massif(device, queue, material_bgl, defaults, &manifest.massif)?; (Some(p), Some(m))
        } else { (None, None) };
        let (campfire_world_pos, campfire_primitive, campfire_material) = if manifest.campfire.enabled {
            let (pos, p, m) = build_manifest_campfire(device, queue, material_bgl, defaults, manifest); (pos, Some(p), Some(m))
        } else { (Vec3::ZERO, None, None) };

        let terrain_instance = [InstanceRaw::from_matrix(Mat4::IDENTITY, Vec3::ONE)];
        let terrain_instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world.terrain.instance"), size: std::mem::size_of::<InstanceRaw>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        queue.write_buffer(&terrain_instance_buffer, 0, bytemuck::cast_slice(&terrain_instance));

        let (fate_terrain, fate_hydrology) = (manifest.fate_terrain(), manifest.fate_hydrology());
        let mut grouped: HashMap<(usize, usize), Vec<(InstanceRaw, Vec<f64>)>> = HashMap::new();
        for p in &manifest.placements {
            if p.asset_index >= assets.len() || assets[p.asset_index].mesh_min_y.is_empty() { continue; }
            let asset = &assets[p.asset_index];
            let mesh_idx = p.mesh_index % asset.mesh_min_y.len();
            let cols_rc = crate::compute_placement_transform_columns(
                p.x as f64, p.z as f64, asset.mesh_min_y[mesh_idx] as f64, p.sink_offset as f64,
                p.scale[0] as f64, p.scale[1] as f64, p.scale[2] as f64,
                p.yaw as f64, p.tilt_x as f64, p.tilt_z as f64, &fate_terrain, &fate_hydrology,
            );
            let cols: Vec<f64> = cols_rc.borrow().clone();
            let mut m = [0.0f32; 16];
            for (dst, &src) in m.iter_mut().zip(cols.iter()) { *dst = src as f32; }
            let model = Mat4::from_cols_array(&m);
            grouped.entry((p.asset_index, mesh_idx)).or_default().push((InstanceRaw::from_matrix(model, Vec3::from(p.tint)), cols));
        }

        let mut keys: Vec<(usize, usize)> = grouped.keys().copied().collect();
        keys.sort_unstable();
        let mut batches = Vec::new();
        for (asset_index, mesh_index) in keys {
            let entries = &grouped[&(asset_index, mesh_index)];
            if entries.is_empty() { continue; }
            let asset = &assets[asset_index];
            let (start, end) = asset.mesh_primitive_ranges[mesh_index];
            let raw_instances: Vec<InstanceRaw> = entries.iter().map(|e| e.0).collect();
            let buf_size = (raw_instances.len() * std::mem::size_of::<InstanceRaw>()) as u64;
            let mk_buf = |lbl: &str| {
                let b = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(lbl), size: buf_size, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
                });
                queue.write_buffer(&b, 0, bytemuck::cast_slice(&raw_instances));
                b
            };
            for primitive_index in start..end {
                let prim = &asset.primitives[primitive_index];
                let (mut cx, mut cy, mut cz, mut rad) = (
                    Vec::with_capacity(entries.len()), Vec::with_capacity(entries.len()),
                    Vec::with_capacity(entries.len()), Vec::with_capacity(entries.len()),
                );
                for (_, cols) in entries {
                    let sp = crate::compute_world_bounding_sphere(
                        prim.min_bounds.x as f64, prim.min_bounds.y as f64, prim.min_bounds.z as f64,
                        prim.max_bounds.x as f64, prim.max_bounds.y as f64, prim.max_bounds.z as f64, cols,
                    );
                    cx.push(sp[0]); cy.push(sp[1]); cz.push(sp[2]); rad.push(sp[3]);
                }
                let n = cx.len().max(1) as f64;
                let batch_center = Vec3::new((cx.iter().sum::<f64>() / n) as f32, (cy.iter().sum::<f64>() / n) as f32, (cz.iter().sum::<f64>() / n) as f32);
                batches.push(DrawBatch {
                    asset_index, primitive_index, instance_buffer: mk_buf("world.inst.main"), shadow_c0_buffer: mk_buf("world.inst.c0"), shadow_c1_buffer: mk_buf("world.inst.c1"),
                    instance_count: raw_instances.len() as u32, instances: raw_instances.clone(), batch_center, sphere_cx: cx, sphere_cy: cy, sphere_cz: cz, sphere_r: rad,
                });
            }
        }

        Ok(Self {
            lighting: manifest.lighting.clone(), campfire: manifest.campfire.clone(), campfire_world_pos,
            asset_cast_far_shadow, assets, terrain_primitive, terrain_material, terrain_instance_buffer,
            water_primitive, water_material, massif_primitive, massif_material, campfire_primitive, campfire_material, batches,
        })
    }
}
