use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use image::{ImageBuffer, Rgba};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::bvh::Aabb;
use crate::camera::{CameraKeyframe, CameraPreset, InteractiveCamera};
use crate::ibl::load_hdr_equirect;
use crate::land_resolver::resolve_asset_path;
use crate::path_tracer::{acescg_tonemap_srgb, readback_vec4_buffer};
use crate::world::{MassifManifest, WorldManifest};

const TEX_TILE_SIZE: u32 = 512;
const SAH_BINS: usize = 12;
const LEAF_MAX_PRIMS: usize = 4;

const SURF_MESH: u32 = 0;
const SURF_WATER: u32 = 1;
const SURF_TERRAIN: u32 = 2;
const SURF_MASSIF: u32 = 3;
const SURF_CAMPFIRE_LOGS: u32 = 4;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WorldBvhNode {
    pub bounds_min: [f32; 3],
    pub left_first: u32,
    pub bounds_max: [f32; 3],
    pub prim_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WorldPtTriangle {
    pub v0_u0: [f32; 4],
    pub v1_v0: [f32; 4],
    pub v2_u1: [f32; 4],
    pub n0_v1: [f32; 4],
    pub n1_u2: [f32; 4],
    pub n2_v2: [f32; 4],
    pub tri_info: [u32; 4], // x = material_index, y = surface_flags, z = 0, w = 0
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WorldPtInstance {
    pub inv_row0: [f32; 4],
    pub inv_row1: [f32; 4],
    pub inv_row2: [f32; 4],
    pub nrm_col0_blas: [f32; 4], // xyz = normal col0, w = bits(blas_root_node)
    pub nrm_col1_mode: [f32; 4], // xyz = normal col1, w = bits(surface_mode)
    pub nrm_col2_obj: [f32; 4],  // xyz = normal col2, w = bits(object_id)
    pub tint_uvscale: [f32; 4],  // xyz = tint, w = uv_scale
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WorldPtMaterial {
    pub base_color_alpha: [f32; 4], // xyz = base_color_factor, w = alpha_cutoff
    pub pbr_params: [f32; 4],       // x = metallic, y = roughness, z = normal_scale, w = translucency
    pub emissive_uv: [f32; 4],      // xyz = emissive_factor, w = uv_scale
    pub tex_layers: [i32; 4],       // x = albedo_layer, y = normal_mr_layer, z = flags, w = surface_mode
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WorldPtLight {
    pub pos_radius: [f32; 4],
    pub emission_weight: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WorldPtUniforms {
    pub cam_origin_fov: [f32; 4],
    pub cam_forward_aspect: [f32; 4],
    pub cam_right_aperture: [f32; 4],
    pub cam_up_focus: [f32; 4],
    pub viewport_samples: [u32; 4], // x=w, y=h, z=sample_offset, w=spp_batch
    pub counts_flags: [u32; 4],     // x=num_lights, y=max_bounces, z=tlas_root, w=reset_accum
    pub sun_dir_intensity: [f32; 4],
    pub sun_color_ibl: [f32; 4],
    pub fog_color_density: [f32; 4],
    pub campfire_pos_rad: [f32; 4],
    pub campfire_col_h: [f32; 4],
    pub time_exposure_fire: [f32; 4], // x=time_sec, y=exposure, z=campfire_intensity, w=day_factor
}

const _: () = assert!(std::mem::size_of::<WorldBvhNode>() == 32);
const _: () = assert!(std::mem::size_of::<WorldPtTriangle>() == 112);
const _: () = assert!(std::mem::size_of::<WorldPtInstance>() == 112);
const _: () = assert!(std::mem::size_of::<WorldPtMaterial>() == 64);
const _: () = assert!(std::mem::size_of::<WorldPtLight>() == 32);
const _: () = assert!(std::mem::size_of::<WorldPtUniforms>() == 192);

#[derive(Copy, Clone)]
struct BvhItem {
    index: u32,
    bounds: Aabb,
    centroid: Vec3,
}

#[derive(Copy, Clone)]
struct SahBin {
    bounds: Aabb,
    count: usize,
}

impl Default for SahBin {
    fn default() -> Self {
        Self {
            bounds: Aabb::empty(),
            count: 0,
        }
    }
}

fn build_bvh_into(
    items: &mut [BvhItem],
    nodes: &mut Vec<WorldBvhNode>,
    prim_indices: &mut Vec<u32>,
) -> (u32, Aabb) {
    let root_node = nodes.len() as u32;
    if items.is_empty() {
        nodes.push(WorldBvhNode {
            bounds_min: [0.0; 3],
            left_first: 0,
            bounds_max: [0.0; 3],
            prim_count: 0,
        });
        return (root_node, Aabb::empty());
    }

    let prim_base = prim_indices.len();
    nodes.push(WorldBvhNode::zeroed());

    subdivide_bvh(nodes, items, root_node as usize, 0, items.len(), 0, prim_base);

    let root_bounds = Aabb {
        min: Vec3::from_array(nodes[root_node as usize].bounds_min),
        max: Vec3::from_array(nodes[root_node as usize].bounds_max),
    };
    prim_indices.extend(items.iter().map(|it| it.index));
    (root_node, root_bounds)
}

fn subdivide_bvh(
    nodes: &mut Vec<WorldBvhNode>,
    items: &mut [BvhItem],
    node_idx: usize,
    start: usize,
    count: usize,
    depth: usize,
    prim_base: usize,
) {
    let mut node_bounds = Aabb::empty();
    let mut centroid_bounds = Aabb::empty();
    for item in &items[start..start + count] {
        node_bounds.grow_aabb(&item.bounds);
        centroid_bounds.grow_point(item.centroid);
    }

    nodes[node_idx].bounds_min = node_bounds.min.to_array();
    nodes[node_idx].bounds_max = node_bounds.max.to_array();
    nodes[node_idx].left_first = (prim_base + start) as u32;
    nodes[node_idx].prim_count = count as u32;

    if count <= LEAF_MAX_PRIMS || depth >= 44 {
        return;
    }

    let parent_area = node_bounds.surface_area();
    let leaf_cost = count as f32;
    let centroid_ext = centroid_bounds.extent();

    let mut best_axis = 0usize;
    let mut best_split = 0.0f32;
    let mut best_cost = f32::INFINITY;

    for axis in 0..3 {
        let axis_len = centroid_ext[axis];
        if axis_len < 1e-6 {
            continue;
        }
        let axis_min = centroid_bounds.min[axis];
        let scale = (SAH_BINS as f32) / axis_len;
        let mut bins = [SahBin::default(); SAH_BINS];
        for item in &items[start..start + count] {
            let b = (((item.centroid[axis] - axis_min) * scale) as usize).min(SAH_BINS - 1);
            bins[b].count += 1;
            bins[b].bounds.grow_aabb(&item.bounds);
        }

        let mut left_area = [0.0f32; SAH_BINS - 1];
        let mut left_count = [0usize; SAH_BINS - 1];
        let mut right_area = [0.0f32; SAH_BINS - 1];
        let mut right_count = [0usize; SAH_BINS - 1];

        let mut acc_l = Aabb::empty();
        let mut acc_ln = 0usize;
        for i in 0..(SAH_BINS - 1) {
            acc_ln += bins[i].count;
            if bins[i].count > 0 {
                acc_l.grow_aabb(&bins[i].bounds);
            }
            left_count[i] = acc_ln;
            left_area[i] = acc_l.surface_area();
        }

        let mut acc_r = Aabb::empty();
        let mut acc_rn = 0usize;
        for i in (1..SAH_BINS).rev() {
            acc_rn += bins[i].count;
            if bins[i].count > 0 {
                acc_r.grow_aabb(&bins[i].bounds);
            }
            right_count[i - 1] = acc_rn;
            right_area[i - 1] = acc_r.surface_area();
        }

        let bin_step = axis_len / (SAH_BINS as f32);
        for split in 0..(SAH_BINS - 1) {
            if left_count[split] == 0 || right_count[split] == 0 {
                continue;
            }
            let cost = 0.5
                + ((left_count[split] as f32) * left_area[split]
                    + (right_count[split] as f32) * right_area[split])
                    / parent_area.max(1e-9);
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split = axis_min + ((split + 1) as f32) * bin_step;
            }
        }
    }

    if best_cost >= leaf_cost && count <= 10 {
        return;
    }

    let mut mid = if best_cost.is_finite() {
        let slice = &mut items[start..start + count];
        let mut i = 0usize;
        let mut j = slice.len();
        while i < j {
            if slice[i].centroid[best_axis] < best_split {
                i += 1;
            } else {
                j -= 1;
                slice.swap(i, j);
            }
        }
        start + i
    } else {
        start
    };

    if mid == start || mid == start + count {
        let axis = if centroid_ext.x >= centroid_ext.y && centroid_ext.x >= centroid_ext.z {
            0
        } else if centroid_ext.y >= centroid_ext.z {
            1
        } else {
            2
        };
        let half = count / 2;
        items[start..start + count].select_nth_unstable_by(half, |a, b| {
            a.centroid[axis]
                .partial_cmp(&b.centroid[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        mid = start + half;
    }

    let left_count = mid - start;
    let right_count = count - left_count;
    if left_count == 0 || right_count == 0 {
        return;
    }

    let left_child = nodes.len();
    nodes.push(WorldBvhNode::zeroed());
    nodes.push(WorldBvhNode::zeroed());
    nodes[node_idx].left_first = left_child as u32;
    nodes[node_idx].prim_count = 0;

    subdivide_bvh(nodes, items, left_child, start, left_count, depth + 1, prim_base);
    subdivide_bvh(
        nodes,
        items,
        left_child + 1,
        mid,
        right_count,
        depth + 1,
        prim_base,
    );
}

fn srgb_to_linear_u8(v: u8) -> f32 {
    let x = (v as f32) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Fast bilinear/box resample of RGBA8 images into `TEX_TILE_SIZE x TEX_TILE_SIZE`.
/// Preserves foliage alpha coverage when downsampling sRGB cutout maps so pine needles
/// and fern fronds stay crisp and dense without thinning.
fn resample_rgba_to_tile(
    src_w: u32,
    src_h: u32,
    src: &[u8],
    is_srgb: bool,
    is_normal: bool,
) -> Vec<u8> {
    let dst_w = TEX_TILE_SIZE;
    let dst_h = TEX_TILE_SIZE;
    if src_w == dst_w && src_h == dst_h && src.len() == (dst_w * dst_h * 4) as usize {
        return src.to_vec();
    }
    let mut out = vec![0u8; (dst_w * dst_h * 4) as usize];
    let sx_scale = (src_w as f32) / (dst_w as f32);
    let sy_scale = (src_h as f32) / (dst_h as f32);

    for dy in 0..dst_h {
        let y0 = ((dy as f32) * sy_scale) as u32;
        let y1 = ((((dy + 1) as f32) * sy_scale).ceil() as u32)
            .max(y0 + 1)
            .min(src_h);
        for dx in 0..dst_w {
            let x0 = ((dx as f32) * sx_scale) as u32;
            let x1 = ((((dx + 1) as f32) * sx_scale).ceil() as u32)
                .max(x0 + 1)
                .min(src_w);
            let dst = ((dy * dst_w + dx) * 4) as usize;
            if is_normal {
                let mut nx = 0.0f32;
                let mut ny = 0.0f32;
                let mut nz = 0.0f32;
                let mut cnt = 0.0f32;
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let i = ((sy * src_w + sx) * 4) as usize;
                        nx += (src[i] as f32) / 127.5 - 1.0;
                        ny += (src[i + 1] as f32) / 127.5 - 1.0;
                        nz += (src[i + 2] as f32) / 127.5 - 1.0;
                        cnt += 1.0;
                    }
                }
                let n = Vec3::new(nx, ny, nz).normalize_or_zero();
                let n = if n.length_squared() > 0.1 { n } else { Vec3::Z };
                let _ = cnt;
                out[dst] = ((n.x * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                out[dst + 1] = ((n.y * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                out[dst + 2] = ((n.z * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                out[dst + 3] = 255;
            } else if is_srgb {
                let mut r = 0.0f32;
                let mut g = 0.0f32;
                let mut b = 0.0f32;
                let mut a_sum = 0.0f32;
                let mut w_sum = 0.0f32;
                let mut cnt = 0.0f32;
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let i = ((sy * src_w + sx) * 4) as usize;
                        let a = (src[i + 3] as f32) / 255.0;
                        let w = a.max(0.05);
                        r += srgb_to_linear_u8(src[i]) * w;
                        g += srgb_to_linear_u8(src[i + 1]) * w;
                        b += srgb_to_linear_u8(src[i + 2]) * w;
                        a_sum += a;
                        w_sum += w;
                        cnt += 1.0;
                    }
                }
                out[dst] = linear_to_srgb_u8(r / w_sum.max(1e-5));
                out[dst + 1] = linear_to_srgb_u8(g / w_sum.max(1e-5));
                out[dst + 2] = linear_to_srgb_u8(b / w_sum.max(1e-5));
                let avg_a = a_sum / cnt.max(1.0);
                let boosted = if avg_a > 0.12 && avg_a < 0.99 {
                    (avg_a * 1.10).min(1.0)
                } else {
                    avg_a
                };
                out[dst + 3] = (boosted * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            } else {
                let mut c = [0u32; 4];
                let mut cnt = 0u32;
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let i = ((sy * src_w + sx) * 4) as usize;
                        c[0] += src[i] as u32;
                        c[1] += src[i + 1] as u32;
                        c[2] += src[i + 2] as u32;
                        c[3] += src[i + 3] as u32;
                        cnt += 1;
                    }
                }
                let cnt = cnt.max(1);
                out[dst] = (c[0] / cnt) as u8;
                out[dst + 1] = (c[1] / cnt) as u8;
                out[dst + 2] = (c[2] / cnt) as u8;
                out[dst + 3] = (c[3] / cnt) as u8;
            }
        }
    }
    out
}

fn gltf_image_to_rgba(image_data: &gltf::image::Data) -> Vec<u8> {
    match image_data.format {
        gltf::image::Format::R8G8B8A8 => image_data.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity((image_data.width * image_data.height * 4) as usize);
            for rgb in image_data.pixels.chunks_exact(3) {
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity((image_data.width * image_data.height * 4) as usize);
            for &v in &image_data.pixels {
                out.extend_from_slice(&[v, v, v, 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity((image_data.width * image_data.height * 4) as usize);
            for rg in image_data.pixels.chunks_exact(2) {
                out.extend_from_slice(&[rg[0], rg[1], 0, 255]);
            }
            out
        }
        _ => vec![255u8; (image_data.width * image_data.height * 4) as usize],
    }
}

fn pack_normal_mr_tile(normal_tile: Option<&[u8]>, mr_tile: Option<&[u8]>) -> Vec<u8> {
    let n = (TEX_TILE_SIZE * TEX_TILE_SIZE) as usize;
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let idx = i * 4;
        if let Some(nt) = normal_tile {
            out[idx] = nt[idx];
            out[idx + 1] = nt[idx + 1];
        } else {
            out[idx] = 128;
            out[idx + 1] = 128;
        }
        if let Some(mt) = mr_tile {
            // glTF metallicRoughness: G = roughness, B = metallic
            out[idx + 2] = mt[idx + 1];
            out[idx + 3] = mt[idx + 2];
        } else {
            out[idx + 2] = 255;
            out[idx + 3] = 0;
        }
    }
    out
}

fn pack_normal_rough_tile(normal_tile: Option<&[u8]>, rough_tile: Option<&[u8]>) -> Vec<u8> {
    let n = (TEX_TILE_SIZE * TEX_TILE_SIZE) as usize;
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let idx = i * 4;
        if let Some(nt) = normal_tile {
            out[idx] = nt[idx];
            out[idx + 1] = nt[idx + 1];
        } else {
            out[idx] = 128;
            out[idx + 1] = 128;
        }
        if let Some(rt) = rough_tile {
            out[idx + 2] = rt[idx];
        } else {
            out[idx + 2] = 255;
        }
        out[idx + 3] = 0;
    }
    out
}

struct MeshBlasRecord {
    blas_root: u32,
    local_bounds: Aabb,
    min_y: f32,
}

fn transform_aabb(aabb: &Aabb, model: Mat4) -> Aabb {
    let mut out = Aabb::empty();
    let corners = [
        Vec3::new(aabb.min.x, aabb.min.y, aabb.min.z),
        Vec3::new(aabb.max.x, aabb.min.y, aabb.min.z),
        Vec3::new(aabb.min.x, aabb.max.y, aabb.min.z),
        Vec3::new(aabb.max.x, aabb.max.y, aabb.min.z),
        Vec3::new(aabb.min.x, aabb.min.y, aabb.max.z),
        Vec3::new(aabb.max.x, aabb.min.y, aabb.max.z),
        Vec3::new(aabb.min.x, aabb.max.y, aabb.max.z),
        Vec3::new(aabb.max.x, aabb.max.y, aabb.max.z),
    ];
    for c in corners {
        out.grow_point(model.transform_point3(c));
    }
    out.pad_epsilon(1e-3);
    out
}

fn make_world_instance(
    model: Mat4,
    blas_root: u32,
    surface_mode: u32,
    object_id: u32,
    tint: Vec3,
    uv_scale: f32,
) -> WorldPtInstance {
    let inv = model.inverse();
    let inv_t = inv.transpose();
    let nrm = Mat3::from_mat4(inv_t);
    let r0 = inv.row(0);
    let r1 = inv.row(1);
    let r2 = inv.row(2);
    WorldPtInstance {
        inv_row0: r0.to_array(),
        inv_row1: r1.to_array(),
        inv_row2: r2.to_array(),
        nrm_col0_blas: [
            nrm.x_axis.x,
            nrm.x_axis.y,
            nrm.x_axis.z,
            f32::from_bits(blas_root),
        ],
        nrm_col1_mode: [
            nrm.y_axis.x,
            nrm.y_axis.y,
            nrm.y_axis.z,
            f32::from_bits(surface_mode),
        ],
        nrm_col2_obj: [
            nrm.z_axis.x,
            nrm.z_axis.y,
            nrm.z_axis.z,
            f32::from_bits(object_id),
        ],
        tint_uvscale: [tint.x, tint.y, tint.z, uv_scale],
    }
}

fn load_binary_dem(path: &Path) -> Result<(usize, usize, Vec<f32>)> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("Reading binary DEM heightfield {}", path.display()))?;
    if bytes.len() < 16 {
        anyhow::bail!("Binary DEM too small: {}", path.display());
    }
    let width = u32::from_le_bytes(bytes[0..4].try_into()?) as usize;
    let height = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    let expected = 16 + width * height * 4;
    if bytes.len() < expected {
        anyhow::bail!("Binary DEM truncated: {} < {expected}", bytes.len());
    }
    let mut grid = Vec::with_capacity(width * height);
    for i in 0..(width * height) {
        let o = 16 + i * 4;
        grid.push(f32::from_le_bytes(bytes[o..o + 4].try_into()?));
    }
    Ok((width, height, grid))
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn upload_texture_2d_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    format: wgpu::TextureFormat,
    layers: &[Vec<u8>],
) -> (wgpu::Texture, wgpu::TextureView) {
    let layer_count = layers.len().max(1) as u32;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: TEX_TILE_SIZE,
            height: TEX_TILE_SIZE,
            depth_or_array_layers: layer_count,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (idx, data) in layers.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: idx as u32,
                },
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(TEX_TILE_SIZE * 4),
                rows_per_image: Some(TEX_TILE_SIZE),
            },
            wgpu::Extent3d {
                width: TEX_TILE_SIZE,
                height: TEX_TILE_SIZE,
                depth_or_array_layers: 1,
            },
        );
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (tex, view)
}

fn upload_rgba_texture_2d(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

pub struct WorldPathTraceScene {
    pub bvh_nodes_buf: wgpu::Buffer,
    pub prim_indices_buf: wgpu::Buffer,
    pub instances_buf: wgpu::Buffer,
    pub triangles_buf: wgpu::Buffer,
    pub materials_buf: wgpu::Buffer,
    pub lights_buf: wgpu::Buffer,
    pub _albedo_tex: wgpu::Texture,
    pub albedo_view: wgpu::TextureView,
    pub _normal_mr_tex: wgpu::Texture,
    pub normal_mr_view: wgpu::TextureView,
    pub _sky_hdri_tex: wgpu::Texture,
    pub sky_hdri_view: wgpu::TextureView,
    pub _massif_ortho_tex: wgpu::Texture,
    pub massif_ortho_view: wgpu::TextureView,
    pub _massif_normal_tex: wgpu::Texture,
    pub massif_normal_view: wgpu::TextureView,
    pub tlas_root: u32,
    pub num_lights: u32,
    pub sun_direction: Vec3,
    pub sun_color: Vec3,
    pub campfire_world_pos: Vec3,
    pub total_triangles: usize,
    pub total_instances: usize,
    pub total_bvh_nodes: usize,
    pub albedo_layers: usize,
}

impl WorldPathTraceScene {
    pub fn build_from_manifest(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        manifest: &WorldManifest,
    ) -> Result<Self> {
        let t_start = Instant::now();
        let mut bvh_nodes: Vec<WorldBvhNode> = Vec::new();
        let mut prim_indices: Vec<u32> = Vec::new();
        let mut triangles: Vec<WorldPtTriangle> = Vec::new();
        let mut materials: Vec<WorldPtMaterial> = Vec::new();
        let mut albedo_layers: Vec<Vec<u8>> = Vec::new();
        let mut normal_mr_layers: Vec<Vec<u8>> = Vec::new();

        // Layer 0 defaults: white opaque albedo & flat normal + rough=1, metal=0
        albedo_layers.push(vec![255u8; (TEX_TILE_SIZE * TEX_TILE_SIZE * 4) as usize]);
        normal_mr_layers.push(pack_normal_mr_tile(None, None));

        let mut asset_mesh_blases: Vec<Vec<MeshBlasRecord>> = Vec::with_capacity(manifest.assets.len());

        // 1. Load every real 2K glTF species asset and build ONE SAH BLAS per unique mesh
        let mut gltf_asset_cache: HashMap<String, usize> = HashMap::new();
        let mut cached_mesh_records: Vec<Vec<MeshBlasRecord>> = Vec::new();

        for (asset_idx, spec) in manifest.assets.iter().enumerate() {
            let resolved_model = resolve_asset_path(&spec.model_path)?;
            let cache_key = format!("{}::{:?}", resolved_model.display(), spec.mesh_indices);
            if let Some(&prev_idx) = gltf_asset_cache.get(&cache_key) {
                let cloned: Vec<MeshBlasRecord> = cached_mesh_records[prev_idx]
                    .iter()
                    .map(|r| MeshBlasRecord {
                        blas_root: r.blas_root,
                        local_bounds: r.local_bounds,
                        min_y: r.min_y,
                    })
                    .collect();
                asset_mesh_blases.push(cloned);
                continue;
            }

            let is_campfire_logs = spec.identifier.contains("campfire")
                || spec.model_path.contains("campfire_logs");
            let (document, buffers, images) = gltf::import(&resolved_model)
                .with_context(|| format!("Importing glTF {} for path tracer", resolved_model.display()))?;

            // Decode and resample textures used by this glTF once
            let mut decoded_srgb: HashMap<usize, i32> = HashMap::new();
            let mut decoded_normal: HashMap<usize, Vec<u8>> = HashMap::new();
            let mut decoded_mr: HashMap<usize, Vec<u8>> = HashMap::new();

            let mat_base_idx = materials.len() as u32;
            for material in document.materials() {
                let mat_name = material.name().unwrap_or("unnamed").to_lowercase();
                let pbr = material.pbr_metallic_roughness();
                let base_factor = pbr.base_color_factor();
                let metallic = pbr.metallic_factor();
                let roughness = pbr.roughness_factor();

                let is_foliage = mat_name.contains("leaf")
                    || mat_name.contains("leaves")
                    || mat_name.contains("fern")
                    || mat_name.contains("shrub")
                    || mat_name.contains("foliage")
                    || mat_name.contains("grass")
                    || mat_name.contains("twig")
                    || mat_name.contains("needle")
                    || mat_name.contains("moss")
                    || mat_name.contains("flower")
                    || mat_name.contains("petal")
                    || mat_name.contains("lupine")
                    || mat_name.contains("dandelion");

                let is_alpha_masked = match material.alpha_mode() {
                    gltf::material::AlphaMode::Mask => true,
                    gltf::material::AlphaMode::Blend => is_foliage,
                    gltf::material::AlphaMode::Opaque => false,
                };
                let alpha_cutoff = if is_alpha_masked {
                    material.alpha_cutoff().unwrap_or(0.42).clamp(0.24, 0.55)
                } else {
                    0.0
                };
                let translucency = if is_foliage { 0.36 } else { 0.0 };
                let normal_scale = material.normal_texture().map(|n| n.scale()).unwrap_or(1.0);
                let uv_scale = pbr
                    .base_color_texture()
                    .and_then(|t| t.texture_transform())
                    .map(|xform| xform.scale()[0])
                    .unwrap_or(1.0);
                let emissive = material.emissive_factor();

                let albedo_layer = if let Some(tex) = pbr.base_color_texture() {
                    let img_idx = tex.texture().source().index();
                    *decoded_srgb.entry(img_idx).or_insert_with(|| {
                        let img = &images[img_idx];
                        let rgba = gltf_image_to_rgba(img);
                        let tile = resample_rgba_to_tile(img.width, img.height, &rgba, true, false);
                        let layer = albedo_layers.len() as i32;
                        albedo_layers.push(tile);
                        layer
                    })
                } else {
                    0
                };

                let normal_idx = material.normal_texture().map(|t| t.texture().source().index());
                let mr_idx = pbr
                    .metallic_roughness_texture()
                    .map(|t| t.texture().source().index());
                let normal_mr_layer = if normal_idx.is_some() || mr_idx.is_some() {
                    let n_tile = normal_idx.map(|i| {
                        decoded_normal
                            .entry(i)
                            .or_insert_with(|| {
                                let img = &images[i];
                                let rgba = gltf_image_to_rgba(img);
                                resample_rgba_to_tile(img.width, img.height, &rgba, false, true)
                            })
                            .clone()
                    });
                    let m_tile = mr_idx.map(|i| {
                        decoded_mr
                            .entry(i)
                            .or_insert_with(|| {
                                let img = &images[i];
                                let rgba = gltf_image_to_rgba(img);
                                resample_rgba_to_tile(img.width, img.height, &rgba, false, false)
                            })
                            .clone()
                    });
                    let packed = pack_normal_mr_tile(n_tile.as_deref(), m_tile.as_deref());
                    let layer = normal_mr_layers.len() as i32;
                    normal_mr_layers.push(packed);
                    layer
                } else {
                    0
                };

                let mut flags = 0i32;
                if is_alpha_masked {
                    flags |= 1;
                }
                if is_foliage {
                    flags |= 2;
                }
                if material.double_sided() || is_foliage {
                    flags |= 4;
                }
                if is_campfire_logs {
                    flags |= 8;
                }

                materials.push(WorldPtMaterial {
                    base_color_alpha: [base_factor[0], base_factor[1], base_factor[2], alpha_cutoff],
                    pbr_params: [metallic, roughness, normal_scale, translucency],
                    emissive_uv: [emissive[0], emissive[1], emissive[2], uv_scale],
                    tex_layers: [
                        albedo_layer,
                        normal_mr_layer,
                        flags,
                        if is_campfire_logs {
                            SURF_CAMPFIRE_LOGS as i32
                        } else {
                            SURF_MESH as i32
                        },
                    ],
                });
            }

            if materials.len() as u32 == mat_base_idx {
                materials.push(WorldPtMaterial {
                    base_color_alpha: [0.65, 0.65, 0.65, 0.0],
                    pbr_params: [0.0, 0.75, 1.0, 0.0],
                    emissive_uv: [0.0, 0.0, 0.0, 1.0],
                    tex_layers: [0, 0, 0, SURF_MESH as i32],
                });
            }

            let filter = if spec.mesh_indices.is_empty() {
                None
            } else {
                Some(spec.mesh_indices.as_slice())
            };

            let mut records = Vec::new();
            for (mesh_index, mesh) in document.meshes().enumerate() {
                if let Some(allowed) = filter {
                    if !allowed.contains(&mesh_index) {
                        continue;
                    }
                }
                let mut mesh_items: Vec<BvhItem> = Vec::new();
                let mut overall_min_y = f32::INFINITY;

                for primitive in mesh.primitives() {
                    let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
                    let positions: Vec<[f32; 3]> = match reader.read_positions() {
                        Some(iter) => iter.collect(),
                        None => continue,
                    };
                    let normals: Vec<[f32; 3]> = reader
                        .read_normals()
                        .map(|iter| iter.collect())
                        .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
                    let uvs: Vec<[f32; 2]> = reader
                        .read_tex_coords(0)
                        .map(|tc| tc.into_f32().collect())
                        .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
                    let indices: Vec<u32> = reader
                        .read_indices()
                        .map(|ind| ind.into_u32().collect())
                        .unwrap_or_else(|| (0..positions.len() as u32).collect());

                    let local_mat = primitive.material().index().unwrap_or(0) as u32;
                    let global_mat = mat_base_idx + local_mat;
                    let surf_flags = materials[global_mat as usize].tex_layers[2] as u32;

                    for p in &positions {
                        overall_min_y = overall_min_y.min(p[1]);
                    }

                    for tri in indices.chunks_exact(3) {
                        let i0 = tri[0] as usize;
                        let i1 = tri[1] as usize;
                        let i2 = tri[2] as usize;
                        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                            continue;
                        }
                        let v0 = Vec3::from(positions[i0]);
                        let v1 = Vec3::from(positions[i1]);
                        let v2 = Vec3::from(positions[i2]);
                        let e1 = v1 - v0;
                        let e2 = v2 - v0;
                        if e1.cross(e2).length_squared() < 1e-14 {
                            continue;
                        }
                        let n0 = Vec3::from(normals[i0]).normalize_or_zero();
                        let n1 = Vec3::from(normals[i1]).normalize_or_zero();
                        let n2 = Vec3::from(normals[i2]).normalize_or_zero();
                        let uv0 = uvs[i0];
                        let uv1 = uvs[i1];
                        let uv2 = uvs[i2];

                        let tri_idx = triangles.len() as u32;
                        triangles.push(WorldPtTriangle {
                            v0_u0: [v0.x, v0.y, v0.z, uv0[0]],
                            v1_v0: [v1.x, v1.y, v1.z, uv0[1]],
                            v2_u1: [v2.x, v2.y, v2.z, uv1[0]],
                            n0_v1: [n0.x, n0.y, n0.z, uv1[1]],
                            n1_u2: [n1.x, n1.y, n1.z, uv2[0]],
                            n2_v2: [n2.x, n2.y, n2.z, uv2[1]],
                            tri_info: [global_mat, surf_flags, 0, 0],
                        });

                        let mut b = Aabb::empty();
                        b.grow_point(v0);
                        b.grow_point(v1);
                        b.grow_point(v2);
                        b.pad_epsilon(1e-4);
                        mesh_items.push(BvhItem {
                            index: tri_idx,
                            bounds: b,
                            centroid: (v0 + v1 + v2) * (1.0 / 3.0),
                        });
                    }
                }

                let (blas_root, local_bounds) =
                    build_bvh_into(&mut mesh_items, &mut bvh_nodes, &mut prim_indices);
                records.push(MeshBlasRecord {
                    blas_root,
                    local_bounds,
                    min_y: if overall_min_y.is_finite() {
                        overall_min_y
                    } else {
                        0.0
                    },
                });
            }

            let cache_slot = cached_mesh_records.len();
            let cloned: Vec<MeshBlasRecord> = records
                .iter()
                .map(|r| MeshBlasRecord {
                    blas_root: r.blas_root,
                    local_bounds: r.local_bounds,
                    min_y: r.min_y,
                })
                .collect();
            cached_mesh_records.push(records);
            gltf_asset_cache.insert(cache_key, cache_slot);
            asset_mesh_blases.push(cloned);
            let _ = asset_idx;
        }

        // 2. Build real 2K PBR Forest Terrain BLAS (`forest_ground_04`)
        let (terrain_blas_root, terrain_bounds) = {
            let tr = &manifest.terrain;
            let grid_res = tr.grid_resolution.clamp(64, 320);
            let half_extent = tr.half_extent;
            let uv_repeat = tr.uv_repeat;
            let pbr_dir = resolve_asset_path(&tr.pbr_directory)?;
            let stem = pbr_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("forest_ground_04");

            let disp_img = image::open(pbr_dir.join(format!("{stem}_disp_2k.png")))
                .ok()
                .map(|i| i.to_luma8());
            let diff_layer = if let Ok(img) = image::open(pbr_dir.join(format!("{stem}_diff_2k.jpg"))) {
                let rgba = img.to_rgba8();
                let tile = resample_rgba_to_tile(rgba.width(), rgba.height(), rgba.as_raw(), true, false);
                let l = albedo_layers.len() as i32;
                albedo_layers.push(tile);
                l
            } else {
                0
            };
            let nor_tile = image::open(pbr_dir.join(format!("{stem}_nor_gl_2k.jpg")))
                .ok()
                .map(|img| {
                    let rgba = img.to_rgba8();
                    resample_rgba_to_tile(rgba.width(), rgba.height(), rgba.as_raw(), false, true)
                });
            let rough_tile = image::open(pbr_dir.join(format!("{stem}_rough_2k.jpg")))
                .ok()
                .map(|img| {
                    let rgba = img.to_rgba8();
                    resample_rgba_to_tile(rgba.width(), rgba.height(), rgba.as_raw(), false, false)
                });
            let nmr_layer = if nor_tile.is_some() || rough_tile.is_some() {
                let l = normal_mr_layers.len() as i32;
                normal_mr_layers.push(pack_normal_rough_tile(nor_tile.as_deref(), rough_tile.as_deref()));
                l
            } else {
                0
            };

            let terrain_mat_idx = materials.len() as u32;
            materials.push(WorldPtMaterial {
                base_color_alpha: [tr.base_tint[0], tr.base_tint[1], tr.base_tint[2], 0.0],
                pbr_params: [0.0, tr.roughness_scale, tr.normal_scale, 0.0],
                emissive_uv: [0.0, 0.0, 0.0, 1.0],
                tex_layers: [diff_layer, nmr_layer, 0, SURF_TERRAIN as i32],
            });

            let stride = (grid_res + 1) as usize;
            let mut pos_grid = Vec::with_capacity(stride * stride);
            let mut nrm_grid = Vec::with_capacity(stride * stride);
            let mut uv_grid = Vec::with_capacity(stride * stride);

            for gz in 0..=grid_res {
                for gx in 0..=grid_res {
                    let u = (gx as f32) / (grid_res as f32);
                    let v = (gz as f32) / (grid_res as f32);
                    let x = (u * 2.0 - 1.0) * half_extent;
                    let z = (v * 2.0 - 1.0) * half_extent;
                    let mut y = manifest.terrain_height(x, z);
                    let wetness = manifest.creek_wetness(x, z);
                    if let Some(ref disp) = disp_img {
                        let du = (u * uv_repeat).fract();
                        let dv = (v * uv_repeat).fract();
                        let px = ((du * (disp.width() as f32)) as u32).min(disp.width() - 1);
                        let py = ((dv * (disp.height() as f32)) as u32).min(disp.height() - 1);
                        let sample = (disp.get_pixel(px, py)[0] as f32) / 255.0;
                        y += (sample - 0.5) * 0.055 * (1.0 - 0.5 * wetness);
                    }
                    let eps = 0.22;
                    let hx = manifest.terrain_height(x + eps, z) - manifest.terrain_height(x - eps, z);
                    let hz = manifest.terrain_height(x, z + eps) - manifest.terrain_height(x, z - eps);
                    let n = Vec3::new(-hx, 2.0 * eps, -hz).normalize();
                    pos_grid.push(Vec3::new(x, y, z));
                    nrm_grid.push(n);
                    uv_grid.push(Vec2::new(u * uv_repeat, v * uv_repeat));
                }
            }

            let mut terrain_items = Vec::with_capacity((grid_res * grid_res * 2) as usize);
            for gz in 0..(grid_res as usize) {
                for gx in 0..(grid_res as usize) {
                    let i0 = gz * stride + gx;
                    let i1 = i0 + 1;
                    let i2 = i0 + stride;
                    let i3 = i2 + 1;
                    for [a, b, c] in [[i0, i2, i1], [i1, i2, i3]] {
                        let v0 = pos_grid[a];
                        let v1 = pos_grid[b];
                        let v2 = pos_grid[c];
                        let n0 = nrm_grid[a];
                        let n1 = nrm_grid[b];
                        let n2 = nrm_grid[c];
                        let uv0 = uv_grid[a];
                        let uv1 = uv_grid[b];
                        let uv2 = uv_grid[c];
                        let tri_idx = triangles.len() as u32;
                        triangles.push(WorldPtTriangle {
                            v0_u0: [v0.x, v0.y, v0.z, uv0.x],
                            v1_v0: [v1.x, v1.y, v1.z, uv0.y],
                            v2_u1: [v2.x, v2.y, v2.z, uv1.x],
                            n0_v1: [n0.x, n0.y, n0.z, uv1.y],
                            n1_u2: [n1.x, n1.y, n1.z, uv2.x],
                            n2_v2: [n2.x, n2.y, n2.z, uv2.y],
                            tri_info: [terrain_mat_idx, 0, 0, 0],
                        });
                        let mut bb = Aabb::empty();
                        bb.grow_point(v0);
                        bb.grow_point(v1);
                        bb.grow_point(v2);
                        bb.pad_epsilon(1e-3);
                        terrain_items.push(BvhItem {
                            index: tri_idx,
                            bounds: bb,
                            centroid: (v0 + v1 + v2) * (1.0 / 3.0),
                        });
                    }
                }
            }
            build_bvh_into(&mut terrain_items, &mut bvh_nodes, &mut prim_indices)
        };

        // 3. Build Dielectric Mountain Creek Water BLAS
        let water_blas = if manifest.hydrology.active {
            let hy = &manifest.hydrology;
            let seg_z = 220usize;
            let seg_x = 12usize;
            let half_w = hy.half_width * 0.96;

            let water_mat_idx = materials.len() as u32;
            materials.push(WorldPtMaterial {
                base_color_alpha: [0.85, 0.95, 1.0, 0.0],
                pbr_params: [0.0, 0.03, 1.0, 0.0],
                emissive_uv: [0.0, 0.0, 0.0, 1.0],
                tex_layers: [0, 0, 4, SURF_WATER as i32],
            });

            let stride = seg_x + 1;
            let mut pos_g = Vec::with_capacity((seg_z + 1) * stride);
            let mut uv_g = Vec::with_capacity((seg_z + 1) * stride);
            for iz in 0..=seg_z {
                let vz = (iz as f32) / (seg_z as f32);
                let z = hy.z_minimum + (hy.z_maximum - hy.z_minimum) * vz;
                let cx = manifest.creek_center_x(z);
                let bank_y = 0.5
                    * (manifest.terrain_height(cx - hy.half_width * 1.4, z)
                        + manifest.terrain_height(cx + hy.half_width * 1.4, z));
                let water_y = bank_y - hy.water_surface_drop;
                for ix in 0..=seg_x {
                    let ux = (ix as f32) / (seg_x as f32);
                    let x = cx + (ux * 2.0 - 1.0) * half_w;
                    pos_g.push(Vec3::new(x, water_y, z));
                    uv_g.push(Vec2::new(ux, vz));
                }
            }

            let mut w_items = Vec::with_capacity(seg_z * seg_x * 2);
            for iz in 0..seg_z {
                for ix in 0..seg_x {
                    let i0 = iz * stride + ix;
                    let i1 = i0 + 1;
                    let i2 = i0 + stride;
                    let i3 = i2 + 1;
                    for [a, b, c] in [[i0, i2, i1], [i1, i2, i3]] {
                        let v0 = pos_g[a];
                        let v1 = pos_g[b];
                        let v2 = pos_g[c];
                        let uv0 = uv_g[a];
                        let uv1 = uv_g[b];
                        let uv2 = uv_g[c];
                        let tri_idx = triangles.len() as u32;
                        triangles.push(WorldPtTriangle {
                            v0_u0: [v0.x, v0.y, v0.z, uv0.x],
                            v1_v0: [v1.x, v1.y, v1.z, uv0.y],
                            v2_u1: [v2.x, v2.y, v2.z, uv1.x],
                            n0_v1: [0.0, 1.0, 0.0, uv1.y],
                            n1_u2: [0.0, 1.0, 0.0, uv2.x],
                            n2_v2: [0.0, 1.0, 0.0, uv2.y],
                            tri_info: [water_mat_idx, 0, 0, 0],
                        });
                        let mut bb = Aabb::empty();
                        bb.grow_point(v0);
                        bb.grow_point(v1);
                        bb.grow_point(v2);
                        bb.pad_epsilon(1e-3);
                        w_items.push(BvhItem {
                            index: tri_idx,
                            bounds: bb,
                            centroid: (v0 + v1 + v2) * (1.0 / 3.0),
                        });
                    }
                }
            }
            Some(build_bvh_into(&mut w_items, &mut bvh_nodes, &mut prim_indices))
        } else {
            None
        };

        // 4. Build Real USGS 3DEP Mount Shasta + Shastina DEM Massif BLAS + Full-Res 2K NAIP Ortho & Normal
        let (massif_blas, massif_ortho_tex, massif_ortho_view, massif_normal_tex, massif_normal_view) =
            if manifest.massif.enabled {
                let massif: &MassifManifest = &manifest.massif;
                let dem_path = resolve_asset_path(&massif.dem_path)?;
                let (w, h, grid) = load_binary_dem(&dem_path)?;
                // Downsample 512x512 -> 256x256 (131k crisp tris for 3.7km distant massif) for ultra-fast BVH build & trace
                let step = if w >= 512 { 2usize } else { 1usize };
                let mw = (w - 1) / step + 1;
                let mh = (h - 1) / step + 1;

                let height_at = |gx: usize, gz: usize| -> f32 {
                    let u = (gx as f32) / ((w - 1) as f32);
                    let v = (gz as f32) / ((h - 1) as f32);
                    let h_norm = grid[gz * w + gx];
                    let dx = (u - 0.5) * 2.0;
                    let dz = (v - 0.5) * 2.0;
                    let edge = dx.abs().max(dz.abs());
                    let skirt = 1.0 - smoothstep(0.84, 1.0, edge);
                    massif.base_y + h_norm * massif.peak_relief * skirt
                };

                let cell_x = massif.span_x / ((w - 1) as f32);
                let cell_z = massif.span_z / ((h - 1) as f32);
                let mut pos_g = Vec::with_capacity(mw * mh);
                let mut nrm_g = Vec::with_capacity(mw * mh);
                let mut uv_g = Vec::with_capacity(mw * mh);

                for mz in 0..mh {
                    let gz = (mz * step).min(h - 1);
                    for mx in 0..mw {
                        let gx = (mx * step).min(w - 1);
                        let u = (gx as f32) / ((w - 1) as f32);
                        let v = (gz as f32) / ((h - 1) as f32);
                        let x = massif.center_x + (u - 0.5) * massif.span_x;
                        let z = massif.center_z + (v - 0.5) * massif.span_z;
                        let y = height_at(gx, gz);
                        let xm = gx.saturating_sub(1);
                        let xp = (gx + 1).min(w - 1);
                        let zm = gz.saturating_sub(1);
                        let zp = (gz + 1).min(h - 1);
                        let dhdx = (height_at(xp, gz) - height_at(xm, gz))
                            / (((xp - xm).max(1) as f32) * cell_x);
                        let dhdz = (height_at(gx, zp) - height_at(gx, zm))
                            / (((zp - zm).max(1) as f32) * cell_z);
                        let n = Vec3::new(-dhdx, 1.0, -dhdz).normalize();
                        pos_g.push(Vec3::new(x, y, z));
                        nrm_g.push(n);
                        uv_g.push(Vec2::new(u, v));
                    }
                }

                let massif_mat_idx = materials.len() as u32;
                materials.push(WorldPtMaterial {
                    base_color_alpha: [1.0, 1.0, 1.0, 0.0],
                    pbr_params: [0.0, 0.90, 0.95, 0.0],
                    emissive_uv: [0.0, 0.0, 0.0, 1.0],
                    tex_layers: [0, 0, 0, SURF_MASSIF as i32],
                });

                let mut m_items = Vec::with_capacity((mw - 1) * (mh - 1) * 2);
                for mz in 0..(mh - 1) {
                    for mx in 0..(mw - 1) {
                        let i0 = mz * mw + mx;
                        let i1 = i0 + 1;
                        let i2 = i0 + mw;
                        let i3 = i2 + 1;
                        for [a, b, c] in [[i0, i2, i1], [i1, i2, i3]] {
                            let v0 = pos_g[a];
                            let v1 = pos_g[b];
                            let v2 = pos_g[c];
                            let n0 = nrm_g[a];
                            let n1 = nrm_g[b];
                            let n2 = nrm_g[c];
                            let uv0 = uv_g[a];
                            let uv1 = uv_g[b];
                            let uv2 = uv_g[c];
                            let tri_idx = triangles.len() as u32;
                            triangles.push(WorldPtTriangle {
                                v0_u0: [v0.x, v0.y, v0.z, uv0.x],
                                v1_v0: [v1.x, v1.y, v1.z, uv0.y],
                                v2_u1: [v2.x, v2.y, v2.z, uv1.x],
                                n0_v1: [n0.x, n0.y, n0.z, uv1.y],
                                n1_u2: [n1.x, n1.y, n1.z, uv2.x],
                                n2_v2: [n2.x, n2.y, n2.z, uv2.y],
                                tri_info: [massif_mat_idx, 0, 0, 0],
                            });
                            let mut bb = Aabb::empty();
                            bb.grow_point(v0);
                            bb.grow_point(v1);
                            bb.grow_point(v2);
                            bb.pad_epsilon(1e-2);
                            m_items.push(BvhItem {
                                index: tri_idx,
                                bounds: bb,
                                centroid: (v0 + v1 + v2) * (1.0 / 3.0),
                            });
                        }
                    }
                }
                let blas = build_bvh_into(&mut m_items, &mut bvh_nodes, &mut prim_indices);

                let (o_tex, o_view) = if !massif.ortho_path.is_empty() {
                    let p = resolve_asset_path(&massif.ortho_path)?;
                    let img = image::open(&p)?.to_rgba8();
                    upload_rgba_texture_2d(
                        device,
                        queue,
                        "wpt.massif_ortho",
                        wgpu::TextureFormat::Rgba8UnormSrgb,
                        img.width(),
                        img.height(),
                        img.as_raw(),
                    )
                } else {
                    upload_rgba_texture_2d(
                        device,
                        queue,
                        "wpt.massif_ortho_fallback",
                        wgpu::TextureFormat::Rgba8UnormSrgb,
                        1,
                        1,
                        &[255, 255, 255, 255],
                    )
                };
                let (n_tex, n_view) = if !massif.normal_path.is_empty() {
                    let p = resolve_asset_path(&massif.normal_path)?;
                    let img = image::open(&p)?.to_rgba8();
                    upload_rgba_texture_2d(
                        device,
                        queue,
                        "wpt.massif_normal",
                        wgpu::TextureFormat::Rgba8Unorm,
                        img.width(),
                        img.height(),
                        img.as_raw(),
                    )
                } else {
                    upload_rgba_texture_2d(
                        device,
                        queue,
                        "wpt.massif_normal_fallback",
                        wgpu::TextureFormat::Rgba8Unorm,
                        1,
                        1,
                        &[128, 128, 255, 255],
                    )
                };
                (Some(blas), o_tex, o_view, n_tex, n_view)
            } else {
                let (o_tex, o_view) = upload_rgba_texture_2d(
                    device,
                    queue,
                    "wpt.massif_ortho_none",
                    wgpu::TextureFormat::Rgba8UnormSrgb,
                    1,
                    1,
                    &[255, 255, 255, 255],
                );
                let (n_tex, n_view) = upload_rgba_texture_2d(
                    device,
                    queue,
                    "wpt.massif_normal_none",
                    wgpu::TextureFormat::Rgba8Unorm,
                    1,
                    1,
                    &[128, 128, 255, 255],
                );
                (None, o_tex, o_view, n_tex, n_view)
            };

        // 5. Build ALL World Instances + Top-Level SAH BVH (TLAS)
        let mut instances: Vec<WorldPtInstance> = Vec::with_capacity(manifest.placements.len() + 4);
        let mut tlas_items: Vec<BvhItem> = Vec::with_capacity(manifest.placements.len() + 4);

        // Terrain instance
        {
            let idx = instances.len() as u32;
            instances.push(make_world_instance(
                Mat4::IDENTITY,
                terrain_blas_root,
                SURF_TERRAIN,
                1,
                Vec3::ONE,
                1.0,
            ));
            tlas_items.push(BvhItem {
                index: idx,
                bounds: terrain_bounds,
                centroid: (terrain_bounds.min + terrain_bounds.max) * 0.5,
            });
        }

        // Creek water instance
        if let Some((w_root, w_bounds)) = water_blas {
            let idx = instances.len() as u32;
            instances.push(make_world_instance(
                Mat4::IDENTITY,
                w_root,
                SURF_WATER,
                2,
                Vec3::ONE,
                1.0,
            ));
            tlas_items.push(BvhItem {
                index: idx,
                bounds: w_bounds,
                centroid: (w_bounds.min + w_bounds.max) * 0.5,
            });
        }

        // Mount Shasta DEM massif instance
        if let Some((m_root, m_bounds)) = massif_blas {
            let idx = instances.len() as u32;
            instances.push(make_world_instance(
                Mat4::IDENTITY,
                m_root,
                SURF_MASSIF,
                3,
                Vec3::ONE,
                1.0,
            ));
            tlas_items.push(BvhItem {
                index: idx,
                bounds: m_bounds,
                centroid: (m_bounds.min + m_bounds.max) * 0.5,
            });
        }

        // All ~1,000+ real scanned glTF species placements
        for (p_idx, p) in manifest.placements.iter().enumerate() {
            if p.asset_index >= asset_mesh_blases.len() {
                continue;
            }
            let mesh_list = &asset_mesh_blases[p.asset_index];
            if mesh_list.is_empty() {
                continue;
            }
            let mesh_idx = p.mesh_index % mesh_list.len();
            let rec = &mesh_list[mesh_idx];
            if rec.local_bounds.surface_area() <= 0.0 {
                continue;
            }
            let scale = Vec3::from(p.scale);
            let ground_y = manifest.terrain_height(p.x, p.z);
            let y = ground_y - rec.min_y * scale.y - p.sink_offset;
            let rotation = Quat::from_rotation_y(p.yaw)
                * Quat::from_rotation_x(p.tilt_x)
                * Quat::from_rotation_z(p.tilt_z);
            let model = Mat4::from_scale_rotation_translation(scale, rotation, Vec3::new(p.x, y, p.z));
            let world_bounds = transform_aabb(&rec.local_bounds, model);

            let is_logs = manifest.assets[p.asset_index].identifier.contains("campfire");
            let idx = instances.len() as u32;
            instances.push(make_world_instance(
                model,
                rec.blas_root,
                if is_logs { SURF_CAMPFIRE_LOGS } else { SURF_MESH },
                100 + p_idx as u32,
                Vec3::from(p.tint),
                1.0,
            ));
            tlas_items.push(BvhItem {
                index: idx,
                bounds: world_bounds,
                centroid: (world_bounds.min + world_bounds.max) * 0.5,
            });
        }

        let (tlas_root, _) = build_bvh_into(&mut tlas_items, &mut bvh_nodes, &mut prim_indices);

        // 6. Load real 8K Gaia Milky Way HDRI equirectangular environment
        let hdri_path = resolve_asset_path(&manifest.lighting.hdri_path)?;
        let (hdr_w, hdr_h, half_rgba, sun_direction, sun_color, _fog) =
            load_hdr_equirect(&hdri_path)?;
        let sky_hdri_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wpt.sky_hdri"),
            size: wgpu::Extent3d {
                width: hdr_w,
                height: hdr_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &sky_hdri_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&half_rgba),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(hdr_w * 8),
                rows_per_image: Some(hdr_h),
            },
            wgpu::Extent3d {
                width: hdr_w,
                height: hdr_h,
                depth_or_array_layers: 1,
            },
        );
        let sky_hdri_view = sky_hdri_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // 7. Volumetric Campfire Area Light Distribution (exact NEE emitters matching 3D flame core + coal bed)
        let cf = &manifest.campfire;
        let cf_ground_y = manifest.terrain_height(cf.position[0], cf.position[2]);
        let campfire_world_pos = Vec3::new(cf.position[0], cf_ground_y + cf.position[1], cf.position[2]);

        let mut lights: Vec<WorldPtLight> = Vec::new();
        if cf.enabled {
            let intensity = cf.intensity;
            // Stratified spherical volume emitters inside the teepee flame column & glowing ember bed
            // calibrated to physical ~2,500 K campfire light (warm amber with natural green/blue spectral tail
            // so violet Mount Shasta lupines & emerald ferns keep authentic botanical color under firelight!)
            let emitters: [([f32; 3], f32, f32, [f32; 3]); 10] = [
                ([0.00, 0.24, 0.00], 0.16, 1.35, [1.00, 0.56, 0.24]),
                ([0.09, 0.34, 0.07], 0.15, 1.05, [1.00, 0.54, 0.22]),
                ([-0.09, 0.32, 0.08], 0.15, 1.05, [1.00, 0.54, 0.22]),
                ([0.07, 0.36, -0.09], 0.15, 1.05, [1.00, 0.52, 0.20]),
                ([-0.08, 0.33, -0.08], 0.15, 1.05, [1.00, 0.52, 0.20]),
                ([0.00, 0.56, 0.00], 0.17, 0.90, [1.00, 0.48, 0.18]),
                ([0.04, 0.78, -0.02], 0.14, 0.55, [0.98, 0.42, 0.14]),
                ([0.16, 0.13, 0.14], 0.11, 0.45, [1.00, 0.44, 0.15]),
                ([-0.16, 0.13, -0.12], 0.11, 0.45, [1.00, 0.44, 0.15]),
                ([0.00, 0.12, 0.18], 0.11, 0.45, [1.00, 0.44, 0.15]),
            ];
            let weight_sum: f32 = emitters.iter().map(|e| e.2).sum();
            for (off, rad, w, tint) in emitters {
                let pos = campfire_world_pos + Vec3::from(off);
                let em = Vec3::from(tint) * (intensity * (w / weight_sum) * 2.15);
                lights.push(WorldPtLight {
                    pos_radius: [pos.x, pos.y, pos.z, rad],
                    emission_weight: [em.x, em.y, em.z, w],
                });
            }
        }
        let num_lights = lights.len() as u32;
        if lights.is_empty() {
            lights.push(WorldPtLight::zeroed());
        }

        // Upload GPU buffers & texture arrays
        let make_ro_buf = |label: &str, bytes: &[u8]| {
            let size = bytes.len().max(64) as u64;
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if !bytes.is_empty() {
                queue.write_buffer(&buf, 0, bytes);
            }
            buf
        };

        let bvh_nodes_buf = make_ro_buf("wpt.bvh_nodes", bytemuck::cast_slice(&bvh_nodes));
        let prim_indices_buf = make_ro_buf("wpt.prim_indices", bytemuck::cast_slice(&prim_indices));
        let instances_buf = make_ro_buf("wpt.instances", bytemuck::cast_slice(&instances));
        let triangles_buf = make_ro_buf("wpt.triangles", bytemuck::cast_slice(&triangles));
        let materials_buf = make_ro_buf("wpt.materials", bytemuck::cast_slice(&materials));
        let lights_buf = make_ro_buf("wpt.lights", bytemuck::cast_slice(&lights));

        let (albedo_tex, albedo_view) = upload_texture_2d_array(
            device,
            queue,
            "wpt.albedo_array",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &albedo_layers,
        );
        let (normal_mr_tex, normal_mr_view) = upload_texture_2d_array(
            device,
            queue,
            "wpt.normal_mr_array",
            wgpu::TextureFormat::Rgba8Unorm,
            &normal_mr_layers,
        );

        println!(
            "WorldPathTraceScene ready in {:.2}s: {} unique tris, {} instances, {} BVH nodes, {} albedo layers, {}x{} HDRI",
            t_start.elapsed().as_secs_f32(),
            triangles.len(),
            instances.len(),
            bvh_nodes.len(),
            albedo_layers.len(),
            hdr_w,
            hdr_h
        );

        Ok(Self {
            bvh_nodes_buf,
            prim_indices_buf,
            instances_buf,
            triangles_buf,
            materials_buf,
            lights_buf,
            _albedo_tex: albedo_tex,
            albedo_view,
            _normal_mr_tex: normal_mr_tex,
            normal_mr_view,
            _sky_hdri_tex: sky_hdri_tex,
            sky_hdri_view,
            _massif_ortho_tex: massif_ortho_tex,
            massif_ortho_view,
            _massif_normal_tex: massif_normal_tex,
            massif_normal_view,
            tlas_root,
            num_lights,
            sun_direction,
            sun_color,
            campfire_world_pos,
            total_triangles: triangles.len(),
            total_instances: instances.len(),
            total_bvh_nodes: bvh_nodes.len(),
            albedo_layers: albedo_layers.len(),
        })
    }
}

const WORLD_PATH_TRACER_WGSL: &str = r#"
struct WorldBvhNode {
    bounds_min: vec3<f32>,
    left_first: u32,
    bounds_max: vec3<f32>,
    prim_count: u32,
}

struct WorldPtTriangle {
    v0_u0: vec4<f32>,
    v1_v0: vec4<f32>,
    v2_u1: vec4<f32>,
    n0_v1: vec4<f32>,
    n1_u2: vec4<f32>,
    n2_v2: vec4<f32>,
    tri_info: vec4<u32>,
}

struct WorldPtInstance {
    inv_row0: vec4<f32>,
    inv_row1: vec4<f32>,
    inv_row2: vec4<f32>,
    nrm_col0_blas: vec4<f32>,
    nrm_col1_mode: vec4<f32>,
    nrm_col2_obj: vec4<f32>,
    tint_uvscale: vec4<f32>,
}

struct WorldPtMaterial {
    base_color_alpha: vec4<f32>,
    pbr_params: vec4<f32>,
    emissive_uv: vec4<f32>,
    tex_layers: vec4<i32>,
}

struct WorldPtLight {
    pos_radius: vec4<f32>,
    emission_weight: vec4<f32>,
}

struct WorldPtUniforms {
    cam_origin_fov: vec4<f32>,
    cam_forward_aspect: vec4<f32>,
    cam_right_aperture: vec4<f32>,
    cam_up_focus: vec4<f32>,
    viewport_samples: vec4<u32>,
    counts_flags: vec4<u32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_ibl: vec4<f32>,
    fog_color_density: vec4<f32>,
    campfire_pos_rad: vec4<f32>,
    campfire_col_h: vec4<f32>,
    time_exposure_fire: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: WorldPtUniforms;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<WorldBvhNode>;
@group(0) @binding(2) var<storage, read> prim_indices: array<u32>;
@group(0) @binding(3) var<storage, read> instances: array<WorldPtInstance>;
@group(0) @binding(4) var<storage, read> triangles: array<WorldPtTriangle>;
@group(0) @binding(5) var<storage, read> materials: array<WorldPtMaterial>;
@group(0) @binding(6) var<storage, read> lights: array<WorldPtLight>;
@group(0) @binding(7) var<storage, read_write> accum_buffer: array<vec4<f32>>;
@group(0) @binding(8) var albedo_array: texture_2d_array<f32>;
@group(0) @binding(9) var normal_mr_array: texture_2d_array<f32>;
@group(0) @binding(10) var sky_hdri: texture_2d<f32>;
@group(0) @binding(11) var massif_ortho: texture_2d<f32>;
@group(0) @binding(12) var massif_normal: texture_2d<f32>;
@group(0) @binding(13) var s_repeat: sampler;
@group(0) @binding(14) var s_clamp: sampler;

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const TWO_PI: f32 = 6.28318530718;

fn pcg_hash(v_in: u32) -> u32 {
    var state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_f32(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed) * (1.0 / 4294967296.0);
}

fn halton_radical_inverse(idx_in: u32, base: u32) -> f32 {
    var idx = idx_in;
    var inv_base = 1.0 / f32(base);
    var f = inv_base;
    var r = 0.0;
    for (var k = 0u; k < 16u; k = k + 1u) {
        if (idx == 0u) {
            break;
        }
        let digit = idx % base;
        r = r + f32(digit) * f;
        idx = idx / base;
        f = f * inv_base;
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
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
}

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

fn fresnel_schlick(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_t, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let sin_t2 = eta * eta * max(0.0, 1.0 - cos_i * cos_i);
    if (sin_t2 >= 1.0) {
        return 1.0;
    }
    let cos_t = sqrt(max(0.0, 1.0 - sin_t2));
    let rs = (eta * cos_i - cos_t) / max(eta * cos_i + cos_t, 1e-5);
    let rp = (cos_i - eta * cos_t) / max(cos_i + eta * cos_t, 1e-5);
    return 0.5 * (rs * rs + rp * rp);
}

fn ggx_d(noh: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = noh * noh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-7);
}

fn ggx_g1(nov: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    return 2.0 * nov / max(nov + sqrt(a2 + (1.0 - a2) * nov * nov), 1e-5);
}

fn ggx_g2(nol: f32, nov: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let lv = nol * sqrt(a2 + (1.0 - a2) * nov * nov);
    let ll = nov * sqrt(a2 + (1.0 - a2) * nol * nol);
    return 2.0 * nol * nov / max(lv + ll, 1e-5);
}

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    return a2 / max(a2 + pdf_b * pdf_b, 1e-12);
}

// --- Shared noise, blackbody combustion, and creek hydrology ---
fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q = q + vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
    return fract((q.x + q.y) * q.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + vec3<f32>(dot(q, q.yxz + vec3<f32>(33.33)));
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, w.x);
    let nx10 = mix(n010, n110, w.x);
    let nx01 = mix(n001, n101, w.x);
    let nx11 = mix(n011, n111, w.x);
    return mix(mix(nx00, nx10, w.y), mix(nx01, nx11, w.y), w.z);
}

fn fbm3(p_in: vec3<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 4; i = i + 1) {
        val = val + amp * noise3(p);
        p = p * 2.03 + vec3<f32>(17.1, 31.7, 11.3);
        amp = amp * 0.5;
    }
    return val;
}

fn fbm2(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    let rot = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    for (var i = 0; i < 4; i = i + 1) {
        val = val + amp * noise3(vec3<f32>(p.x, p.y, 1.7));
        p = rot * p * 2.02 + vec2<f32>(13.7, 7.3);
        amp = amp * 0.5;
    }
    return val;
}

fn voronoi_crack2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let g = vec2<f32>(f32(x), f32(y));
            let h = hash33(vec3<f32>(i + g, 3.1)).xy;
            let r = g + 0.15 + 0.70 * h - f;
            let d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    let edge = sqrt(d2) - sqrt(d1);
    return 1.0 - smoothstep(0.02, 0.14, edge);
}

fn blackbody_fire_color(t_norm: f32) -> vec3<f32> {
    let t = clamp(t_norm, 0.0, 1.0);
    let c0 = vec3<f32>(0.32, 0.015, 0.002); // 850 K crimson embers
    let c1 = vec3<f32>(1.15, 0.19, 0.012);  // 1250 K deep fiery orange
    let c2 = vec3<f32>(1.85, 0.68, 0.085);  // 1600 K golden flame tongues
    let c3 = vec3<f32>(2.40, 1.55, 0.52);   // 1950 K incandescent inner heart (rich gold, never flat clipped white)
    if (t < 0.35) {
        return mix(c0, c1, t / 0.35);
    }
    if (t < 0.72) {
        return mix(c1, c2, (t - 0.35) / 0.37);
    }
    return mix(c2, c3, (t - 0.72) / 0.28);
}

fn evaluate_creek_center_x(z: f32) -> f32 {
    let bend = max(-18.0 - z, 0.0);
    return 4.5 + sin(z * 0.07 + 0.35) * 1.85 + sin(z * 0.15 - 0.5) * 0.72 + bend * bend * 0.018;
}

fn evaluate_water_height(xz: vec2<f32>, t: f32) -> f32 {
    let w1 = sin(dot(xz, vec2<f32>(1.3, 4.4)) - t * 2.8) * 0.0014;
    let w2 = sin(dot(xz, vec2<f32>(-2.1, 6.1)) - t * 3.5) * 0.0011;
    let w3 = sin(dot(xz, vec2<f32>(3.8, 8.6)) - t * 4.5) * 0.0007;
    let flow = fbm2(xz * vec2<f32>(2.4, 1.1) - vec2<f32>(0.0, t * 1.2)) * 0.0042;
    return w1 + w2 + w3 + flow;
}

fn compute_water_normal(xz: vec2<f32>, t: f32) -> vec3<f32> {
    let eps = 0.025;
    let hx = evaluate_water_height(xz + vec2<f32>(eps, 0.0), t) - evaluate_water_height(xz - vec2<f32>(eps, 0.0), t);
    let hz = evaluate_water_height(xz + vec2<f32>(0.0, eps), t) - evaluate_water_height(xz - vec2<f32>(0.0, eps), t);
    return normalize(vec3<f32>(-hx / (2.0 * eps), 1.0, -hz / (2.0 * eps)));
}

// --- Real 8K Gaia Milky Way HDRI equirectangular evaluation ---
fn dir_to_equirect_uv(d: vec3<f32>) -> vec2<f32> {
    let phi = atan2(d.z, d.x);
    let u_coord = fract(phi / TWO_PI + 0.5);
    let v_coord = acos(clamp(d.y, -1.0, 1.0)) * INV_PI;
    return vec2<f32>(u_coord, v_coord);
}

fn eval_sky_hdri(rd: vec3<f32>) -> vec3<f32> {
    let uv = dir_to_equirect_uv(rd);
    let sky = textureSampleLevel(sky_hdri, s_clamp, uv, 0.0).rgb;
    return max(sky, vec3<f32>(0.0)) * u.sun_color_ibl.w;
}

// --- Two-Level Instanced BLAS/TLAS Intersection with Alpha-Cutout Foliage ---
struct WorldHit {
    t: f32,
    normal: vec3<f32>,
    geo_normal: vec3<f32>,
    tangent: vec3<f32>,
    uv: vec2<f32>,
    tint: vec3<f32>,
    material_index: u32,
    surface_mode: u32,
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

fn transform_point_3x4(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let p4 = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(r0, p4), dot(r1, p4), dot(r2, p4));
}

fn transform_dir_3x4(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(r0.xyz, d), dot(r1.xyz, d), dot(r2.xyz, d));
}

fn intersect_world(ro_w: vec3<f32>, rd_w: vec3<f32>, t_min: f32, t_max: f32, any_hit: bool) -> WorldHit {
    var best: WorldHit;
    best.t = t_max;
    best.normal = vec3<f32>(0.0, 1.0, 0.0);
    best.geo_normal = vec3<f32>(0.0, 1.0, 0.0);
    best.tangent = vec3<f32>(1.0, 0.0, 0.0);
    best.uv = vec2<f32>(0.0);
    best.tint = vec3<f32>(1.0);
    best.material_index = 0u;
    best.surface_mode = 0u;
    best.hit = 0u;

    let inv_rd_w = vec3<f32>(
        select(1e12, 1.0 / rd_w.x, abs(rd_w.x) > 1e-9),
        select(1e12, 1.0 / rd_w.y, abs(rd_w.y) > 1e-9),
        select(1e12, 1.0 / rd_w.z, abs(rd_w.z) > 1e-9)
    );

    var tlas_stack: array<u32, 48>;
    var tlas_sp = 1u;
    tlas_stack[0] = u.counts_flags.z;

    var blas_stack: array<u32, 48>;

    while (tlas_sp > 0u) {
        tlas_sp = tlas_sp - 1u;
        let t_node = bvh_nodes[tlas_stack[tlas_sp]];
        let t_box = intersect_aabb(ro_w, inv_rd_w, t_node.bounds_min, t_node.bounds_max, t_min, best.t);
        if (t_box >= 1e29) {
            continue;
        }
        if (t_node.prim_count > 0u) {
            let first_i = t_node.left_first;
            let cnt_i = t_node.prim_count;
            for (var ii = 0u; ii < cnt_i; ii = ii + 1u) {
                let inst_idx = prim_indices[first_i + ii];
                let inst = instances[inst_idx];
                let blas_root = bitcast<u32>(inst.nrm_col0_blas.w);
                let surf_mode = bitcast<u32>(inst.nrm_col1_mode.w);

                let ro_l = transform_point_3x4(inst.inv_row0, inst.inv_row1, inst.inv_row2, ro_w);
                let rd_l = transform_dir_3x4(inst.inv_row0, inst.inv_row1, inst.inv_row2, rd_w);
                let inv_rd_l = vec3<f32>(
                    select(1e12, 1.0 / rd_l.x, abs(rd_l.x) > 1e-9),
                    select(1e12, 1.0 / rd_l.y, abs(rd_l.y) > 1e-9),
                    select(1e12, 1.0 / rd_l.z, abs(rd_l.z) > 1e-9)
                );

                var blas_sp = 1u;
                blas_stack[0] = blas_root;
                while (blas_sp > 0u) {
                    blas_sp = blas_sp - 1u;
                    let b_node = bvh_nodes[blas_stack[blas_sp]];
                    let b_box = intersect_aabb(ro_l, inv_rd_l, b_node.bounds_min, b_node.bounds_max, t_min, best.t);
                    if (b_box >= 1e29) {
                        continue;
                    }
                    if (b_node.prim_count > 0u) {
                        let first_t = b_node.left_first;
                        let cnt_t = b_node.prim_count;
                        for (var ti = 0u; ti < cnt_t; ti = ti + 1u) {
                            let tri = triangles[prim_indices[first_t + ti]];
                            let v0 = tri.v0_u0.xyz;
                            let v1 = tri.v1_v0.xyz;
                            let v2 = tri.v2_u1.xyz;
                            let e1 = v1 - v0;
                            let e2 = v2 - v0;
                            let pvec = cross(rd_l, e2);
                            let det = dot(e1, pvec);
                            if (abs(det) > 1e-9) {
                                let inv_det = 1.0 / det;
                                let tvec = ro_l - v0;
                                let u_b = dot(tvec, pvec) * inv_det;
                                if (u_b >= -1e-5 && u_b <= 1.00001) {
                                    let qvec = cross(tvec, e1);
                                    let v_b = dot(rd_l, qvec) * inv_det;
                                    if (v_b >= -1e-5 && (u_b + v_b) <= 1.00001) {
                                        let t_hit = dot(e2, qvec) * inv_det;
                                        if (t_hit >= t_min && t_hit < best.t) {
                                            let w_b = max(0.0, 1.0 - u_b - v_b);
                                            let uv0 = vec2<f32>(tri.v0_u0.w, tri.v1_v0.w);
                                            let uv1 = vec2<f32>(tri.v2_u1.w, tri.n0_v1.w);
                                            let uv2 = vec2<f32>(tri.n1_u2.w, tri.n2_v2.w);
                                            let mat_idx = tri.tri_info.x;
                                            let mat = materials[mat_idx];
                                            let uv = (uv0 * w_b + uv1 * max(u_b, 0.0) + uv2 * max(v_b, 0.0)) * mat.emissive_uv.w;

                                            // Real 2K RGBA alpha-cutout test for ferns, fir needles, lupines, wildflowers
                                            // PLUS organic inward shoreline mask for creek water so straight water edges never stick out over the bank!
                                            var alpha_ok = true;
                                            if (surf_mode == 1u) {
                                                let pw_w = ro_w + rd_w * t_hit;
                                                let w_lat = abs(pw_w.x - evaluate_creek_center_x(pw_w.z));
                                                let shore_in = 0.08 + fbm2(pw_w.xz * 0.92) * 0.24 + fbm2(pw_w.xz * 2.75) * 0.10;
                                                if (w_lat > (0.68 - shore_in) || any_hit) {
                                                    alpha_ok = false;
                                                }
                                            } else if (mat.base_color_alpha.w > 0.01 && mat.tex_layers.x >= 0) {
                                                let a_s = textureSampleLevel(albedo_array, s_repeat, uv, mat.tex_layers.x, 0.0).a;
                                                if (a_s < mat.base_color_alpha.w) {
                                                    alpha_ok = false;
                                                }
                                            }
                                            if (alpha_ok) {
                                                let nrm_mat = mat3x3<f32>(
                                                    inst.nrm_col0_blas.xyz,
                                                    inst.nrm_col1_mode.xyz,
                                                    inst.nrm_col2_obj.xyz
                                                );
                                                let sn_l = normalize(
                                                    tri.n0_v1.xyz * w_b
                                                        + tri.n1_u2.xyz * max(u_b, 0.0)
                                                        + tri.n2_v2.xyz * max(v_b, 0.0)
                                                );
                                                let gn_l = normalize(cross(e1, e2));
                                                let duv1 = uv1 - uv0;
                                                let duv2 = uv2 - uv0;
                                                let r_det = duv1.x * duv2.y - duv2.x * duv1.y;
                                                var tan_l = e1;
                                                if (abs(r_det) > 1e-7) {
                                                    tan_l = (e1 * duv2.y - e2 * duv1.y) / r_det;
                                                }

                                                best.t = t_hit;
                                                best.normal = normalize(nrm_mat * sn_l);
                                                best.geo_normal = normalize(nrm_mat * gn_l);
                                                best.tangent = normalize(nrm_mat * tan_l);
                                                best.uv = uv;
                                                best.tint = inst.tint_uvscale.xyz;
                                                best.material_index = mat_idx;
                                                best.surface_mode = surf_mode;
                                                best.hit = 1u;
                                                if (any_hit) {
                                                    return best;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let lc = b_node.left_first;
                        let rc = lc + 1u;
                        let tl = intersect_aabb(ro_l, inv_rd_l, bvh_nodes[lc].bounds_min, bvh_nodes[lc].bounds_max, t_min, best.t);
                        let tr = intersect_aabb(ro_l, inv_rd_l, bvh_nodes[rc].bounds_min, bvh_nodes[rc].bounds_max, t_min, best.t);
                        if (tl < 1e29 && tr < 1e29) {
                            if (blas_sp + 2u <= 48u) {
                                if (tl < tr) {
                                    blas_stack[blas_sp] = rc;
                                    blas_stack[blas_sp + 1u] = lc;
                                } else {
                                    blas_stack[blas_sp] = lc;
                                    blas_stack[blas_sp + 1u] = rc;
                                }
                                blas_sp = blas_sp + 2u;
                            }
                        } else if (tl < 1e29 && blas_sp < 48u) {
                            blas_stack[blas_sp] = lc;
                            blas_sp = blas_sp + 1u;
                        } else if (tr < 1e29 && blas_sp < 48u) {
                            blas_stack[blas_sp] = rc;
                            blas_sp = blas_sp + 1u;
                        }
                    }
                }
            }
        } else {
            let lc = t_node.left_first;
            let rc = lc + 1u;
            let tl = intersect_aabb(ro_w, inv_rd_w, bvh_nodes[lc].bounds_min, bvh_nodes[lc].bounds_max, t_min, best.t);
            let tr = intersect_aabb(ro_w, inv_rd_w, bvh_nodes[rc].bounds_min, bvh_nodes[rc].bounds_max, t_min, best.t);
            if (tl < 1e29 && tr < 1e29) {
                if (tlas_sp + 2u <= 48u) {
                    if (tl < tr) {
                        tlas_stack[tlas_sp] = rc;
                        tlas_stack[tlas_sp + 1u] = lc;
                    } else {
                        tlas_stack[tlas_sp] = lc;
                        tlas_stack[tlas_sp + 1u] = rc;
                    }
                    tlas_sp = tlas_sp + 2u;
                }
            } else if (tl < 1e29 && tlas_sp < 48u) {
                tlas_stack[tlas_sp] = lc;
                tlas_sp = tlas_sp + 1u;
            } else if (tr < 1e29 && tlas_sp < 48u) {
                tlas_stack[tlas_sp] = rc;
                tlas_sp = tlas_sp + 1u;
            }
        }
    }
    return best;
}

// --- Continuous 3D Volumetric Campfire Combustion (exact BVH-occluded against real campfire_logs.gltf!) ---
// Returns vec4(emission.rgb, transmittance)
fn integrate_campfire_volume(
    ro_w: vec3<f32>,
    rd_w: vec3<f32>,
    t_surface: f32,
    seed: ptr<function, u32>,
) -> vec4<f32> {
    let fire_base = u.campfire_pos_rad.xyz;
    let fire_rad = max(u.campfire_pos_rad.w, 0.30);
    let flame_h = max(u.campfire_col_h.w, 0.65);
    let box_r = fire_rad * 1.45;
    let box_h = flame_h * 2.10;
    let bmin = fire_base + vec3<f32>(-box_r, -0.02, -box_r);
    let bmax = fire_base + vec3<f32>(box_r, box_h, box_r);

    let inv_rd = vec3<f32>(
        select(1e12, 1.0 / rd_w.x, abs(rd_w.x) > 1e-9),
        select(1e12, 1.0 / rd_w.y, abs(rd_w.y) > 1e-9),
        select(1e12, 1.0 / rd_w.z, abs(rd_w.z) > 1e-9)
    );
    let t0v = (bmin - ro_w) * inv_rd;
    let t1v = (bmax - ro_w) * inv_rd;
    let tsm = min(t0v, t1v);
    let tbg = max(t0v, t1v);
    let t_enter = max(max(tsm.x, max(tsm.y, tsm.z)), 1e-4);
    let t_exit = min(min(tbg.x, min(tbg.y, tbg.z)), t_surface);
    if (t_exit <= t_enter) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let time_s = u.time_exposure_fire.x;
    let steps = 64u;
    let dt = (t_exit - t_enter) / f32(steps);
    let jitter = rand_f32(seed);
    var trans = 1.0;
    var accum = vec3<f32>(0.0);

    let v_along = normalize(rd_w.xz + vec2<f32>(1e-5, 0.0));
    let v_across = vec2<f32>(-v_along.y, v_along.x);

    for (var s = 0u; s < steps; s = s + 1u) {
        if (trans < 0.02) {
            break;
        }
        let tc = t_enter + (f32(s) + jitter) * dt;
        let p_loc = (ro_w + rd_w * tc) - fire_base;
        let h = p_loc.y / flame_h;
        if (h < -0.02 || h > 2.05) {
            continue;
        }

        // Buoyant upward swirling advection + organic wind lean
        let lean = h * h * 0.11;
        let p_adv = p_loc - vec3<f32>(lean, time_s * 2.15, lean * 0.38);
        let warp = vec3<f32>(
            fbm3(p_adv * 3.6 + vec3<f32>(0.0, 0.0, 1.1)) - 0.5,
            fbm3(p_adv * 3.6 + vec3<f32>(5.2, 1.3, 2.8)) - 0.5,
            fbm3(p_adv * 3.6 + vec3<f32>(9.4, 3.7, 6.1)) - 0.5
        ) * (0.055 + h * 0.25);
        let pw = p_loc + warp;

        // Anisotropic curled flame sheets (distinct licking silk ribbons — ZERO solid white triangle!)
        let p_sheet = vec3<f32>(
            dot(pw.xz, v_across) * 8.4,
            pw.y * 3.4 - time_s * 4.6,
            dot(pw.xz, v_along) * 2.5
        );
        let n_lo = fbm3(p_sheet);
        let n_hi = fbm3(p_sheet * 2.15 + vec3<f32>(3.1, -time_s * 2.5, 1.7));
        let ridge_a = 1.0 - abs(n_lo * 2.0 - 1.0);
        let ridge_b = 1.0 - abs(n_hi * 2.0 - 1.0);
        let ribbon = pow(ridge_a, 1.95) * (0.48 + 0.88 * pow(ridge_b, 1.65));

        let core_r = max(0.32 - h * 0.20, 0.065);
        let r_xz = length(pw.xz);
        let vert_env = smoothstep(0.02, 0.10, h) * (1.0 - smoothstep(0.28, 1.04, h));
        let rad_env = 1.0 - smoothstep(core_r * 0.14, core_r, r_xz);
        let fuel = rad_env * vert_env;

        let flame_sheet = clamp(fuel * (0.24 + ribbon * 2.05) - (1.0 - ridge_a) * (0.18 + h * 0.44), 0.0, 1.0);
        let flame_dens = smoothstep(0.24, 0.66, flame_sheet);
        let temp_norm = clamp(flame_sheet * (0.82 - h * 0.42) + ribbon * fuel * 0.16, 0.0, 1.0);

        // Faint blue CH* premixed flame root at lowest 4cm near base wood
        let blue_mask = smoothstep(0.015, 0.045, h) * (1.0 - smoothstep(0.06, 0.12, h)) * flame_dens;
        let blue_emit = vec3<f32>(0.08, 0.28, 1.0) * (blue_mask * 0.35);

        // Pale nocturnal woodsmoke rising softly above flames
        let smoke_r = fire_rad * (0.45 + h * 0.48);
        let smoke_rad = 1.0 - smoothstep(smoke_r * 0.20, smoke_r, r_xz);
        let smoke_y = smoothstep(0.75, 1.25, h) * (1.0 - smoothstep(1.48, 2.02, h));
        let smoke_dens = smoke_rad * smoke_y * smoothstep(0.50, 0.84, n_lo) * (1.0 - clamp(flame_dens * 2.4, 0.0, 1.0));
        let smoke_col = vec3<f32>(0.060, 0.040, 0.028) * (1.0 - smoothstep(0.65, 1.65, h)) + vec3<f32>(0.010, 0.014, 0.022);

        // Pinpoint rising ember sparks (natural crisp glowing flecks — zero long vertical dashes)
        let sp_coord = p_loc * vec3<f32>(16.0, 7.5, 16.0) + vec3<f32>(sin(p_loc.y * 6.5 + time_s * 2.2) * 0.55, -time_s * 4.8, cos(p_loc.y * 5.8 + time_s * 1.9) * 0.55);
        let sp_cell = floor(sp_coord);
        let sp_jit = (hash33(sp_cell) - vec3<f32>(0.5)) * 0.72;
        let sp_frac = fract(sp_coord) - vec3<f32>(0.5) - sp_jit;
        let sp_rnd = hash31(sp_cell + vec3<f32>(17.3, 41.9, 8.7));
        let sp_dist = length(sp_frac * vec3<f32>(1.0, 0.62, 1.0));
        let sp_mask = smoothstep(0.945, 0.992, sp_rnd) * (1.0 - smoothstep(0.012, 0.058, sp_dist))
            * (1.0 - smoothstep(0.14, 0.58, length(p_loc.xz)))
            * smoothstep(0.22, 0.52, h) * (1.0 - smoothstep(1.45, 2.05, h));
        let spark_emit = vec3<f32>(34.0, 11.5, 1.4) * sp_mask;

        let emit_rgb = blackbody_fire_color(temp_norm) * (flame_dens * 3.15) + blue_emit + smoke_col * smoke_dens + spark_emit;
        let sigma_t = flame_dens * 3.5 + smoke_dens * 0.14;
        accum = accum + trans * emit_rgb * dt;
        trans = trans * exp(-sigma_t * dt);
    }

    return vec4<f32>(accum, trans);
}

fn eval_bsdf_and_pdf(
    n: vec3<f32>,
    wo: vec3<f32>,
    wi: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    thin_trans: f32,
) -> vec4<f32> {
    let nov = max(dot(n, wo), 1e-4);
    let nol_s = dot(n, wi);
    if (nol_s < 0.0) {
        if (thin_trans > 0.01) {
            let nl = -nol_s;
            let tint = min(albedo * vec3<f32>(1.18, 1.24, 0.78), vec3<f32>(0.96));
            return vec4<f32>(tint * thin_trans * INV_PI * nl, thin_trans * nl * INV_PI);
        }
        return vec4<f32>(0.0);
    }
    let nol = max(nol_s, 1e-4);
    let h = normalize(wo + wi);
    let noh = max(dot(n, h), 1e-4);
    let voh = max(dot(wo, h), 1e-4);
    let alpha = max(roughness * roughness, 0.003);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f = fresnel_schlick(voh, f0);
    let d = ggx_d(noh, alpha);
    let g2 = ggx_g2(nol, nov, alpha);
    let spec = f * d * g2 / max(4.0 * nov * nol, 1e-5);
    let diff = (vec3<f32>(1.0) - f) * (1.0 - metallic) * (1.0 - thin_trans) * albedo * INV_PI;
    let pdf_spec = ggx_g1(nov, alpha) * d / max(4.0 * nov, 1e-5);
    let pdf_diff = nol * INV_PI;
    let spec_p = clamp(mix(0.22, 0.90, metallic), 0.10, 0.95);
    return vec4<f32>((diff + spec) * nol, max(mix(pdf_diff, pdf_spec, spec_p), 1e-5));
}

@compute @workgroup_size(8, 8, 1)
fn cs_world_path_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.viewport_samples.x;
    let height = u.viewport_samples.y;
    let px = gid.x;
    let py = gid.y;
    if (px >= width || py >= height) {
        return;
    }

    let pixel_idx = py * width + px;
    let sample_offset = u.viewport_samples.z;
    let spp_batch = u.viewport_samples.w;
    let max_bounces = u.counts_flags.y;
    let num_lights = u.counts_flags.x;
    let time_s = u.time_exposure_fire.x;

    var accum = accum_buffer[pixel_idx];
    if (u.counts_flags.w != 0u) {
        accum = vec4<f32>(0.0);
    }

    for (var s = 0u; s < spp_batch; s = s + 1u) {
        let sample_id = sample_offset + s;
        var seed = pcg_hash(pixel_idx * 1973u + sample_id * 9277u + 26699u);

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

        var radiance = vec3<f32>(0.0);
        var throughput = vec3<f32>(1.0);

        for (var bounce = 0u; bounce < max_bounces; bounce = bounce + 1u) {
            let hit = intersect_world(ro, rd, 1e-4, 15000.0, false);
            let t_surf = select(15000.0, hit.t, hit.hit != 0u);

            // Continuous 3D volumetric campfire flames + smoke + sparks (exact BVH-occluded by real 3D logs!)
            if (u.time_exposure_fire.z > 0.01) {
                let fire_vol = integrate_campfire_volume(ro, rd, t_surf, &seed);
                radiance = radiance + throughput * fire_vol.rgb;
                throughput = throughput * fire_vol.a;
                if (max(throughput.x, max(throughput.y, throughput.z)) < 0.005) {
                    break;
                }
            }

            if (hit.hit == 0u) {
                var sky_c = eval_sky_hdri(rd);
                // Cool alpine twilight atmospheric airglow on indirect diffuse/reflection bounces
                // (keeps primary camera stars 100% pure 8K Gaia Milky Way while illuminating shadowed rocks & trees!)
                if (bounce > 0u) {
                    let sky_up = smoothstep(-0.08, 0.45, rd.y);
                    sky_c = sky_c * 2.2 + vec3<f32>(0.022, 0.036, 0.072) * sky_up;
                }
                radiance = radiance + throughput * sky_c;
                break;
            }

            let hit_p = ro + rd * hit.t;
            let mat = materials[hit.material_index];
            let front_face = dot(rd, hit.geo_normal) < 0.0;
            var geom_n = select(-hit.geo_normal, hit.geo_normal, front_face);
            var shade_n = select(-hit.normal, hit.normal, front_face);
            let wo = -rd;

            // --- Dielectric Mountain Creek Water (real ray-traced Fresnel reflections + direct fire shimmer + Snell refraction!) ---
            if (hit.surface_mode == 1u) {
                let water_n = compute_water_normal(hit_p.xz, time_s);
                let cos_i = max(dot(water_n, wo), 0.001);
                let f_r = fresnel_dielectric(cos_i, 1.0 / 1.333);

                // Direct specular shimmer of the campfire flames onto creek ripples!
                if (num_lights > 0u) {
                    let l_idx = min(u32(rand_f32(&seed) * f32(num_lights)), num_lights - 1u);
                    let light = lights[l_idx];
                    let to_l = light.pos_radius.xyz - hit_p;
                    let d2 = dot(to_l, to_l);
                    let dist = sqrt(max(d2, 1e-4));
                    if (dist < 22.0) {
                        let l_dir = to_l / dist;
                        if (dot(water_n, l_dir) > 0.0) {
                            let h_w = normalize(wo + l_dir);
                            let ndh = max(dot(water_n, h_w), 0.0);
                            let spec_w = pow(ndh, 240.0) * 1.45 + pow(ndh, 64.0) * 0.08;
                            let atten = (1.0 / max(d2 + 0.4, 0.4)) * (1.0 - smoothstep(4.0, 20.0, dist));
                            radiance = radiance + throughput * light.emission_weight.xyz * (f32(num_lights) * spec_w * atten * (0.15 + 0.85 * f_r));
                        }
                    }
                }

                if (rand_f32(&seed) < f_r) {
                    rd = normalize(reflect(-wo, water_n));
                    ro = hit_p + vec3<f32>(0.0, 2e-3, 0.0);
                } else {
                    let refr = refract(-wo, water_n, 1.0 / 1.333);
                    if (dot(refr, refr) < 1e-5) {
                        rd = normalize(reflect(-wo, water_n));
                        ro = hit_p + vec3<f32>(0.0, 2e-3, 0.0);
                    } else {
                        rd = normalize(refr);
                        ro = hit_p - vec3<f32>(0.0, 2e-3, 0.0);
                        throughput = throughput * vec3<f32>(0.72, 0.86, 0.92);
                    }
                }
                continue;
            }

            // Sample real 2K PBR textures
            var albedo = mat.base_color_alpha.xyz * hit.tint;
            var roughness = clamp(mat.pbr_params.y, 0.04, 0.98);
            var metallic = clamp(mat.pbr_params.x, 0.0, 1.0);
            let thin_trans = clamp(mat.pbr_params.w, 0.0, 0.65);

            if (hit.surface_mode == 3u) {
                // Full-res 2K USGS/NAIP Mount Shasta alpine ortho + LiDAR geological normal map
                let ortho_s = textureSampleLevel(massif_ortho, s_clamp, hit.uv, 0.0).rgb;
                let mn_s = textureSampleLevel(massif_normal, s_clamp, hit.uv, 0.0).xyz * 2.0 - vec3<f32>(1.0);
                let snow_luma = dot(ortho_s, vec3<f32>(0.2126, 0.7152, 0.0722));
                let is_snow = smoothstep(0.28, 0.68, snow_luma);
                let rock_tint = vec3<f32>(0.42, 0.46, 0.54);
                let snow_tint = vec3<f32>(1.15, 1.22, 1.36);
                albedo = ortho_s * mix(rock_tint, snow_tint, is_snow);
                roughness = mix(0.95, 0.72, is_snow);
                let t_raw = hit.tangent - shade_n * dot(hit.tangent, shade_n);
                let t_len = length(t_raw);
                if (t_len > 1e-4) {
                    let t_dir = t_raw / t_len;
                    let b_dir = -cross(shade_n, t_dir);
                    shade_n = normalize(t_dir * (mn_s.x * 0.9) + b_dir * (mn_s.y * 0.9) + shade_n * max(mn_s.z, 0.1));
                }
            } else {
                if (mat.tex_layers.x >= 0) {
                    let tex_c = textureSampleLevel(albedo_array, s_repeat, hit.uv, mat.tex_layers.x, 0.0).rgb;
                    albedo = albedo * tex_c;
                }
                if (mat.tex_layers.y > 0) {
                    let nmr = textureSampleLevel(normal_mr_array, s_repeat, hit.uv, mat.tex_layers.y, 0.0);
                    let map_xy = (nmr.xy * 2.0 - vec2<f32>(1.0)) * mat.pbr_params.z;
                    let map_z = sqrt(max(1.0 - dot(map_xy, map_xy), 0.02));
                    let t_raw = hit.tangent - shade_n * dot(hit.tangent, shade_n);
                    let t_len = length(t_raw);
                    if (t_len > 1e-4) {
                        let t_dir = t_raw / t_len;
                        let b_dir = cross(shade_n, t_dir);
                        shade_n = normalize(t_dir * map_xy.x + b_dir * map_xy.y + shade_n * map_z);
                    }
                    roughness = clamp(roughness * nmr.z, 0.05, 0.98);
                    metallic = clamp(metallic * nmr.w, 0.0, 1.0);
                }
            }

            // Ensure shading normal faces same hemisphere as view direction
            if (dot(shade_n, wo) < 0.0) {
                shade_n = normalize(shade_n - wo * (dot(shade_n, wo) - 0.05));
            }

            // Terrain capillary shoreline wetness + moss variation + dry matte volcanic soil around campfire hearth
            if (hit.surface_mode == 2u) {
                let macro_h = fbm2(hit_p.xz * 0.14);
                albedo = albedo * (0.76 + macro_h * 0.44);
                let cx = evaluate_creek_center_x(hit_p.z);
                let creek_d = abs(hit_p.x - cx);
                let hearth_d = length(hit_p.xz - u.campfire_pos_rad.xz);
                let dry_heat = smoothstep(1.05, 1.85, hearth_d);
                let wet = (1.0 - smoothstep(0.90, 1.75, creek_d))
                    * smoothstep(-54.0, -50.0, hit_p.z)
                    * (1.0 - smoothstep(48.0, 52.0, hit_p.z))
                    * dry_heat;
                albedo = mix(albedo, albedo * vec3<f32>(0.34, 0.36, 0.39), wet);
                roughness = mix(max(roughness, 0.86), 0.34, wet);
                let ash = 1.0 - smoothstep(0.28, 0.64, hearth_d);
                albedo = mix(albedo, vec3<f32>(0.028, 0.025, 0.024), ash * 0.88);
            }

            // Real burning wood charred alligator-skin glowing charcoal fissures strictly on 3D firewood/coals (NEVER hex web on dirt!)
            var surface_emit = mat.emissive_uv.xyz;
            if (hit.surface_mode == 4u || (hit.surface_mode == 2u && length(hit_p.xz - u.campfire_pos_rad.xz) < 0.40)) {
                let f_off = hit_p - u.campfire_pos_rad.xyz;
                let f_horiz = length(f_off.xz);
                let f_h = f_off.y;
                if (hit.surface_mode == 4u) {
                    let char_mask = (1.0 - smoothstep(0.14, 0.38, f_horiz)) * (1.0 - smoothstep(0.16, 0.44, f_h));
                    albedo = mix(albedo, vec3<f32>(0.016, 0.014, 0.013), char_mask * 0.94);
                    roughness = mix(roughness, 0.96, char_mask);
                    let organic_var = smoothstep(0.32, 0.76, fbm2(vec2<f32>(hit_p.x * 11.0 + hit_p.z * 9.0, f_h * 14.0)));
                    let crack = voronoi_crack2(vec2<f32>(hit_p.x + hit_p.z, f_h * 1.4) * 24.0) * organic_var;
                    let to_core = normalize(u.campfire_pos_rad.xyz + vec3<f32>(0.0, 0.12, 0.0) - hit_p);
                    let facing_fire = clamp(dot(shade_n, to_core) * 0.85 + 0.15, 0.0, 1.0);
                    let bed_boost = 1.0 - smoothstep(0.01, 0.10, f_h);
                    let heat = clamp(char_mask * (0.12 + crack * 0.95) * max(facing_fire, bed_boost), 0.0, 1.0);
                    surface_emit = surface_emit + blackbody_fire_color(heat * 0.56) * (heat * 2.6);
                } else {
                    // Organic glowing charcoal ember spots buried in powdery hearth ash (ZERO Voronoi grid on dirt!)
                    let coal_m = 1.0 - smoothstep(0.06, 0.36, f_horiz);
                    let ember_a = smoothstep(0.52, 0.84, fbm2(hit_p.xz * 15.0));
                    let ember_b = smoothstep(0.45, 0.82, fbm2(hit_p.xz * 34.0 + vec2<f32>(4.1, 7.3)));
                    let heat = clamp(coal_m * ember_a * (0.35 + 0.65 * ember_b), 0.0, 1.0);
                    surface_emit = surface_emit + blackbody_fire_color(heat * 0.52) * (heat * 1.85);
                }
            }

            if (surface_emit.x + surface_emit.y + surface_emit.z > 1e-4) {
                radiance = radiance + throughput * surface_emit;
            }

            // Atmospheric height-attenuated exponential fog on distant geometry (real Mount Shasta depth!)
            let height_atten = exp(-max(hit_p.y, 0.0) * 0.0042);
            let fog_amt = clamp((1.0 - exp(-hit.t * u.fog_color_density.w * height_atten)) * 0.65, 0.0, 0.85);
            if (fog_amt > 0.001) {
                radiance = radiance + throughput * u.fog_color_density.xyz * fog_amt;
                throughput = throughput * (1.0 - fog_amt);
            }

            // --- NEE #1: True Ray-Traced Campfire Volume Area Lights (casts real shadows through 3D logs & stones!) ---
            if (num_lights > 0u && hit.surface_mode != 3u) {
                let l_idx = min(u32(rand_f32(&seed) * f32(num_lights)), num_lights - 1u);
                let light = lights[l_idx];
                let z_s = 1.0 - 2.0 * rand_f32(&seed);
                let r_s = sqrt(max(0.0, 1.0 - z_s * z_s));
                let phi_s = TWO_PI * rand_f32(&seed);
                let l_pos = light.pos_radius.xyz + vec3<f32>(r_s * cos(phi_s), r_s * sin(phi_s), z_s) * light.pos_radius.w;
                let to_l = l_pos - hit_p;
                let dist_sq = dot(to_l, to_l);
                let dist = sqrt(max(dist_sq, 1e-6));
                if (dist < 28.0) {
                    let l_dir = to_l / dist;
                    let side_ok = (dot(shade_n, l_dir) > 0.0) || (thin_trans > 0.01 && dot(shade_n, l_dir) < 0.0);
                    if (side_ok) {
                        let sh_origin = select(hit_p - geom_n * 3e-3, hit_p + geom_n * 3e-3, dot(geom_n, l_dir) > 0.0);
                        let sh = intersect_world(sh_origin, l_dir, 1e-3, max(dist - light.pos_radius.w * 0.6, 0.02), true);
                        if (sh.hit == 0u) {
                            let eval = eval_bsdf_and_pdf(shade_n, wo, l_dir, albedo, roughness, metallic, thin_trans);
                            let falloff = 1.0 / max(dist_sq + 0.28, 0.28);
                            let range_fade = 1.0 - smoothstep(4.0, 26.0, dist);
                            let fire_c = eval.xyz * light.emission_weight.xyz * (f32(num_lights) * falloff * range_fade);
                            radiance = radiance + throughput * fire_c;
                        }
                    }
                }
            }

            // --- NEE #2: Direct Moon / Sun Light from Real HDRI Peak Direction ---
            if (u.sun_dir_intensity.w > 0.01) {
                let sun_dir = normalize(u.sun_dir_intensity.xyz);
                let sun_onb = make_onb(sun_dir);
                let jitter_disk = vec2<f32>(rand_f32(&seed) - 0.5, rand_f32(&seed) - 0.5) * 0.04;
                let wi_sun = normalize(sun_onb * vec3<f32>(jitter_disk.x, jitter_disk.y, 1.0));
                let side_ok = (dot(shade_n, wi_sun) > 0.0) || (thin_trans > 0.01 && dot(shade_n, wi_sun) < 0.0);
                if (side_ok) {
                    let sh_origin = select(hit_p - geom_n * 4e-3, hit_p + geom_n * 4e-3, dot(geom_n, wi_sun) > 0.0);
                    let sh = intersect_world(sh_origin, wi_sun, 1e-3, 12000.0, true);
                    if (sh.hit == 0u) {
                        let eval = eval_bsdf_and_pdf(shade_n, wo, wi_sun, albedo, roughness, metallic, thin_trans);
                        let sun_c = eval.xyz * u.sun_color_ibl.xyz * u.sun_dir_intensity.w;
                        radiance = radiance + throughput * sun_c;
                    }
                }
            }

            // --- BSDF Importance Sampling for Multi-Bounce Global Illumination ---
            let onb = make_onb(shade_n);
            let wo_l = vec3<f32>(dot(wo, onb[0]), dot(wo, onb[1]), max(dot(wo, onb[2]), 1e-4));
            let nov = wo_l.z;
            let alpha = max(roughness * roughness, 0.003);
            let u_mat = rand_f32(&seed);
            var bounce_w = vec3<f32>(1.0);
            var absorbed = false;

            if (u_mat < metallic) {
                let h_l = sample_ggx_vndf(wo_l, alpha, rand_f32(&seed), rand_f32(&seed));
                let wi_l = reflect(-wo_l, h_l);
                if (wi_l.z <= 1e-4) {
                    absorbed = true;
                } else {
                    let voh = max(dot(wo_l, h_l), 1e-4);
                    let fh = fresnel_schlick(voh, albedo);
                    let g_rat = ggx_g2(wi_l.z, nov, alpha) / max(ggx_g1(nov, alpha), 1e-5);
                    bounce_w = fh * g_rat;
                    rd = normalize(onb * wi_l);
                    ro = hit_p + geom_n * 3e-3;
                }
            } else {
                let h_l = sample_ggx_vndf(wo_l, alpha, rand_f32(&seed), rand_f32(&seed));
                let wi_s = reflect(-wo_l, h_l);
                let voh = max(dot(wo_l, h_l), 1e-4);
                let fh_s = fresnel_schlick(voh, vec3<f32>(0.04)).x;
                let g_rat = select(0.0, ggx_g2(max(wi_s.z, 1e-4), nov, alpha) / max(ggx_g1(nov, alpha), 1e-5), wi_s.z > 1e-4);
                let r_spec = clamp(fh_s * g_rat, 0.0, 1.0);
                if (rand_f32(&seed) < r_spec && wi_s.z > 1e-4) {
                    bounce_w = vec3<f32>(1.0);
                    rd = normalize(onb * wi_s);
                    ro = hit_p + geom_n * 3e-3;
                } else {
                    let wi_l = sample_cosine_hemisphere(rand_f32(&seed), rand_f32(&seed));
                    if (thin_trans > 0.01 && rand_f32(&seed) < thin_trans) {
                        rd = normalize(onb * vec3<f32>(wi_l.x, wi_l.y, -wi_l.z));
                        ro = hit_p - geom_n * 3e-3;
                        bounce_w = min(albedo * vec3<f32>(1.18, 1.24, 0.78), vec3<f32>(0.96));
                    } else {
                        rd = normalize(onb * wi_l);
                        ro = hit_p + geom_n * 3e-3;
                        bounce_w = albedo;
                    }
                }
            }

            if (absorbed) {
                break;
            }
            throughput = throughput * bounce_w;

            // Unbiased Russian Roulette from bounce 2+
            if (bounce >= 2u) {
                let p_surv = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.96);
                if (rand_f32(&seed) > p_surv) {
                    break;
                }
                throughput = throughput / p_surv;
            }
        }

        if (!any(radiance != radiance)) {
            var clamped = max(radiance, vec3<f32>(0.0));
            let luma = dot(clamped, vec3<f32>(0.2126, 0.7152, 0.0722));
            if (luma > 28.0) {
                clamped = clamped * (28.0 / luma);
            }
            accum = accum + vec4<f32>(clamped, 1.0);
        }
    }

    accum_buffer[pixel_idx] = accum;
}
"#;

pub struct WorldPathTracer {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    s_repeat: wgpu::Sampler,
    s_clamp: wgpu::Sampler,
}

impl WorldPathTracer {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wpt.shader"),
            source: wgpu::ShaderSource::Wgsl(WORLD_PATH_TRACER_WGSL.into()),
        });

        let ro_buf = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_2d = |binding: u32, dim: wgpu::TextureViewDimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: dim,
                multisampled: false,
            },
            count: None,
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wpt.bgl"),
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
                ro_buf(1),
                ro_buf(2),
                ro_buf(3),
                ro_buf(4),
                ro_buf(5),
                ro_buf(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_2d(8, wgpu::TextureViewDimension::D2Array),
                tex_2d(9, wgpu::TextureViewDimension::D2Array),
                tex_2d(10, wgpu::TextureViewDimension::D2),
                tex_2d(11, wgpu::TextureViewDimension::D2),
                tex_2d(12, wgpu::TextureViewDimension::D2),
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 14,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wpt.pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wpt.compute_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_world_path_trace"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wpt.uniforms"),
            size: std::mem::size_of::<WorldPtUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let s_repeat = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("wpt.s_repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let s_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("wpt.s_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            bind_group_layout,
            pipeline,
            uniform_buffer,
            s_repeat,
            s_clamp,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_shot(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        manifest: &WorldManifest,
        scene: &WorldPathTraceScene,
        camera: &InteractiveCamera,
        time_sec: f32,
        width: u32,
        height: u32,
        samples: u32,
        max_bounces: u32,
        out_png: &Path,
    ) -> Result<f32> {
        let accum_size = (width as u64) * (height as u64) * 16;
        let accum_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wpt.accum"),
            size: accum_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wpt.bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.bvh_nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene.prim_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scene.instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scene.triangles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: scene.materials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: scene.lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: accum_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&scene.albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&scene.normal_mr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&scene.sky_hdri_view),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&scene.massif_ortho_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&scene.massif_normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::Sampler(&self.s_repeat),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::Sampler(&self.s_clamp),
                },
            ],
        });

        let forward = camera.forward();
        let right = camera.right();
        let up = right.cross(forward).normalize();
        let tan_half_fov = (camera.fov_degrees.to_radians() * 0.5).tan();
        let aspect = (width as f32) / (height.max(1) as f32);
        let li = &manifest.lighting;
        let cf = &manifest.campfire;

        let start = Instant::now();
        let batch_size = 2u32;
        let mut done = 0u32;
        while done < samples {
            let spp_now = (samples - done).min(batch_size);
            let uniforms = WorldPtUniforms {
                cam_origin_fov: [camera.position.x, camera.position.y, camera.position.z, tan_half_fov],
                cam_forward_aspect: [forward.x, forward.y, forward.z, aspect],
                cam_right_aperture: [right.x, right.y, right.z, 0.0],
                cam_up_focus: [up.x, up.y, up.z, 4.0],
                viewport_samples: [width, height, done, spp_now],
                counts_flags: [
                    scene.num_lights,
                    max_bounces,
                    scene.tlas_root,
                    if done == 0 { 1 } else { 0 },
                ],
                sun_dir_intensity: [
                    scene.sun_direction.x,
                    scene.sun_direction.y,
                    scene.sun_direction.z,
                    li.sun_intensity,
                ],
                sun_color_ibl: [
                    scene.sun_color.x,
                    scene.sun_color.y,
                    scene.sun_color.z,
                    li.ibl_intensity,
                ],
                fog_color_density: [li.fog_color[0], li.fog_color[1], li.fog_color[2], li.fog_density],
                campfire_pos_rad: [
                    scene.campfire_world_pos.x,
                    scene.campfire_world_pos.y,
                    scene.campfire_world_pos.z,
                    cf.radius,
                ],
                campfire_col_h: [cf.color[0], cf.color[1], cf.color[2], cf.flame_height],
                time_exposure_fire: [
                    time_sec,
                    li.exposure,
                    if cf.enabled { cf.intensity } else { 0.0 },
                    if li.sun_intensity > 2.0 { 1.0 } else { 0.0 },
                ],
            };
            queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wpt.encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wpt.pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
            }
            queue.submit(Some(encoder.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            done += spp_now;
        }
        let gpu_ms = start.elapsed().as_secs_f32() * 1000.0;

        let linear = readback_vec4_buffer(device, queue, &accum_buffer, (width * height) as usize)?;
        let denoised = edge_preserving_hdr_denoise(&linear, width as usize, height as usize);
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for px in &denoised {
            let srgb = acescg_tonemap_srgb(Vec3::new(px[0], px[1], px[2]), li.exposure);
            rgba.extend_from_slice(&srgb);
        }
        if let Some(parent) = out_png.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, rgba)
            .ok_or_else(|| anyhow::anyhow!("Invalid RGBA buffer"))?;
        img.save(out_png)?;
        Ok(gpu_ms)
    }
}

/// Star- and spark-preserving 5x5 edge-stopping bilateral filter on scene-linear HDR.
/// Smooths Monte Carlo shadow/GI grain in rough forest dirt & rocks while leaving crisp 1-pixel
/// Milky Way stars, sparks, foliage silhouettes, and high-contrast edges untouched.
fn edge_preserving_hdr_denoise(src: &[[f32; 4]], width: usize, height: usize) -> Vec<[f32; 4]> {
    let mut out = src.to_vec();
    let kernel: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    for y in 2..height.saturating_sub(2) {
        for x in 2..width.saturating_sub(2) {
            let idx = y * width + x;
            let c = Vec3::new(src[idx][0], src[idx][1], src[idx][2]);
            let c_luma = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
            // Preserve crisp pinpoint Milky Way stars, sparks, and bright flame cores untouched
            if c_luma > 1.85 || c_luma < 0.0005 {
                continue;
            }
            // Check 4-neighbor contrast: if isolated bright star pixel on dark sky, leave untouched
            let n_avg = 0.25
                * (src[idx - 1][0] + src[idx + 1][0] + src[idx - width][0] + src[idx + width][0]
                    + src[idx - 1][1] + src[idx + 1][1] + src[idx - width][1] + src[idx + width][1])
                * 0.5;
            if c_luma > n_avg * 2.8 + 0.04 {
                continue;
            }

            let sigma = (0.28 * c_luma + 0.018).max(0.012);
            let inv_2sig2 = 0.5 / (sigma * sigma);
            let mut sum = Vec3::ZERO;
            let mut w_sum = 0.0f32;
            for ky in 0..5usize {
                let sy = y + ky - 2;
                let row_off = sy * width;
                let wy = kernel[ky];
                for kx in 0..5usize {
                    let sx = x + kx - 2;
                    let p = src[row_off + sx];
                    let q = Vec3::new(p[0], p[1], p[2]);
                    let diff = q - c;
                    let dist2 = diff.dot(diff);
                    let w = wy * kernel[kx] * (-dist2 * inv_2sig2).exp();
                    sum += q * w;
                    w_sum += w;
                }
            }
            if w_sum > 1e-5 {
                let res = sum / w_sum;
                out[idx] = [res.x, res.y, res.z, 1.0];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn run_world_pathtrace_suite(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    manifest: &WorldManifest,
    presets: &[CameraPreset],
    keyframes: &[CameraKeyframe],
    output_dir: &Path,
    width: u32,
    height: u32,
    samples: u32,
) -> Result<()> {
    std::fs::create_dir_all(output_dir)?;
    let scene = WorldPathTraceScene::build_from_manifest(device, queue, manifest)?;
    let tracer = WorldPathTracer::new(device);

    // Exact 4 side-by-side viewpoints matching mount-shasta-twilight-campfire-72s-preview (f05s, f25s, f45s, f65s)
    // plus macro botanical preset!
    let mut shots: Vec<(String, InteractiveCamera, f32)> = vec![
        (
            "pt-f05s-campfire.png".to_string(),
            InteractiveCamera::evaluate_keyframes(keyframes, 5.0 / 72.0),
            5.0,
        ),
        (
            "pt-f25s-wildflowers-lupines.png".to_string(),
            InteractiveCamera::evaluate_keyframes(keyframes, 25.0 / 72.0),
            25.0,
        ),
        (
            "pt-f45s-creek-boulders.png".to_string(),
            InteractiveCamera::evaluate_keyframes(keyframes, 45.0 / 72.0),
            45.0,
        ),
        (
            "pt-f65s-milkyway-shasta.png".to_string(),
            InteractiveCamera::evaluate_keyframes(keyframes, 65.0 / 72.0),
            65.0,
        ),
    ];
    if presets.len() >= 3 {
        shots.push((
            "pt-preset-02-campfire-creek.png".to_string(),
            InteractiveCamera::from_preset(&presets[1]),
            3.2,
        ));
        shots.push((
            "pt-preset-03-lupine-macro.png".to_string(),
            InteractiveCamera::from_preset(&presets[2]),
            6.5,
        ));
    }

    for (name, cam, time_s) in &shots {
        let out_path = output_dir.join(name);
        let ms = tracer.render_shot(
            device,
            queue,
            manifest,
            &scene,
            cam,
            *time_s,
            width,
            height,
            samples,
            5,
            &out_path,
        )?;
        println!(
            "world-pathtrace {:32} {}x{} {:3} spp  {:8.1} ms -> {}",
            name,
            width,
            height,
            samples,
            ms,
            out_path.display()
        );
    }

    Ok(())
}
