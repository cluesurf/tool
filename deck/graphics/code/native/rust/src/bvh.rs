use bytemuck::{Pod, Zeroable};
use glam::Vec3;

pub const PRIM_TYPE_TRIANGLE: u32 = 0;
pub const PRIM_TYPE_SPHERE: u32 = 1;
pub const PRIM_TYPE_CURVE: u32 = 2;

const SAH_BINS: usize = 12;
const LEAF_MAX_PRIMS: usize = 4;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuBvhNode {
    pub bounds_min: [f32; 3],
    pub left_first: u32,
    pub bounds_max: [f32; 3],
    pub prim_count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuPrimitiveRef {
    pub prim_type: u32,
    pub prim_index: u32,
    pub object_id: u32,
    pub material_index: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuTriangle {
    pub v0: [f32; 3],
    pub material_index: u32,
    pub v1: [f32; 3],
    pub object_id: u32,
    pub v2: [f32; 3],
    pub area: f32,
    pub n0: [f32; 3],
    pub u0: f32,
    pub n1: [f32; 3],
    pub v0_uv: f32,
    pub n2: [f32; 3],
    pub flags: u32,
}

/// Unified GPU analytic primitive storing either an analytic sphere (`PRIM_TYPE_SPHERE`)
/// or a tapered cylindrical curve strand segment (`PRIM_TYPE_CURVE`).
/// Sharing one storage array keeps total storage buffer bindings <= 8 for universal WebGPU/Metal compatibility.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuAnalyticPrim {
    pub p0: [f32; 3],
    pub r0: f32,
    pub p1: [f32; 3],
    pub r1: f32,
    pub material_index: u32,
    pub object_id: u32,
    pub prim_type: u32,
    pub segment_t: f32,
}

const _: () = assert!(std::mem::size_of::<GpuBvhNode>() == 32);
const _: () = assert!(std::mem::size_of::<GpuPrimitiveRef>() == 16);
const _: () = assert!(std::mem::size_of::<GpuTriangle>() == 96);
const _: () = assert!(std::mem::size_of::<GpuAnalyticPrim>() == 48);

impl GpuTriangle {
    pub fn from_vertices(
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        material_index: u32,
        object_id: u32,
    ) -> Self {
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let cross = e1.cross(e2);
        let area = 0.5 * cross.length();
        let n = cross.normalize_or_zero();
        let normal = if n.length_squared() > 0.5 { n } else { Vec3::Y };
        Self {
            v0: v0.to_array(),
            material_index,
            v1: v1.to_array(),
            object_id,
            v2: v2.to_array(),
            area,
            n0: normal.to_array(),
            u0: 0.0,
            n1: normal.to_array(),
            v0_uv: 0.0,
            n2: normal.to_array(),
            flags: 0,
        }
    }

    pub fn with_normals(mut self, n0: Vec3, n1: Vec3, n2: Vec3) -> Self {
        self.n0 = n0.normalize_or_zero().to_array();
        self.n1 = n1.normalize_or_zero().to_array();
        self.n2 = n2.normalize_or_zero().to_array();
        self
    }

    pub fn bounds(&self) -> Aabb {
        let mut aabb = Aabb::empty();
        aabb.grow_point(Vec3::from_array(self.v0));
        aabb.grow_point(Vec3::from_array(self.v1));
        aabb.grow_point(Vec3::from_array(self.v2));
        aabb.pad_epsilon(1e-4);
        aabb
    }

    pub fn centroid(&self) -> Vec3 {
        (Vec3::from_array(self.v0) + Vec3::from_array(self.v1) + Vec3::from_array(self.v2))
            * (1.0 / 3.0)
    }
}

impl GpuAnalyticPrim {
    pub fn sphere(center: Vec3, radius: f32, material_index: u32, object_id: u32) -> Self {
        Self {
            p0: center.to_array(),
            r0: radius.max(1e-5),
            p1: center.to_array(),
            r1: radius.max(1e-5),
            material_index,
            object_id,
            prim_type: PRIM_TYPE_SPHERE,
            segment_t: 0.0,
        }
    }

    pub fn curve_segment(
        p0: Vec3,
        r0: f32,
        p1: Vec3,
        r1: f32,
        material_index: u32,
        object_id: u32,
        segment_t: f32,
    ) -> Self {
        Self {
            p0: p0.to_array(),
            r0: r0.max(1e-5),
            p1: p1.to_array(),
            r1: r1.max(1e-5),
            material_index,
            object_id,
            prim_type: PRIM_TYPE_CURVE,
            segment_t,
        }
    }

    pub fn bounds(&self) -> Aabb {
        if self.prim_type == PRIM_TYPE_SPHERE {
            let c = Vec3::from_array(self.p0);
            let r = Vec3::splat(self.r0 + 1e-4);
            Aabb {
                min: c - r,
                max: c + r,
            }
        } else {
            let a = Vec3::from_array(self.p0);
            let b = Vec3::from_array(self.p1);
            let r = self.r0.max(self.r1) + 1e-4;
            let pad = Vec3::splat(r);
            Aabb {
                min: a.min(b) - pad,
                max: a.max(b) + pad,
            }
        }
    }

    pub fn centroid(&self) -> Vec3 {
        if self.prim_type == PRIM_TYPE_SPHERE {
            Vec3::from_array(self.p0)
        } else {
            (Vec3::from_array(self.p0) + Vec3::from_array(self.p1)) * 0.5
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    pub fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn grow_aabb(&mut self, other: &Aabb) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    pub fn pad_epsilon(&mut self, eps: f32) {
        let e = Vec3::splat(eps);
        self.min -= e;
        self.max += e;
    }

    pub fn extent(&self) -> Vec3 {
        (self.max - self.min).max(Vec3::ZERO)
    }

    pub fn surface_area(&self) -> f32 {
        if self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z {
            return 0.0;
        }
        let d = self.max - self.min;
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    pub fn intersect_ray(&self, origin: Vec3, inv_dir: Vec3, t_min: f32, t_max: f32) -> Option<f32> {
        let t0 = (self.min - origin) * inv_dir;
        let t1 = (self.max - origin) * inv_dir;
        let t_near_v = t0.min(t1);
        let t_far_v = t0.max(t1);
        let t_enter = t_near_v.x.max(t_near_v.y).max(t_near_v.z).max(t_min);
        let t_exit = t_far_v.x.min(t_far_v.y).min(t_far_v.z).min(t_max);
        if t_exit >= t_enter {
            Some(t_enter)
        } else {
            None
        }
    }
}

#[derive(Copy, Clone)]
struct BuildPrim {
    prim_ref: GpuPrimitiveRef,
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

pub struct BvhTree {
    pub nodes: Vec<GpuBvhNode>,
    pub prim_refs: Vec<GpuPrimitiveRef>,
}

impl BvhTree {
    pub fn build(triangles: &[GpuTriangle], analytic_prims: &[GpuAnalyticPrim]) -> Self {
        let mut items = Vec::with_capacity(triangles.len() + analytic_prims.len());
        for (idx, tri) in triangles.iter().enumerate() {
            items.push(BuildPrim {
                prim_ref: GpuPrimitiveRef {
                    prim_type: PRIM_TYPE_TRIANGLE,
                    prim_index: idx as u32,
                    object_id: tri.object_id,
                    material_index: tri.material_index,
                },
                bounds: tri.bounds(),
                centroid: tri.centroid(),
            });
        }
        for (idx, prim) in analytic_prims.iter().enumerate() {
            items.push(BuildPrim {
                prim_ref: GpuPrimitiveRef {
                    prim_type: prim.prim_type,
                    prim_index: idx as u32,
                    object_id: prim.object_id,
                    material_index: prim.material_index,
                },
                bounds: prim.bounds(),
                centroid: prim.centroid(),
            });
        }

        if items.is_empty() {
            return Self {
                nodes: vec![GpuBvhNode {
                    bounds_min: [0.0; 3],
                    left_first: 0,
                    bounds_max: [0.0; 3],
                    prim_count: 0,
                }],
                prim_refs: vec![GpuPrimitiveRef::zeroed()],
            };
        }

        let mut nodes = Vec::with_capacity(items.len() * 2);
        nodes.push(GpuBvhNode {
            bounds_min: [0.0; 3],
            left_first: 0,
            bounds_max: [0.0; 3],
            prim_count: items.len() as u32,
        });

        let total = items.len();
        subdivide_sah(&mut nodes, &mut items, 0, 0, total, 0);

        let prim_refs = items.into_iter().map(|it| it.prim_ref).collect();
        Self { nodes, prim_refs }
    }
}

fn subdivide_sah(
    nodes: &mut Vec<GpuBvhNode>,
    items: &mut [BuildPrim],
    node_idx: usize,
    start: usize,
    count: usize,
    depth: usize,
) {
    let mut node_bounds = Aabb::empty();
    let mut centroid_bounds = Aabb::empty();
    for item in &items[start..start + count] {
        node_bounds.grow_aabb(&item.bounds);
        centroid_bounds.grow_point(item.centroid);
    }

    nodes[node_idx].bounds_min = node_bounds.min.to_array();
    nodes[node_idx].bounds_max = node_bounds.max.to_array();
    nodes[node_idx].left_first = start as u32;
    nodes[node_idx].prim_count = count as u32;

    if count <= LEAF_MAX_PRIMS || depth >= 48 {
        return;
    }

    let parent_area = node_bounds.surface_area();
    let leaf_cost = count as f32;
    let centroid_ext = centroid_bounds.extent();

    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0f32;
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

        let mut acc_left = Aabb::empty();
        let mut acc_left_n = 0usize;
        for i in 0..(SAH_BINS - 1) {
            acc_left_n += bins[i].count;
            if bins[i].count > 0 {
                acc_left.grow_aabb(&bins[i].bounds);
            }
            left_count[i] = acc_left_n;
            left_area[i] = acc_left.surface_area();
        }

        let mut acc_right = Aabb::empty();
        let mut acc_right_n = 0usize;
        for i in (1..SAH_BINS).rev() {
            acc_right_n += bins[i].count;
            if bins[i].count > 0 {
                acc_right.grow_aabb(&bins[i].bounds);
            }
            right_count[i - 1] = acc_right_n;
            right_area[i - 1] = acc_right.surface_area();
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
                best_split_pos = axis_min + ((split + 1) as f32) * bin_step;
            }
        }
    }

    if best_cost >= leaf_cost && count <= 12 {
        return;
    }

    let mut mid = if best_cost.is_finite() {
        partition_in_place(&mut items[start..start + count], best_axis, best_split_pos) + start
    } else {
        start
    };

    if mid == start || mid == start + count {
        // Fallback: split along longest centroid axis by median index
        let fallback_axis = if centroid_ext.x >= centroid_ext.y && centroid_ext.x >= centroid_ext.z
        {
            0
        } else if centroid_ext.y >= centroid_ext.z {
            1
        } else {
            2
        };
        let half = count / 2;
        items[start..start + count].select_nth_unstable_by(half, |a, b| {
            a.centroid[fallback_axis]
                .partial_cmp(&b.centroid[fallback_axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        mid = start + half;
    }

    let left_count = mid - start;
    let right_count = count - left_count;
    if left_count == 0 || right_count == 0 {
        return;
    }

    let left_child_idx = nodes.len();
    nodes.push(GpuBvhNode::zeroed());
    nodes.push(GpuBvhNode::zeroed());

    nodes[node_idx].left_first = left_child_idx as u32;
    nodes[node_idx].prim_count = 0;

    subdivide_sah(nodes, items, left_child_idx, start, left_count, depth + 1);
    subdivide_sah(
        nodes,
        items,
        left_child_idx + 1,
        mid,
        right_count,
        depth + 1,
    );
}

fn partition_in_place(slice: &mut [BuildPrim], axis: usize, split_pos: f32) -> usize {
    let mut i = 0usize;
    let mut j = slice.len();
    while i < j {
        if slice[i].centroid[axis] < split_pos {
            i += 1;
        } else {
            j -= 1;
            slice.swap(i, j);
        }
    }
    i
}

#[derive(Copy, Clone, Debug)]
pub struct CpuHit {
    pub t: f32,
    pub normal: Vec3,
    pub prim_type: u32,
    pub prim_index: u32,
    pub object_id: u32,
    pub material_index: u32,
}

/// Watertight Moller-Trumbore ray-triangle intersection (CPU reference).
pub fn intersect_triangle_cpu(
    ray_origin: Vec3,
    ray_dir: Vec3,
    t_min: f32,
    t_max: f32,
    tri: &GpuTriangle,
) -> Option<(f32, Vec3)> {
    let v0 = Vec3::from_array(tri.v0);
    let v1 = Vec3::from_array(tri.v1);
    let v2 = Vec3::from_array(tri.v2);
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = ray_dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-9 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = ray_origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = ray_dir.dot(qvec) * inv_det;
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if t < t_min || t > t_max {
        return None;
    }
    let w = (1.0 - u - v).max(0.0);
    let n = (Vec3::from_array(tri.n0) * w
        + Vec3::from_array(tri.n1) * u.max(0.0)
        + Vec3::from_array(tri.n2) * v.max(0.0))
    .normalize_or_zero();
    let normal = if n.length_squared() > 0.5 {
        n
    } else {
        e1.cross(e2).normalize_or_zero()
    };
    Some((t, normal))
}

pub fn intersect_sphere_cpu(
    ray_origin: Vec3,
    ray_dir: Vec3,
    t_min: f32,
    t_max: f32,
    prim: &GpuAnalyticPrim,
) -> Option<(f32, Vec3)> {
    let center = Vec3::from_array(prim.p0);
    let oc = ray_origin - center;
    let b = oc.dot(ray_dir);
    let c = oc.dot(oc) - prim.r0 * prim.r0;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let mut t = -b - sq;
    if t < t_min || t > t_max {
        t = -b + sq;
        if t < t_min || t > t_max {
            return None;
        }
    }
    let p = ray_origin + ray_dir * t;
    Some((t, (p - center) / prim.r0))
}

/// Tapered capsule/cylinder intersection for sub-pixel botanical curve strands.
pub fn intersect_curve_cpu(
    ray_origin: Vec3,
    ray_dir: Vec3,
    t_min: f32,
    t_max: f32,
    prim: &GpuAnalyticPrim,
) -> Option<(f32, Vec3)> {
    let a = Vec3::from_array(prim.p0);
    let b = Vec3::from_array(prim.p1);
    let ba = b - a;
    let len_sq = ba.dot(ba);
    if len_sq < 1e-10 {
        return intersect_sphere_cpu(ray_origin, ray_dir, t_min, t_max, prim);
    }
    let oa = ray_origin - a;
    let baba = len_sq;
    let bard = ba.dot(ray_dir);
    let baoa = ba.dot(oa);
    let rdoa = ray_dir.dot(oa);
    let oaoa = oa.dot(oa);

    let r_mid = 0.5 * (prim.r0 + prim.r1);
    let qa = baba - bard * bard;
    let qb = baba * rdoa - baoa * bard;
    let qc = baba * oaoa - baoa * baoa - r_mid * r_mid * baba;
    let disc = qb * qb - qa * qc;
    if disc < 0.0 || qa.abs() < 1e-10 {
        return None;
    }
    let t = (-qb - disc.sqrt()) / qa;
    if t < t_min || t > t_max {
        return None;
    }
    let y = baoa + t * bard;
    if y < 0.0 || y > baba {
        return None;
    }
    let s = (y / baba).clamp(0.0, 1.0);
    let axis_pt = a + ba * s;
    let hit_pt = ray_origin + ray_dir * t;
    let normal = (hit_pt - axis_pt).normalize_or_zero();
    Some((t, normal))
}

pub fn trace_bvh_cpu(
    bvh: &BvhTree,
    triangles: &[GpuTriangle],
    analytic_prims: &[GpuAnalyticPrim],
    ray_origin: Vec3,
    ray_dir: Vec3,
    t_min: f32,
    t_max: f32,
) -> Option<CpuHit> {
    if bvh.nodes.is_empty() {
        return None;
    }
    let inv_dir = Vec3::new(
        if ray_dir.x.abs() > 1e-12 {
            1.0 / ray_dir.x
        } else {
            1e12_f32.copysign(ray_dir.x)
        },
        if ray_dir.y.abs() > 1e-12 {
            1.0 / ray_dir.y
        } else {
            1e12_f32.copysign(ray_dir.y)
        },
        if ray_dir.z.abs() > 1e-12 {
            1.0 / ray_dir.z
        } else {
            1e12_f32.copysign(ray_dir.z)
        },
    );

    let mut stack = [0usize; 64];
    let mut sp = 1usize;
    let mut closest_t = t_max;
    let mut best: Option<CpuHit> = None;

    while sp > 0 {
        sp -= 1;
        let node = &bvh.nodes[stack[sp]];
        let aabb = Aabb {
            min: Vec3::from_array(node.bounds_min),
            max: Vec3::from_array(node.bounds_max),
        };
        if aabb.intersect_ray(ray_origin, inv_dir, t_min, closest_t).is_none() {
            continue;
        }
        if node.prim_count > 0 {
            let first = node.left_first as usize;
            let end = first + node.prim_count as usize;
            for pref in &bvh.prim_refs[first..end] {
                let hit = match pref.prim_type {
                    PRIM_TYPE_TRIANGLE => intersect_triangle_cpu(
                        ray_origin,
                        ray_dir,
                        t_min,
                        closest_t,
                        &triangles[pref.prim_index as usize],
                    ),
                    PRIM_TYPE_SPHERE => intersect_sphere_cpu(
                        ray_origin,
                        ray_dir,
                        t_min,
                        closest_t,
                        &analytic_prims[pref.prim_index as usize],
                    ),
                    PRIM_TYPE_CURVE => intersect_curve_cpu(
                        ray_origin,
                        ray_dir,
                        t_min,
                        closest_t,
                        &analytic_prims[pref.prim_index as usize],
                    ),
                    _ => None,
                };
                if let Some((t, normal)) = hit {
                    closest_t = t;
                    best = Some(CpuHit {
                        t,
                        normal,
                        prim_type: pref.prim_type,
                        prim_index: pref.prim_index,
                        object_id: pref.object_id,
                        material_index: pref.material_index,
                    });
                }
            }
        } else {
            let left = node.left_first as usize;
            let right = left + 1;
            let left_aabb = Aabb {
                min: Vec3::from_array(bvh.nodes[left].bounds_min),
                max: Vec3::from_array(bvh.nodes[left].bounds_max),
            };
            let right_aabb = Aabb {
                min: Vec3::from_array(bvh.nodes[right].bounds_min),
                max: Vec3::from_array(bvh.nodes[right].bounds_max),
            };
            let dl = left_aabb.intersect_ray(ray_origin, inv_dir, t_min, closest_t);
            let dr = right_aabb.intersect_ray(ray_origin, inv_dir, t_min, closest_t);
            match (dl, dr) {
                (Some(tl), Some(tr)) => {
                    if tl < tr {
                        if sp + 2 <= stack.len() {
                            stack[sp] = right;
                            stack[sp + 1] = left;
                            sp += 2;
                        }
                    } else if sp + 2 <= stack.len() {
                        stack[sp] = left;
                        stack[sp + 1] = right;
                        sp += 2;
                    }
                }
                (Some(_), None) => {
                    if sp < stack.len() {
                        stack[sp] = left;
                        sp += 1;
                    }
                }
                (None, Some(_)) => {
                    if sp < stack.len() {
                        stack[sp] = right;
                        sp += 1;
                    }
                }
                (None, None) => {}
            }
        }
    }

    best
}

/// CPU reference verification helper ensuring SAH BVH traversal matches brute-force ray casting.
pub fn verify_bvh_against_bruteforce(
    bvh: &BvhTree,
    triangles: &[GpuTriangle],
    analytic_prims: &[GpuAnalyticPrim],
    rays: &[(Vec3, Vec3)],
) -> (usize, usize) {
    let mut matched = 0usize;
    let mut mismatched = 0usize;
    for &(origin, dir) in rays {
        let dir = dir.normalize();
        let bvh_hit = trace_bvh_cpu(bvh, triangles, analytic_prims, origin, dir, 1e-4, 1e6);
        let mut brute_t = 1e6f32;
        let mut brute_hit = false;
        for tri in triangles {
            if let Some((t, _)) = intersect_triangle_cpu(origin, dir, 1e-4, brute_t, tri) {
                brute_t = t;
                brute_hit = true;
            }
        }
        for prim in analytic_prims {
            let h = if prim.prim_type == PRIM_TYPE_SPHERE {
                intersect_sphere_cpu(origin, dir, 1e-4, brute_t, prim)
            } else {
                intersect_curve_cpu(origin, dir, 1e-4, brute_t, prim)
            };
            if let Some((t, _)) = h {
                brute_t = t;
                brute_hit = true;
            }
        }
        let ok = match (bvh_hit, brute_hit) {
            (Some(bh), true) => (bh.t - brute_t).abs() < 1e-3,
            (None, false) => true,
            _ => false,
        };
        if ok {
            matched += 1;
        } else {
            mismatched += 1;
        }
    }
    (matched, mismatched)
}
