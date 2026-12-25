use bytemuck::{Pod, Zeroable};
use glam::Vec3;

pub const PRIM_TYPE_TRIANGLE: u32 = 0;
pub const PRIM_TYPE_SPHERE: u32 = 1;
pub const PRIM_TYPE_CURVE: u32 = 2;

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
        let d = crate::oracle_ray_aabb(
            origin.x as f64, origin.y as f64, origin.z as f64,
            inv_dir.x as f64, inv_dir.y as f64, inv_dir.z as f64,
            self.min.x as f64, self.min.y as f64, self.min.z as f64,
            self.max.x as f64, self.max.y as f64, self.max.z as f64,
            t_min as f64, t_max as f64,
        );
        if d < 1e29 { Some(d as f32) } else { None }
    }
}

pub struct BvhTree {
    pub nodes: Vec<GpuBvhNode>,
    pub prim_refs: Vec<GpuPrimitiveRef>,
}

impl BvhTree {
    pub fn build(triangles: &[GpuTriangle], analytic_prims: &[GpuAnalyticPrim]) -> Self {
        let total = triangles.len() + analytic_prims.len();
        if total == 0 {
            return Self {
                nodes: vec![GpuBvhNode {
                    bounds_min: [0.0; 3], left_first: 0, bounds_max: [0.0; 3], prim_count: 0,
                }],
                prim_refs: vec![GpuPrimitiveRef::zeroed()],
            };
        }
        let mut raw_refs = Vec::with_capacity(total);
        let mut item_indices = Vec::with_capacity(total);
        let (mut min_x, mut min_y, mut min_z) = (Vec::with_capacity(total), Vec::with_capacity(total), Vec::with_capacity(total));
        let (mut max_x, mut max_y, mut max_z) = (Vec::with_capacity(total), Vec::with_capacity(total), Vec::with_capacity(total));
        for (idx, tri) in triangles.iter().enumerate() {
            let b = tri.bounds();
            item_indices.push(raw_refs.len() as i64);
            raw_refs.push(GpuPrimitiveRef {
                prim_type: PRIM_TYPE_TRIANGLE, prim_index: idx as u32,
                object_id: tri.object_id, material_index: tri.material_index,
            });
            min_x.push(b.min.x as f64); min_y.push(b.min.y as f64); min_z.push(b.min.z as f64);
            max_x.push(b.max.x as f64); max_y.push(b.max.y as f64); max_z.push(b.max.z as f64);
        }
        for (idx, prim) in analytic_prims.iter().enumerate() {
            let b = prim.bounds();
            item_indices.push(raw_refs.len() as i64);
            raw_refs.push(GpuPrimitiveRef {
                prim_type: prim.prim_type, prim_index: idx as u32,
                object_id: prim.object_id, material_index: prim.material_index,
            });
            min_x.push(b.min.x as f64); min_y.push(b.min.y as f64); min_z.push(b.min.z as f64);
            max_x.push(b.max.x as f64); max_y.push(b.max.y as f64); max_z.push(b.max.z as f64);
        }
        let built = crate::build_world_sah_bvh(&item_indices, &min_x, &min_y, &min_z, &max_x, &max_y, &max_z);
        let nodes = built.nodes.borrow().iter().map(|n| GpuBvhNode {
            bounds_min: [n.min_x as f32, n.min_y as f32, n.min_z as f32],
            left_first: n.left_first as u32,
            bounds_max: [n.max_x as f32, n.max_y as f32, n.max_z as f32],
            prim_count: n.primitive_count as u32,
        }).collect();
        let prim_refs = built.primitive_indices.iter().map(|&idx| raw_refs[idx as usize]).collect();
        Self { nodes, prim_refs }
    }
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

/// Watertight Moller-Trumbore ray-triangle intersection (pure-Fate oracle).
pub fn intersect_triangle_cpu(
    ray_origin: Vec3, ray_dir: Vec3, t_min: f32, t_max: f32, tri: &GpuTriangle,
) -> Option<(f32, Vec3)> {
    let hit = crate::oracle_ray_triangle(
        ray_origin.x as f64, ray_origin.y as f64, ray_origin.z as f64,
        ray_dir.x as f64, ray_dir.y as f64, ray_dir.z as f64,
        tri.v0[0] as f64, tri.v0[1] as f64, tri.v0[2] as f64,
        tri.v1[0] as f64, tri.v1[1] as f64, tri.v1[2] as f64,
        tri.v2[0] as f64, tri.v2[1] as f64, tri.v2[2] as f64,
        t_min as f64, t_max as f64,
    );
    if !hit.hit { return None; }
    let (u, v) = (hit.barycentric_u as f32, hit.barycentric_v as f32);
    let w = (1.0 - u - v).max(0.0);
    let n = (Vec3::from_array(tri.n0) * w + Vec3::from_array(tri.n1) * u.max(0.0) + Vec3::from_array(tri.n2) * v.max(0.0)).normalize_or_zero();
    let normal = if n.length_squared() > 0.5 { n } else { (Vec3::from_array(tri.v1) - Vec3::from_array(tri.v0)).cross(Vec3::from_array(tri.v2) - Vec3::from_array(tri.v0)).normalize_or_zero() };
    Some((hit.distance as f32, normal))
}

pub fn intersect_sphere_cpu(
    ray_origin: Vec3, ray_dir: Vec3, t_min: f32, t_max: f32, prim: &GpuAnalyticPrim,
) -> Option<(f32, Vec3)> {
    let d = crate::oracle_ray_sphere(
        ray_origin.x as f64, ray_origin.y as f64, ray_origin.z as f64,
        ray_dir.x as f64, ray_dir.y as f64, ray_dir.z as f64,
        prim.p0[0] as f64, prim.p0[1] as f64, prim.p0[2] as f64,
        prim.r0 as f64, t_min as f64, t_max as f64,
    );
    if d >= 1e29 { return None; }
    let t = d as f32;
    let center = Vec3::from_array(prim.p0);
    Some((t, (ray_origin + ray_dir * t - center) / prim.r0))
}

/// Tapered capsule/cylinder intersection for sub-pixel botanical curve strands (pure-Fate oracle).
pub fn intersect_curve_cpu(
    ray_origin: Vec3, ray_dir: Vec3, t_min: f32, t_max: f32, prim: &GpuAnalyticPrim,
) -> Option<(f32, Vec3)> {
    let d = crate::oracle_ray_curve(
        ray_origin.x as f64, ray_origin.y as f64, ray_origin.z as f64,
        ray_dir.x as f64, ray_dir.y as f64, ray_dir.z as f64,
        prim.p0[0] as f64, prim.p0[1] as f64, prim.p0[2] as f64, prim.r0 as f64,
        prim.p1[0] as f64, prim.p1[1] as f64, prim.p1[2] as f64, prim.r1 as f64,
        t_min as f64, t_max as f64,
    );
    if d >= 1e29 { return None; }
    let t = d as f32;
    let (a, b) = (Vec3::from_array(prim.p0), Vec3::from_array(prim.p1));
    let ba = b - a;
    let len_sq = ba.dot(ba);
    let hit_pt = ray_origin + ray_dir * t;
    let axis_pt = if len_sq < 1e-10 { a } else { a + ba * ((hit_pt - a).dot(ba) / len_sq).clamp(0.0, 1.0) };
    Some((t, (hit_pt - axis_pt).normalize_or_zero()))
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
