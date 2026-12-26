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
    pub fn from_vertices(v0: Vec3, v1: Vec3, v2: Vec3, material_index: u32, object_id: u32) -> Self {
        let cross = (v1 - v0).cross(v2 - v0);
        let n = cross.normalize_or_zero();
        let normal = if n.length_squared() > 0.5 { n } else { Vec3::Y }.to_array();
        Self {
            v0: v0.to_array(), material_index, v1: v1.to_array(), object_id,
            v2: v2.to_array(), area: 0.5 * cross.length(),
            n0: normal, u0: 0.0, n1: normal, v0_uv: 0.0, n2: normal, flags: 0,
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
}

impl GpuAnalyticPrim {
    pub fn sphere(center: Vec3, radius: f32, material_index: u32, object_id: u32) -> Self {
        let r = radius.max(1e-5);
        Self { p0: center.to_array(), r0: r, p1: center.to_array(), r1: r, material_index, object_id, prim_type: PRIM_TYPE_SPHERE, segment_t: 0.0 }
    }

    pub fn curve_segment(p0: Vec3, r0: f32, p1: Vec3, r1: f32, material_index: u32, object_id: u32, segment_t: f32) -> Self {
        Self { p0: p0.to_array(), r0: r0.max(1e-5), p1: p1.to_array(), r1: r1.max(1e-5), material_index, object_id, prim_type: PRIM_TYPE_CURVE, segment_t }
    }

    pub fn bounds(&self) -> Aabb {
        if self.prim_type == PRIM_TYPE_SPHERE {
            let (c, r) = (Vec3::from_array(self.p0), Vec3::splat(self.r0 + 1e-4));
            Aabb { min: c - r, max: c + r }
        } else {
            let (a, b, pad) = (Vec3::from_array(self.p0), Vec3::from_array(self.p1), Vec3::splat(self.r0.max(self.r1) + 1e-4));
            Aabb { min: a.min(b) - pad, max: a.max(b) + pad }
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
        Self { min: Vec3::splat(f32::INFINITY), max: Vec3::splat(f32::NEG_INFINITY) }
    }

    pub fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn pad_epsilon(&mut self, eps: f32) {
        let e = Vec3::splat(eps);
        self.min -= e;
        self.max += e;
    }

    pub fn surface_area(&self) -> f32 {
        if self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z { return 0.0; }
        let d = self.max - self.min;
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }
}

pub struct BvhTree {
    pub nodes: Vec<GpuBvhNode>,
    pub prim_refs: Vec<GpuPrimitiveRef>,
}

fn rc_vec<T>(v: Vec<T>) -> std::rc::Rc<std::cell::RefCell<Vec<T>>> {
    std::rc::Rc::new(std::cell::RefCell::new(v))
}

impl BvhTree {
    pub fn build(triangles: &[GpuTriangle], analytic_prims: &[GpuAnalyticPrim]) -> Self {
        let (nt, na) = (triangles.len(), analytic_prims.len());
        let (mut v0x, mut v0y, mut v0z) = (Vec::with_capacity(nt), Vec::with_capacity(nt), Vec::with_capacity(nt));
        let (mut v1x, mut v1y, mut v1z) = (Vec::with_capacity(nt), Vec::with_capacity(nt), Vec::with_capacity(nt));
        let (mut v2x, mut v2y, mut v2z) = (Vec::with_capacity(nt), Vec::with_capacity(nt), Vec::with_capacity(nt));
        let (mut tm, mut to) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
        for t in triangles {
            v0x.push(t.v0[0] as f64); v0y.push(t.v0[1] as f64); v0z.push(t.v0[2] as f64);
            v1x.push(t.v1[0] as f64); v1y.push(t.v1[1] as f64); v1z.push(t.v1[2] as f64);
            v2x.push(t.v2[0] as f64); v2y.push(t.v2[1] as f64); v2z.push(t.v2[2] as f64);
            tm.push(t.material_index as i64); to.push(t.object_id as i64);
        }
        let (mut p0x, mut p0y, mut p0z, mut r0) = (Vec::with_capacity(na), Vec::with_capacity(na), Vec::with_capacity(na), Vec::with_capacity(na));
        let (mut p1x, mut p1y, mut p1z, mut r1) = (Vec::with_capacity(na), Vec::with_capacity(na), Vec::with_capacity(na), Vec::with_capacity(na));
        let (mut pk, mut pm, mut po) = (Vec::with_capacity(na), Vec::with_capacity(na), Vec::with_capacity(na));
        for p in analytic_prims {
            p0x.push(p.p0[0] as f64); p0y.push(p.p0[1] as f64); p0z.push(p.p0[2] as f64); r0.push(p.r0 as f64);
            p1x.push(p.p1[0] as f64); p1y.push(p.p1[1] as f64); p1z.push(p.p1[2] as f64); r1.push(p.r1 as f64);
            pk.push(p.prim_type as i64); pm.push(p.material_index as i64); po.push(p.object_id as i64);
        }
        let packed = crate::build_reference_bvh_from_primitives(
            rc_vec(v0x), rc_vec(v0y), rc_vec(v0z), rc_vec(v1x), rc_vec(v1y), rc_vec(v1z),
            rc_vec(v2x), rc_vec(v2y), rc_vec(v2z), rc_vec(tm), rc_vec(to),
            rc_vec(p0x), rc_vec(p0y), rc_vec(p0z), rc_vec(r0), rc_vec(p1x), rc_vec(p1y), rc_vec(p1z), rc_vec(r1),
            rc_vec(pk), rc_vec(pm), rc_vec(po),
        );
        let (nf, nu, pr) = (packed.nodes_f32.borrow(), packed.nodes_u32.borrow(), packed.prim_refs_u32.borrow());
        let nodes = (0..packed.node_count.max(0) as usize).map(|i| {
            let (fb, ub) = (i * 6, i * 2);
            GpuBvhNode {
                bounds_min: [nf[fb] as f32, nf[fb + 1] as f32, nf[fb + 2] as f32],
                left_first: nu[ub] as u32,
                bounds_max: [nf[fb + 3] as f32, nf[fb + 4] as f32, nf[fb + 5] as f32],
                prim_count: nu[ub + 1] as u32,
            }
        }).collect();
        let prim_refs = pr.chunks_exact(4).map(|c| GpuPrimitiveRef {
            prim_type: c[0] as u32, prim_index: c[1] as u32, object_id: c[2] as u32, material_index: c[3] as u32,
        }).collect();
        Self { nodes, prim_refs }
    }
}

pub fn verify_bvh_oracle_64() -> (usize, usize) {
    let matched = crate::verify_reference_bvh_oracle(64).clamp(0, 64) as usize;
    (matched, 64 - matched)
}
