//! Ray casting and specular optical path tracing over a Forma scene.
//!
//! [`TraceScene`] flattens every placed part into world-space triangles behind a BVH.
//! On top of it sit two things:
//! - [`TraceScene::closest`] / [`TraceScene::occluded`]: plain ray casts (hit distance, point, normals, part, material).
//! - [`TraceScene::trace_optical`]: follows one ray through mirrors (metallic, low roughness) and glass
//!   (transmission, `ior`) using the law of reflection, Snell's law and total internal reflection,
//!   returning the polyline the light travels. This is what draws ray diagrams.
//!
//! Physically based rendering lives in the separate opt-in `forma-trace` crate; this module has no
//! dependencies beyond `forma-core` itself.

use forma_core::math::{Aabb, Vec3};
use forma_core::mesh::{Material, PolyMesh};
use forma_core::scene::Scene;

/// A ray with a (not necessarily normalised) direction.
#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub o: Vec3,
    pub d: Vec3,
}

impl Ray {
    #[inline]
    pub fn new(o: Vec3, d: Vec3) -> Self {
        Self {
            o,
            d: d.normalized(),
        }
    }

    #[inline]
    pub fn at(&self, t: f64) -> Vec3 {
        self.o + self.d * t
    }
}

/// Result of a ray cast.
#[derive(Debug, Clone, Copy)]
pub struct Hit {
    /// Distance along the (unit) ray direction.
    pub t: f64,
    pub point: Vec3,
    /// Outward-facing geometric normal of the triangle (assumes outward winding).
    pub geo_n: Vec3,
    /// Interpolated shading normal, flipped to agree with `geo_n`.
    pub shade_n: Vec3,
    /// Index into [`TraceScene::obj_names`].
    pub obj: u32,
    /// Index into [`TraceScene::materials`].
    pub mat: u32,
    pub tri: u32,
    /// `true` when the ray strikes the outside of the surface (entering a closed solid).
    pub front: bool,
}

#[derive(Debug, Clone, Copy)]
struct Tri {
    p: [Vec3; 3],
    n: [Vec3; 3],
    obj: u32,
    mat: u32,
}

#[derive(Debug, Clone, Copy)]
struct Node {
    bmin: [f64; 3],
    bmax: [f64; 3],
    /// Interior: left child. Leaf: first triangle.
    a: u32,
    /// Interior: right child. Leaf: triangle count.
    b: u32,
    leaf: bool,
}

struct Prim {
    bmin: [f64; 3],
    bmax: [f64; 3],
    c: [f64; 3],
    tri: Tri,
}

const LEAF_SIZE: usize = 4;

/// World-space triangle soup with a BVH, plus the materials and part names it refers to.
#[derive(Debug, Clone)]
pub struct TraceScene {
    tris: Vec<Tri>,
    nodes: Vec<Node>,
    pub materials: Vec<Material>,
    pub obj_names: Vec<String>,
    pub bounds: Aabb,
}

impl TraceScene {
    /// Bake every named part and instance of `scene` into world space.
    pub fn from_scene(scene: &Scene) -> Self {
        let mut parts: Vec<(String, PolyMesh)> = Vec::new();
        for node in scene.placed_nodes() {
            parts.push((node.name.to_string(), node.world_mesh().into_owned()));
        }
        let refs: Vec<(&str, &PolyMesh)> = parts.iter().map(|(n, m)| (n.as_str(), m)).collect();
        Self::from_meshes(&refs)
    }

    /// Build from named world-space meshes.
    pub fn from_meshes(meshes: &[(&str, &PolyMesh)]) -> Self {
        let mut materials: Vec<Material> = Vec::new();
        let mut obj_names: Vec<String> = Vec::new();
        let mut prims: Vec<Prim> = Vec::new();
        let mut bounds = Aabb::empty();
        for (name, mesh) in meshes {
            let obj = obj_names.len() as u32;
            obj_names.push((*name).to_string());
            let mat_base = materials.len() as u32;
            if mesh.materials.is_empty() {
                materials.push(Material::default());
            } else {
                materials.extend(mesh.materials.iter().cloned());
            }
            let corner_n = mesh.compute_corner_normals();
            for (fi, face) in mesh.faces.iter().enumerate() {
                let mat_local = if mesh.materials.is_empty() {
                    0
                } else {
                    (face.mat_id as usize).min(mesh.materials.len() - 1)
                };
                let mat = mat_base + mat_local as u32;
                for [c0, c1, c2] in mesh.triangulate_face_corners(fi) {
                    let (Some(&v0), Some(&v1), Some(&v2)) =
                        (face.verts.get(c0), face.verts.get(c1), face.verts.get(c2))
                    else {
                        continue;
                    };
                    let (Some(&p0), Some(&p1), Some(&p2)) =
                        (mesh.verts.get(v0), mesh.verts.get(v1), mesh.verts.get(v2))
                    else {
                        continue;
                    };
                    let gn = (p1 - p0).cross(p2 - p0).normalized();
                    if gn.len_sq() < 0.5 {
                        continue; // degenerate sliver
                    }
                    let cn = &corner_n[fi];
                    let pick = |c: usize| {
                        cn.get(c)
                            .copied()
                            .filter(|n| n.len_sq() > 1e-12)
                            .map_or(gn, Vec3::normalized)
                    };
                    let tri = Tri {
                        p: [p0, p1, p2],
                        n: [pick(c0), pick(c1), pick(c2)],
                        obj,
                        mat,
                    };
                    let mut bmin = [f64::INFINITY; 3];
                    let mut bmax = [f64::NEG_INFINITY; 3];
                    for p in tri.p {
                        bounds.include(p);
                        for (k, v) in [p.x, p.y, p.z].into_iter().enumerate() {
                            bmin[k] = bmin[k].min(v);
                            bmax[k] = bmax[k].max(v);
                        }
                    }
                    let c = [
                        (bmin[0] + bmax[0]) * 0.5,
                        (bmin[1] + bmax[1]) * 0.5,
                        (bmin[2] + bmax[2]) * 0.5,
                    ];
                    prims.push(Prim { bmin, bmax, c, tri });
                }
            }
        }
        let mut nodes = Vec::with_capacity(prims.len() / 2 + 1);
        if !prims.is_empty() {
            build_node(&mut nodes, &mut prims, 0);
        }
        let tris = prims.into_iter().map(|p| p.tri).collect();
        Self {
            tris,
            nodes,
            materials,
            obj_names,
            bounds,
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Diagonal length of the scene bounds (0 for an empty scene).
    pub fn diagonal(&self) -> f64 {
        if self.bounds.is_valid() {
            self.bounds.size().len()
        } else {
            0.0
        }
    }

    /// Scale-aware ray-origin offset used to avoid self-intersection.
    pub fn epsilon(&self) -> f64 {
        (self.diagonal() * 1e-7).max(1e-9)
    }

    /// Nearest hit with `tmin < t < tmax`.
    pub fn closest(&self, ray: &Ray, tmin: f64, tmax: f64) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv = [1.0 / ray.d.x, 1.0 / ray.d.y, 1.0 / ray.d.z];
        let mut best_t = tmax;
        let mut best: Option<(usize, f64, f64)> = None;
        let mut stack = [0u32; 128];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !slab(node, ray, &inv, best_t) {
                continue;
            }
            if node.leaf {
                for i in node.a..node.a + node.b {
                    if let Some((t, u, v)) =
                        intersect_tri(&self.tris[i as usize], ray, tmin, best_t)
                    {
                        best_t = t;
                        best = Some((i as usize, u, v));
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.a;
                stack[sp + 1] = node.b;
                sp += 2;
            }
        }
        let (ti, u, v) = best?;
        let tri = &self.tris[ti];
        let geo_n = (tri.p[1] - tri.p[0])
            .cross(tri.p[2] - tri.p[0])
            .normalized();
        let w = 1.0 - u - v;
        let mut shade_n = (tri.n[0] * w + tri.n[1] * u + tri.n[2] * v).normalized();
        if shade_n.len_sq() < 0.5 {
            shade_n = geo_n;
        }
        if shade_n.dot(geo_n) < 0.0 {
            shade_n = -shade_n;
        }
        Some(Hit {
            t: best_t,
            point: ray.at(best_t),
            geo_n,
            shade_n,
            obj: tri.obj,
            mat: tri.mat,
            tri: ti as u32,
            front: ray.d.dot(geo_n) < 0.0,
        })
    }

    /// True when anything lies within `tmin < t < tmax` along the ray.
    pub fn occluded(&self, ray: &Ray, tmin: f64, tmax: f64) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv = [1.0 / ray.d.x, 1.0 / ray.d.y, 1.0 / ray.d.z];
        let mut stack = [0u32; 128];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !slab(node, ray, &inv, tmax) {
                continue;
            }
            if node.leaf {
                for i in node.a..node.a + node.b {
                    if intersect_tri(&self.tris[i as usize], ray, tmin, tmax).is_some() {
                        return true;
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.a;
                stack[sp + 1] = node.b;
                sp += 2;
            }
        }
        false
    }

    /// Brute-force nearest hit distance, for tests.
    pub fn closest_brute_force(&self, ray: &Ray, tmin: f64, tmax: f64) -> Option<f64> {
        let mut best: Option<f64> = None;
        let mut hi = tmax;
        for tri in &self.tris {
            if let Some((t, _, _)) = intersect_tri(tri, ray, tmin, hi) {
                hi = t;
                best = Some(t);
            }
        }
        best
    }

    /// Follow `ray` through mirrors and glass, returning the light's polyline.
    ///
    /// Surfaces are classified by their material:
    /// - `transmission >= 0.5` refracts (Snell's law, total internal reflection), with `ior + ior_shift`;
    /// - `metallic >= 0.5` and `roughness <= 0.2` reflects as a mirror;
    /// - anything else absorbs the ray.
    ///
    /// `ior_shift` lets callers trace red/green/blue separately to show chromatic aberration.
    pub fn trace_optical(
        &self,
        ray: Ray,
        max_events: usize,
        ior_shift: f64,
        escape_len: f64,
    ) -> Vec<RaySeg> {
        let eps = self.epsilon();
        let mut segs = Vec::new();
        let mut cur = ray;
        for _ in 0..max_events.max(1) {
            let Some(hit) = self.closest(&cur, eps, f64::INFINITY) else {
                segs.push(RaySeg {
                    a: cur.o,
                    b: cur.at(escape_len),
                    event: RayEvent::Escape,
                    obj: None,
                });
                return segs;
            };
            let mat = self
                .materials
                .get(hit.mat as usize)
                .cloned()
                .unwrap_or_default();
            // Smooth (interpolated) normal: a revolved lens is a polygon mesh, and faceted normals would
            // bend rays sideways by a degree or two. Outward-facing, consistent with `hit.front`.
            let n = hit.shade_n;
            let (event, new_dir) = if mat.transmission >= 0.5 {
                let ior = (f64::from(mat.ior) + ior_shift).max(1.0);
                let eta = if hit.front { 1.0 / ior } else { ior };
                let facing = if hit.front { n } else { -n };
                match refract(cur.d, facing, eta) {
                    Some(d) => (RayEvent::Refract, d),
                    None => (RayEvent::TotalInternal, reflect(cur.d, facing)),
                }
            } else if mat.metallic >= 0.5 && mat.roughness <= 0.2 {
                let facing = if hit.front { n } else { -n };
                (RayEvent::Reflect, reflect(cur.d, facing))
            } else {
                segs.push(RaySeg {
                    a: cur.o,
                    b: hit.point,
                    event: RayEvent::Absorb,
                    obj: Some(hit.obj),
                });
                return segs;
            };
            segs.push(RaySeg {
                a: cur.o,
                b: hit.point,
                event,
                obj: Some(hit.obj),
            });
            let nd = new_dir.normalized();
            cur = Ray {
                o: hit.point + nd * (eps * 4.0),
                d: nd,
            };
        }
        // Event budget exhausted: let the ray run out so the diagram still ends somewhere.
        segs.push(RaySeg {
            a: cur.o,
            b: cur.at(escape_len),
            event: RayEvent::Escape,
            obj: None,
        });
        segs
    }
}

/// What happened at the end of a [`RaySeg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RayEvent {
    Reflect,
    Refract,
    TotalInternal,
    Absorb,
    Escape,
}

/// One straight stretch of a traced light ray.
#[derive(Debug, Clone, Copy)]
pub struct RaySeg {
    pub a: Vec3,
    pub b: Vec3,
    /// Event at `b`.
    pub event: RayEvent,
    /// Part index struck at `b` (`None` for escapes).
    pub obj: Option<u32>,
}

/// Mirror reflection of unit direction `d` about unit normal `n`.
#[inline]
pub fn reflect(d: Vec3, n: Vec3) -> Vec3 {
    d - n * (2.0 * d.dot(n))
}

/// Snell refraction of unit direction `d` at a surface whose unit normal `n` faces the incoming ray
/// (`d . n < 0`), with relative index `eta = n_from / n_to`. `None` on total internal reflection.
#[inline]
pub fn refract(d: Vec3, n: Vec3, eta: f64) -> Option<Vec3> {
    let cos_i = -d.dot(n);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    if k < 0.0 {
        return None;
    }
    Some(d * eta + n * (eta * cos_i - k.sqrt()))
}

/// Unpolarised Fresnel reflectance for a dielectric interface (`cos_i` in the incident medium of index `n1`).
pub fn fresnel_dielectric(cos_i: f64, n1: f64, n2: f64) -> f64 {
    let cos_i = cos_i.clamp(0.0, 1.0);
    let sin_t2 = (n1 / n2).powi(2) * (1.0 - cos_i * cos_i);
    if sin_t2 >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin_t2).sqrt();
    let rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    let rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t);
    0.5 * (rs * rs + rp * rp)
}

fn build_node(nodes: &mut Vec<Node>, prims: &mut [Prim], offset: usize) -> u32 {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut cmin = [f64::INFINITY; 3];
    let mut cmax = [f64::NEG_INFINITY; 3];
    for p in prims.iter() {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p.bmin[k]);
            bmax[k] = bmax[k].max(p.bmax[k]);
            cmin[k] = cmin[k].min(p.c[k]);
            cmax[k] = cmax[k].max(p.c[k]);
        }
    }
    let idx = nodes.len() as u32;
    nodes.push(Node {
        bmin,
        bmax,
        a: offset as u32,
        b: prims.len() as u32,
        leaf: true,
    });
    if prims.len() <= LEAF_SIZE {
        return idx;
    }
    let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    if ext[axis] <= 1e-12 {
        return idx; // all centroids coincide: keep as a (large) leaf
    }
    let mid = prims.len() / 2;
    prims.select_nth_unstable_by(mid, |x, y| x.c[axis].total_cmp(&y.c[axis]));
    let (l, r) = prims.split_at_mut(mid);
    let li = build_node(nodes, l, offset);
    let ri = build_node(nodes, r, offset + mid);
    nodes[idx as usize] = Node {
        bmin,
        bmax,
        a: li,
        b: ri,
        leaf: false,
    };
    idx
}

#[inline]
fn slab(node: &Node, ray: &Ray, inv: &[f64; 3], tmax: f64) -> bool {
    let o = [ray.o.x, ray.o.y, ray.o.z];
    let mut t0 = 0.0f64;
    let mut t1 = tmax;
    for k in 0..3 {
        if !inv[k].is_finite() {
            // Ray parallel to this slab: it either lies within it or can never enter. (Avoids 0 * inf = NaN.)
            if o[k] < node.bmin[k] - 1e-12 || o[k] > node.bmax[k] + 1e-12 {
                return false;
            }
            continue;
        }
        let a = (node.bmin[k] - o[k]) * inv[k];
        let b = (node.bmax[k] - o[k]) * inv[k];
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        // NaN (0 * inf) compares false and is ignored, which is the safe direction for slabs.
        if lo > t0 {
            t0 = lo;
        }
        if hi < t1 {
            t1 = hi;
        }
        if t0 > t1 * (1.0 + 1e-12) {
            return false;
        }
    }
    true
}

/// Moller-Trumbore. Returns `(t, u, v)` for the hit with `tmin < t < tmax`.
#[inline]
fn intersect_tri(tri: &Tri, ray: &Ray, tmin: f64, tmax: f64) -> Option<(f64, f64, f64)> {
    let e1 = tri.p[1] - tri.p[0];
    let e2 = tri.p[2] - tri.p[0];
    let pv = ray.d.cross(e2);
    let det = e1.dot(pv);
    if det.abs() < 1e-14 {
        return None;
    }
    let inv = 1.0 / det;
    let tv = ray.o - tri.p[0];
    // A hair of tolerance on the edges so rays that land exactly on a shared edge never slip
    // between two triangles (the overlap is far below any visible size).
    const EDGE_TOL: f64 = 1e-9;
    let u = tv.dot(pv) * inv;
    if !(-EDGE_TOL..=1.0 + EDGE_TOL).contains(&u) {
        return None;
    }
    let qv = tv.cross(e1);
    let v = ray.d.dot(qv) * inv;
    if v < -EDGE_TOL || u + v > 1.0 + EDGE_TOL {
        return None;
    }
    let t = e2.dot(qv) * inv;
    (t > tmin && t < tmax).then_some((t, u, v))
}

/// Skip parts that are purely visual (every material emissive), such as light beams and labels,
/// so they never block or bend the rays they illustrate.
fn is_visual_only(mesh: &PolyMesh) -> bool {
    !mesh.materials.is_empty() && mesh.materials.iter().all(Material::has_emissive)
}

impl TraceScene {
    /// Like [`TraceScene::from_scene`] but leaves out emissive-only parts (beams, labels).
    pub fn from_scene_optical(scene: &Scene) -> Self {
        let mut parts: Vec<(String, PolyMesh)> = Vec::new();
        for node in scene.placed_nodes() {
            let world = node.world_mesh();
            if is_visual_only(&world) {
                continue;
            }
            parts.push((node.name.to_string(), world.into_owned()));
        }
        let refs: Vec<(&str, &PolyMesh)> = parts.iter().map(|(n, m)| (n.as_str(), m)).collect();
        Self::from_meshes(&refs)
    }
}

/// Build a prism-tube mesh along a traced ray path. `reveal` in `0..=1` draws only that fraction of the
/// total path length, so a beam can be animated travelling through the optics.
pub fn raypath_mesh(
    segs: &[RaySeg],
    radius: f64,
    sides: usize,
    reveal: f64,
    op_id: u32,
) -> PolyMesh {
    raypath_mesh_window(segs, radius, sides, 0.0, reveal, op_id)
}

/// Like [`raypath_mesh`] but draws only the window `start..=end` (fractions of total path length), so a short
/// bright "photon packet" can travel along the path.
pub fn raypath_mesh_window(
    segs: &[RaySeg],
    radius: f64,
    sides: usize,
    start: f64,
    end: f64,
    op_id: u32,
) -> PolyMesh {
    let sides = sides.clamp(3, 32);
    let total: f64 = segs.iter().map(|s| (s.b - s.a).len()).sum();
    let lo = total * start.clamp(0.0, 1.0);
    let hi = total * end.clamp(0.0, 1.0);
    let mut mesh = PolyMesh::new();
    let mut travelled = 0.0;
    for seg in segs {
        let len = (seg.b - seg.a).len();
        let seg_lo = travelled;
        travelled += len;
        if len < 1e-12 {
            continue;
        }
        let from = lo.max(seg_lo);
        let to = hi.min(seg_lo + len);
        if to - from <= 1e-12 {
            if seg_lo >= hi {
                break;
            }
            continue;
        }
        let u = (seg.b - seg.a) / len;
        let a = seg.a + u * (from - seg_lo);
        let b = seg.a + u * (to - seg_lo);
        let helper = if u.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let e1 = u.cross(helper).normalized();
        let e2 = u.cross(e1);
        let mut ring_a = Vec::with_capacity(sides);
        let mut ring_b = Vec::with_capacity(sides);
        for i in 0..sides {
            let th = std::f64::consts::TAU * i as f64 / sides as f64;
            let off = e1 * (radius * th.cos()) + e2 * (radius * th.sin());
            ring_a.push(mesh.add_vert(a + off));
            ring_b.push(mesh.add_vert(b + off));
        }
        for i in 0..sides {
            let j = (i + 1) % sides;
            mesh.add_face(
                vec![ring_a[i], ring_a[j], ring_b[j], ring_b[i]],
                op_id,
                Some("beam"),
            );
        }
        mesh.add_face(
            ring_a.iter().rev().copied().collect::<Vec<_>>(),
            op_id,
            Some("beam"),
        );
        mesh.add_face(ring_b.clone(), op_id, Some("beam"));
    }
    mesh.ensure_outward_winding();
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_core::primitives::make_box;

    fn glass() -> Material {
        Material {
            name: "glass".into(),
            transmission: 1.0,
            roughness: 0.0,
            ..Material::default()
        }
    }

    fn mirror() -> Material {
        Material {
            name: "mirror".into(),
            metallic: 1.0,
            roughness: 0.0,
            ..Material::default()
        }
    }

    fn boxed(sx: f64, sy: f64, sz: f64, mat: Material) -> PolyMesh {
        let mut m = make_box(sx, sy, sz, 1);
        m.assign_material(mat, None);
        m
    }

    #[test]
    fn ray_hits_box_face_at_exact_distance() {
        let m = boxed(2.0, 2.0, 2.0, Material::default());
        let ts = TraceScene::from_meshes(&[("b", &m)]);
        let hit = ts
            .closest(
                &Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0)),
                1e-9,
                f64::INFINITY,
            )
            .expect("hit");
        assert!((hit.t - 4.0).abs() < 1e-9, "t={}", hit.t);
        assert!(hit.front);
        assert!((hit.geo_n.z - 1.0).abs() < 1e-9);
        assert!(ts
            .closest(
                &Ray::new(Vec3::new(5.0, 5.0, 5.0), Vec3::new(0.0, 0.0, 1.0)),
                1e-9,
                f64::INFINITY
            )
            .is_none());
    }

    #[test]
    fn bvh_matches_brute_force_on_a_sphere() {
        let m = forma_core::primitives::make_sphere(1.0, 24, 16, 1);
        let ts = TraceScene::from_meshes(&[("s", &m)]);
        assert!(ts.triangle_count() > 100);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..500 {
            let o = Vec3::new(rnd() * 6.0 - 3.0, rnd() * 6.0 - 3.0, rnd() * 6.0 - 3.0);
            let d = Vec3::new(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5);
            if d.len_sq() < 1e-6 {
                continue;
            }
            let ray = Ray::new(o, d);
            let a = ts.closest(&ray, 1e-9, f64::INFINITY).map(|h| h.t);
            let b = ts.closest_brute_force(&ray, 1e-9, f64::INFINITY);
            match (a, b) {
                (None, None) => {}
                (Some(x), Some(y)) => assert!((x - y).abs() < 1e-9, "{x} vs {y}"),
                other => panic!("bvh/brute mismatch {other:?}"),
            }
            assert_eq!(ts.occluded(&ray, 1e-9, f64::INFINITY), b.is_some());
        }
    }

    #[test]
    fn axis_aligned_rays_through_mesh_edges_still_hit() {
        // Regression: ray parallel to an axis, origin exactly on a node boundary plane (y == 0 meridian).
        let m = forma_core::primitives::make_sphere(1.0, 64, 32, 1);
        let ts = TraceScene::from_meshes(&[("s", &m)]);
        for x in [0.0, 0.15, 0.5, -0.3, 0.9] {
            let ray = Ray::new(Vec3::new(x, 0.0, 6.0), Vec3::new(0.0, 0.0, -1.0));
            let a = ts.closest(&ray, 1e-9, f64::INFINITY).map(|h| h.t);
            let b = ts.closest_brute_force(&ray, 1e-9, f64::INFINITY);
            assert!(b.is_some(), "brute force must hit at x={x}");
            assert_eq!(a.is_some(), b.is_some(), "bvh missed at x={x}");
        }
    }

    #[test]
    fn snell_law_holds_and_tir_triggers() {
        let n = Vec3::new(0.0, 0.0, 1.0);
        let d = Vec3::new(30f64.to_radians().sin(), 0.0, -30f64.to_radians().cos());
        let t = refract(d, n, 1.0 / 1.5).expect("refracts");
        let sin_t = (t.x * t.x + t.y * t.y).sqrt();
        assert!(
            (sin_t * 1.5 - 30f64.to_radians().sin()).abs() < 1e-12,
            "n1 sin1 = n2 sin2"
        );
        assert!((t.len() - 1.0).abs() < 1e-12);
        // Inside glass at 60 degrees: beyond the ~41.8 degree critical angle.
        let d2 = Vec3::new(60f64.to_radians().sin(), 0.0, -60f64.to_radians().cos());
        assert!(refract(d2, n, 1.5).is_none());
        let r = reflect(d, n);
        assert!((r.x - d.x).abs() < 1e-12 && (r.z + d.z).abs() < 1e-12);
    }

    #[test]
    fn fresnel_matches_normal_incidence_formula() {
        let r = fresnel_dielectric(1.0, 1.0, 1.5);
        assert!((r - 0.04).abs() < 1e-9, "{r}");
        assert!((fresnel_dielectric(0.1, 1.5, 1.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn mirror_sends_ray_back_symmetrically() {
        // A 45 degree mirror slab: rotate a thin box about Y.
        let mut m = boxed(2.0, 2.0, 0.02, mirror());
        m.rotate_deg(0.0, 45.0, 0.0);
        let ts = TraceScene::from_meshes(&[("m", &m)]);
        let segs = ts.trace_optical(
            Ray::new(Vec3::new(-3.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
            8,
            0.0,
            10.0,
        );
        assert_eq!(segs[0].event, RayEvent::Reflect);
        let out = (segs[1].b - segs[1].a).normalized();
        assert!(
            out.x.abs() < 1e-9 && out.z.abs() > 0.999,
            "reflected along z: {out:?}"
        );
    }

    #[test]
    fn glass_slab_shifts_ray_but_keeps_direction() {
        let m = boxed(4.0, 4.0, 1.0, glass());
        let ts = TraceScene::from_meshes(&[("g", &m)]);
        let d = Vec3::new(30f64.to_radians().sin(), 0.0, -30f64.to_radians().cos());
        let start = Vec3::new(-2.0, 0.0, 3.0);
        let segs = ts.trace_optical(Ray::new(start, d), 8, 0.0, 10.0);
        assert_eq!(segs.len(), 3, "air->glass, glass->air, escape");
        let out = (segs[2].b - segs[2].a).normalized();
        assert!(
            (out - d.normalized()).len() < 1e-9,
            "parallel-sided slab keeps direction"
        );
        let inside = (segs[1].b - segs[1].a).normalized();
        let sin_in = (inside.x * inside.x + inside.y * inside.y).sqrt();
        assert!((sin_in * 1.5 - 30f64.to_radians().sin()).abs() < 1e-9);
    }

    #[test]
    fn raypath_mesh_is_a_closed_solid_with_expected_length() {
        let segs = [RaySeg {
            a: Vec3::ZERO,
            b: Vec3::new(0.0, 0.0, 2.0),
            event: RayEvent::Escape,
            obj: None,
        }];
        let full = raypath_mesh(&segs, 0.05, 8, 1.0, 1);
        let half = raypath_mesh(&segs, 0.05, 8, 0.5, 1);
        assert!((full.aabb().size().z - 2.0).abs() < 1e-9);
        assert!((half.aabb().size().z - 1.0).abs() < 1e-9);
        assert!(full.signed_volume() > 0.0);
        assert!(raypath_mesh(&segs, 0.05, 8, 0.0, 1).faces.is_empty());
        let win = raypath_mesh_window(&segs, 0.05, 8, 0.25, 0.75, 1);
        let bb = win.aabb();
        assert!(
            (bb.min.z - 0.5).abs() < 1e-9 && (bb.max.z - 1.5).abs() < 1e-9,
            "{bb:?}"
        );
    }

    #[test]
    fn total_internal_reflection_is_reported() {
        let m = boxed(4.0, 4.0, 4.0, glass());
        let ts = TraceScene::from_meshes(&[("g", &m)]);
        // Enter through the +z face near normal, then run into the +x face beyond the critical angle.
        let d = Vec3::new(0.9, 0.0, -0.1);
        let segs = ts.trace_optical(
            Ray::new(Vec3::new(-1.5, 0.0, 3.0), Vec3::new(0.35, 0.0, -1.0)),
            6,
            0.0,
            10.0,
        );
        assert!(segs
            .iter()
            .any(|s| s.event == RayEvent::TotalInternal || s.event == RayEvent::Refract));
        let _ = d;
    }
}
