//! `forma-trace`: an opt-in CPU path tracer for Forma scenes.
//!
//! Built on [`raycast::TraceScene`]. It renders the scene's `light()`, `camera()` and `sky()`
//! declarations with:
//! - point, sphere (soft shadow) and sun lights, sampled explicitly at every diffuse/glossy hit;
//! - metals and glossy dielectrics (GGX, Schlick Fresnel), diffuse bounce light;
//! - glass: Fresnel-weighted reflection and refraction by Snell's law, with total internal reflection;
//! - emissive materials (glowing beams, labels) plus a bloom pass for glow;
//! - thin-lens depth of field and an ACES tone map.
//!
//! No extra crates, no GPU. Deterministic for a fixed seed and thread count independent.

pub mod lighting;
pub mod raycast;
pub mod script;

use crate::lighting::{Camera, Light, LightKind, Sky};
use crate::raycast::{fresnel_dielectric, reflect, refract, Hit, Ray, TraceScene};
use forma_core::math::Vec3;
use forma_core::Material;
use std::f64::consts::PI;
use std::sync::Mutex;

/// Render quality and look settings.
#[derive(Debug, Clone)]
pub struct Settings {
    pub width: usize,
    pub height: usize,
    pub spp: u32,
    pub max_depth: u32,
    pub seed: u64,
    pub exposure: f64,
    /// Bloom strength (0 disables).
    pub bloom: f64,
    /// Clamp for a single sample's radiance (suppresses fireflies).
    pub clamp: f64,
    pub threads: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            spp: 32,
            max_depth: 8,
            seed: 1,
            exposure: 1.0,
            bloom: 0.0,
            clamp: 30.0,
            threads: 0,
        }
    }
}

/// Linear-light framebuffer, RGB f32.
#[derive(Debug, Clone)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<f32>,
}

/// Small xorshift64* generator (deterministic, no dependencies).
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut r = Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
        for _ in 0..4 {
            r.next_u64();
        }
        r
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn f(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[inline]
fn srgb_to_linear(c: f32) -> f64 {
    let c = f64::from(c).clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lin_rgb(c: [f32; 3]) -> [f64; 3] {
    [
        srgb_to_linear(c[0]),
        srgb_to_linear(c[1]),
        srgb_to_linear(c[2]),
    ]
}

#[inline]
fn lum(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[inline]
fn mul(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

#[inline]
fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn add_to(acc: &mut [f64; 3], a: [f64; 3]) {
    acc[0] += a[0];
    acc[1] += a[1];
    acc[2] += a[2];
}

/// Orthonormal basis around unit `n`.
#[inline]
fn basis(n: Vec3) -> (Vec3, Vec3) {
    let helper = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let t = n.cross(helper).normalized();
    (t, n.cross(t))
}

#[inline]
fn to_world(local: Vec3, n: Vec3) -> Vec3 {
    let (t, b) = basis(n);
    (t * local.x + b * local.y + n * local.z).normalized()
}

fn cosine_sample(rng: &mut Rng) -> Vec3 {
    let r = rng.f().sqrt();
    let phi = 2.0 * PI * rng.f();
    Vec3::new(r * phi.cos(), r * phi.sin(), (1.0 - r * r).max(0.0).sqrt())
}

/// GGX half-vector sample in the local frame (z up) for roughness `alpha`.
fn ggx_half(alpha: f64, rng: &mut Rng) -> Vec3 {
    let u1 = rng.f();
    let phi = 2.0 * PI * rng.f();
    let cos_t = ((1.0 - u1) / (1.0 + (alpha * alpha - 1.0) * u1)).sqrt();
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    Vec3::new(sin_t * phi.cos(), sin_t * phi.sin(), cos_t)
}

#[inline]
fn ggx_d(n_dot_h: f64, alpha: f64) -> f64 {
    let a2 = alpha * alpha;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d).max(1e-18)
}

#[inline]
fn smith_g1(n_dot_v: f64, alpha: f64) -> f64 {
    let a2 = alpha * alpha;
    2.0 * n_dot_v / (n_dot_v + (a2 + (1.0 - a2) * n_dot_v * n_dot_v).sqrt()).max(1e-12)
}

#[inline]
fn schlick(f0: [f64; 3], cos: f64) -> [f64; 3] {
    let k = (1.0 - cos.clamp(0.0, 1.0)).powi(5);
    [
        f0[0] + (1.0 - f0[0]) * k,
        f0[1] + (1.0 - f0[1]) * k,
        f0[2] + (1.0 - f0[2]) * k,
    ]
}

struct Shading {
    albedo: [f64; 3],
    metallic: f64,
    alpha: f64,
    emission: [f64; 3],
    transmission: f64,
    ior: f64,
    opacity: f64,
}

fn shading(m: &Material) -> Shading {
    let rough = f64::from(m.roughness).clamp(0.0, 1.0);
    Shading {
        albedo: lin_rgb([m.color[0], m.color[1], m.color[2]]),
        metallic: f64::from(m.metallic).clamp(0.0, 1.0),
        alpha: (rough * rough).max(1e-4),
        emission: if m.has_emissive() {
            scale(lin_rgb(m.emissive), f64::from(m.emissive_strength))
        } else {
            [0.0; 3]
        },
        transmission: f64::from(m.transmission).clamp(0.0, 1.0),
        ior: f64::from(m.ior).clamp(1.0, 3.0),
        opacity: f64::from(m.color[3]).clamp(0.0, 1.0),
    }
}

/// Everything needed to shade rays.
pub struct World<'a> {
    pub scene: &'a TraceScene,
    pub lights: &'a [Light],
    pub sky: Sky,
    shading: Vec<Shading>,
    eps: f64,
}

impl<'a> World<'a> {
    pub fn new(scene: &'a TraceScene, lights: &'a [Light], sky: Sky) -> Self {
        let shading = scene.materials.iter().map(shading).collect();
        Self {
            scene,
            lights,
            sky,
            shading,
            eps: scene.epsilon() * 8.0,
        }
    }

    /// Light reaching `p` from `light` along a shadow ray, with see-through glass tinting the light.
    fn shadow_visibility(&self, p: Vec3, to: Vec3, max_t: f64) -> [f64; 3] {
        let mut vis = [1.0; 3];
        let mut origin = p;
        let mut remaining = max_t;
        for _ in 0..8 {
            let ray = Ray { o: origin, d: to };
            let Some(h) = self.scene.closest(&ray, self.eps, remaining - self.eps) else {
                return vis;
            };
            let s = &self.shading[h.mat as usize];
            if s.transmission < 0.5 && s.opacity > 0.98 {
                return [0.0; 3];
            }
            // Glass or alpha-blended: dim and tint, keep going straight (no caustics).
            let pass = if s.transmission >= 0.5 {
                0.9 * s.transmission
            } else {
                1.0 - s.opacity
            };
            vis = [
                vis[0] * pass * s.albedo[0].sqrt(),
                vis[1] * pass * s.albedo[1].sqrt(),
                vis[2] * pass * s.albedo[2].sqrt(),
            ];
            if lum(vis) < 1e-4 {
                return [0.0; 3];
            }
            origin = h.point + to * self.eps;
            remaining -= h.t + self.eps;
            if remaining <= self.eps {
                return vis;
            }
        }
        vis
    }

    /// Radiance of the nearest sphere light hit by `ray` before `t_max`, if any. A sphere light of
    /// power `P` and radius `r` has radiance `P / (pi r^2)`, which matches its point-like sampling.
    fn sphere_light_hit(&self, ray: &Ray, t_max: f64) -> Option<[f64; 3]> {
        let mut best: Option<(f64, [f64; 3])> = None;
        for l in self.lights {
            if l.kind != LightKind::Sphere || l.radius <= 0.0 {
                continue;
            }
            let oc = ray.o - l.pos;
            let b = oc.dot(ray.d);
            let c = oc.dot(oc) - l.radius * l.radius;
            let disc = b * b - c;
            if disc < 0.0 {
                continue;
            }
            let sq = disc.sqrt();
            let t = if -b - sq > self.eps { -b - sq } else { -b + sq };
            if t > self.eps && t < t_max && best.is_none_or(|(bt, _)| t < bt) {
                let le = scale(lin_rgb(l.color), l.power / (PI * l.radius * l.radius));
                best = Some((t, le));
            }
        }
        best.map(|(_, le)| le)
    }

    /// Direct light from all explicit lights at a surface point.
    #[expect(
        clippy::too_many_arguments,
        reason = "hot inner-loop helper; bundling the shading inputs into a struct only adds copies"
    )]
    fn direct(
        &self,
        hit: &Hit,
        n: Vec3,
        wo: Vec3,
        s: &Shading,
        f0: [f64; 3],
        diffuse: [f64; 3],
        rng: &mut Rng,
    ) -> [f64; 3] {
        let mut out = [0.0; 3];
        let p = hit.point + n * self.eps;
        for l in self.lights {
            let (wi, dist, radiance) = match l.kind {
                LightKind::Sun => {
                    let wi = -l.dir;
                    (wi, f64::INFINITY, scale(lin_rgb(l.color), l.power))
                }
                LightKind::Point | LightKind::Sphere => {
                    let mut target = l.pos;
                    if l.kind == LightKind::Sphere && l.radius > 0.0 {
                        // Uniform point on the sphere surface facing us (good enough soft shadow).
                        let u = 1.0 - 2.0 * rng.f();
                        let phi = 2.0 * PI * rng.f();
                        let r = (1.0 - u * u).max(0.0).sqrt();
                        target = l.pos + Vec3::new(r * phi.cos(), r * phi.sin(), u) * l.radius;
                    }
                    let d = target - p;
                    let dist = d.len().max(1e-6);
                    (
                        d / dist,
                        dist,
                        scale(lin_rgb(l.color), l.power / (dist * dist)),
                    )
                }
            };
            let cos_i = n.dot(wi);
            if cos_i <= 0.0 {
                continue;
            }
            let vis = self.shadow_visibility(p, wi, dist);
            if vis[0] + vis[1] + vis[2] <= 0.0 {
                continue;
            }
            let h = (wi + wo).normalized();
            let n_dot_h = n.dot(h).max(0.0);
            let n_dot_o = n.dot(wo).max(1e-4);
            let spec = {
                let f = schlick(f0, wo.dot(h).max(0.0));
                let d = ggx_d(n_dot_h, s.alpha);
                let g = smith_g1(cos_i, s.alpha) * smith_g1(n_dot_o, s.alpha);
                scale(f, d * g / (4.0 * cos_i * n_dot_o).max(1e-9))
            };
            let f_total = [
                diffuse[0] / PI + spec[0],
                diffuse[1] / PI + spec[1],
                diffuse[2] / PI + spec[2],
            ];
            add_to(&mut out, mul(mul(f_total, radiance), scale(vis, cos_i)));
        }
        out
    }

    /// Radiance along a camera/secondary ray (unidirectional path tracing with next-event estimation).
    pub fn radiance(&self, mut ray: Ray, max_depth: u32, rng: &mut Rng) -> [f64; 3] {
        let mut l = [0.0; 3];
        let mut thr = [1.0; 3];
        let mut passes = 0;
        let mut depth = 0;
        // True while the path has only been refracted: escaping then sees the (dimmed) backdrop.
        let mut bg_chain = true;
        // True after a bounce that skipped light sampling (glass, mirror-like metal): such a path
        // must be able to hit a sphere light itself, or chrome and glass would never show highlights.
        let mut sees_lights = false;
        while depth < max_depth {
            let hit = self.scene.closest(&ray, self.eps * 0.5, f64::INFINITY);
            if sees_lights {
                let t_max = hit.as_ref().map_or(f64::INFINITY, |h| h.t);
                if let Some(le) = self.sphere_light_hit(&ray, t_max) {
                    add_to(&mut l, mul(thr, le));
                    break;
                }
            }
            let Some(hit) = hit else {
                let sky_l = self.sky.radiance(ray.d);
                add_to(
                    &mut l,
                    mul(
                        thr,
                        if bg_chain {
                            scale(sky_l, self.sky.bg)
                        } else {
                            sky_l
                        },
                    ),
                );
                break;
            };
            let s = &self.shading[hit.mat as usize];
            add_to(&mut l, mul(thr, s.emission));
            // Alpha blending: stochastic pass-through.
            if s.opacity < 0.999 && s.transmission < 0.5 && rng.f() > s.opacity && passes < 16 {
                passes += 1;
                ray = Ray {
                    o: hit.point + ray.d * self.eps,
                    d: ray.d,
                };
                continue;
            }
            depth += 1;
            let wo = -ray.d;
            let n = if hit.front { hit.shade_n } else { -hit.shade_n };
            let geo = if hit.front { hit.geo_n } else { -hit.geo_n };

            if s.transmission >= 0.5 || (s.transmission > 0.0 && rng.f() < s.transmission) {
                sees_lights = true;
                // Dielectric: reflect or refract with Fresnel probability.
                let (n1, n2) = if hit.front {
                    (1.0, s.ior)
                } else {
                    (s.ior, 1.0)
                };
                let mut nn = n;
                if s.alpha > 2e-4 {
                    let hm = to_world(ggx_half(s.alpha, rng), n);
                    if hm.dot(wo) > 0.0 {
                        nn = hm;
                    }
                }
                let cos_i = nn.dot(wo).clamp(0.0, 1.0);
                let f = fresnel_dielectric(cos_i, n1, n2);
                let (dir, entering_tint) = if rng.f() < f {
                    bg_chain = false;
                    (reflect(ray.d, nn), false)
                } else {
                    match refract(ray.d, nn, n1 / n2) {
                        Some(d) => (d, true),
                        None => {
                            bg_chain = false;
                            (reflect(ray.d, nn), false)
                        }
                    }
                };
                let dir = dir.normalized();
                if entering_tint && hit.front {
                    thr = [
                        thr[0] * s.albedo[0].sqrt(),
                        thr[1] * s.albedo[1].sqrt(),
                        thr[2] * s.albedo[2].sqrt(),
                    ];
                }
                let side = if dir.dot(geo) >= 0.0 { geo } else { -geo };
                ray = Ray {
                    o: hit.point + side * self.eps,
                    d: dir,
                };
            } else {
                bg_chain = false;
                let f0 = {
                    let base = scale([1.0; 3], 0.04 * (1.0 - s.metallic));
                    [
                        base[0] + s.albedo[0] * s.metallic,
                        base[1] + s.albedo[1] * s.metallic,
                        base[2] + s.albedo[2] * s.metallic,
                    ]
                };
                let diffuse = scale(s.albedo, 1.0 - s.metallic);
                let sampled_lights = lum(diffuse) > 1e-5 || s.alpha > 0.003;
                if sampled_lights {
                    let d = self.direct(&hit, n, wo, s, f0, diffuse, rng);
                    add_to(&mut l, mul(thr, d));
                }
                sees_lights = !sampled_lights;
                let spec_w = lum(f0).max(0.02);
                let diff_w = lum(diffuse);
                let p_spec = if diff_w < 1e-5 {
                    1.0
                } else {
                    (spec_w / (spec_w + diff_w)).clamp(0.08, 0.92)
                };
                let dir;
                if rng.f() < p_spec {
                    // Glossy / mirror lobe.
                    let wi = if s.alpha <= 2e-4 {
                        reflect(ray.d, n)
                    } else {
                        let hm = to_world(ggx_half(s.alpha, rng), n);
                        reflect(ray.d, hm)
                    }
                    .normalized();
                    let cos_i = n.dot(wi);
                    if cos_i <= 0.0 {
                        break;
                    }
                    let f = schlick(f0, wo.dot(n).max(0.0));
                    let w = if s.alpha <= 2e-4 {
                        f
                    } else {
                        let h = (wi + wo).normalized();
                        let g = smith_g1(cos_i, s.alpha) * smith_g1(n.dot(wo).max(1e-4), s.alpha);
                        let weight =
                            g * wo.dot(h).max(0.0) / (n.dot(wo).max(1e-4) * n.dot(h).max(1e-4));
                        scale(schlick(f0, wo.dot(h).max(0.0)), weight)
                    };
                    thr = mul(thr, scale(w, 1.0 / p_spec));
                    dir = wi;
                } else {
                    dir = to_world(cosine_sample(rng), n);
                    thr = mul(thr, scale(diffuse, 1.0 / (1.0 - p_spec)));
                }
                ray = Ray {
                    o: hit.point + geo * self.eps,
                    d: dir,
                };
            }

            if !thr.iter().all(|v| v.is_finite()) {
                break;
            }
            let m = thr[0].max(thr[1]).max(thr[2]);
            if m <= 1e-5 {
                break;
            }
            if depth > 3 {
                let q = m.clamp(0.1, 0.95);
                if rng.f() > q {
                    break;
                }
                thr = scale(thr, 1.0 / q);
            }
        }
        l
    }
}

/// Render the scene to a linear-light image.
pub fn render(world: &World<'_>, cam: &Camera, st: &Settings) -> Image {
    let (w, h) = (st.width.max(1), st.height.max(1));
    let mut rgb = vec![0f32; w * h * 3];
    let threads = if st.threads == 0 {
        std::thread::available_parallelism().map_or(4, std::num::NonZero::get)
    } else {
        st.threads
    }
    .max(1);
    let aspect = w as f64 / h as f64;
    {
        let rows = Mutex::new(rgb.chunks_mut(w * 3).enumerate());
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| loop {
                    let next = match rows.lock() {
                        Ok(mut it) => it.next(),
                        Err(_) => None,
                    };
                    let Some((y, row)) = next else { break };
                    for x in 0..w {
                        let mut rng = Rng::new(
                            st.seed
                                ^ ((y as u64) << 32)
                                ^ (x as u64).wrapping_mul(0x1000_0000_01B3),
                        );
                        let mut acc = [0.0f64; 3];
                        for _ in 0..st.spp.max(1) {
                            let sx = ((x as f64 + rng.f()) / w as f64) * 2.0 - 1.0;
                            let sy = 1.0 - ((y as f64 + rng.f()) / h as f64) * 2.0;
                            let lens = if cam.aperture > 0.0 {
                                let r = rng.f().sqrt();
                                let a = 2.0 * PI * rng.f();
                                (r * a.cos(), r * a.sin())
                            } else {
                                (0.0, 0.0)
                            };
                            let (o, d) = cam.ray(sx, sy, aspect, lens);
                            let mut c = world.radiance(Ray { o, d }, st.max_depth, &mut rng);
                            if !c.iter().all(|v| v.is_finite()) {
                                continue;
                            }
                            let m = c[0].max(c[1]).max(c[2]);
                            if m > st.clamp {
                                c = scale(c, st.clamp / m);
                            }
                            add_to(&mut acc, c);
                        }
                        let inv = 1.0 / f64::from(st.spp.max(1));
                        for k in 0..3 {
                            row[x * 3 + k] = (acc[k] * inv) as f32;
                        }
                    }
                });
            }
        });
    }
    Image {
        width: w,
        height: h,
        rgb,
    }
}

/// Add a soft glow around bright pixels (separable box blurs at 1/4 resolution).
pub fn apply_bloom(img: &mut Image, strength: f64, exposure: f64) {
    if strength <= 0.0 {
        return;
    }
    let (w, h) = (img.width, img.height);
    let (bw, bh) = ((w / 4).max(1), (h / 4).max(1));
    let mut small = vec![0f32; bw * bh * 3];
    for by in 0..bh {
        for bx in 0..bw {
            for k in 0..3 {
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for dy in 0..4 {
                    for dx in 0..4 {
                        let (x, y) = ((bx * 4 + dx).min(w - 1), (by * 4 + dy).min(h - 1));
                        let v = img.rgb[(y * w + x) * 3 + k] * exposure as f32;
                        sum += (v - 0.8).max(0.0);
                        cnt += 1.0;
                    }
                }
                small[(by * bw + bx) * 3 + k] = sum / cnt;
            }
        }
    }
    let radius = ((bw.max(bh) as f32) * 0.03).max(2.0) as usize;
    for _ in 0..3 {
        small = box_blur(&small, bw, bh, radius, true);
        small = box_blur(&small, bw, bh, radius, false);
    }
    for y in 0..h {
        for x in 0..w {
            let fx = ((x as f32 + 0.5) / 4.0 - 0.5).clamp(0.0, (bw - 1) as f32);
            let fy = ((y as f32 + 0.5) / 4.0 - 0.5).clamp(0.0, (bh - 1) as f32);
            let (x0, y0) = (fx as usize, fy as usize);
            let (x1, y1) = ((x0 + 1).min(bw - 1), (y0 + 1).min(bh - 1));
            let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
            for k in 0..3 {
                let s = |xx: usize, yy: usize| small[(yy * bw + xx) * 3 + k];
                let v = (s(x0, y0) * (1.0 - tx) + s(x1, y0) * tx) * (1.0 - ty)
                    + (s(x0, y1) * (1.0 - tx) + s(x1, y1) * tx) * ty;
                img.rgb[(y * w + x) * 3 + k] += v * strength as f32 / exposure.max(1e-6) as f32;
            }
        }
    }
}

fn box_blur(src: &[f32], w: usize, h: usize, r: usize, horizontal: bool) -> Vec<f32> {
    let mut out = vec![0f32; src.len()];
    let (len, lines) = if horizontal { (w, h) } else { (h, w) };
    for line in 0..lines {
        for i in 0..len {
            for k in 0..3 {
                let mut sum = 0.0f32;
                let lo = i.saturating_sub(r);
                let hi = (i + r).min(len - 1);
                for j in lo..=hi {
                    let idx = if horizontal {
                        (line * w + j) * 3 + k
                    } else {
                        (j * w + line) * 3 + k
                    };
                    sum += src[idx];
                }
                let idx = if horizontal {
                    (line * w + i) * 3 + k
                } else {
                    (i * w + line) * 3 + k
                };
                out[idx] = sum / (hi - lo + 1) as f32;
            }
        }
    }
    out
}

/// ACES filmic tone map, exposure, sRGB gamma to 8-bit RGB.
pub fn tonemap(img: &Image, exposure: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(img.rgb.len());
    for &v in &img.rgb {
        let x = f64::from(v) * exposure;
        let a = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        let a = a.clamp(0.0, 1.0);
        let g = if a <= 0.003_130_8 {
            a * 12.92
        } else {
            1.055 * a.powf(1.0 / 2.4) - 0.055
        };
        out.push((g * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
    }
    out
}

/// Encode a rendered image as PNG bytes.
pub fn to_png(img: &Image, exposure: f64) -> Vec<u8> {
    forma_core::render::encode_png_rgb(img.width as u32, img.height as u32, &tonemap(img, exposure))
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_core::primitives::{make_box, make_sphere};

    fn mat(color: [f32; 3], metallic: f32, roughness: f32, transmission: f32) -> Material {
        Material {
            name: "m".into(),
            color: [color[0], color[1], color[2], 1.0],
            metallic,
            roughness,
            transmission,
            ..Material::default()
        }
    }

    fn uniform_sky(v: f32) -> Sky {
        Sky {
            top: [v, v, v],
            bottom: [v, v, v],
            power: 1.0,
            bg: 1.0,
        }
    }

    fn mean_center(img: &Image, half: usize) -> [f64; 3] {
        let mut acc = [0.0; 3];
        let mut n = 0.0;
        for y in img.height / 2 - half..img.height / 2 + half {
            for x in img.width / 2 - half..img.width / 2 + half {
                for (k, a) in acc.iter_mut().enumerate() {
                    *a += f64::from(img.rgb[(y * img.width + x) * 3 + k]);
                }
                n += 1.0;
            }
        }
        scale(acc, 1.0 / n)
    }

    fn settings(spp: u32) -> Settings {
        Settings {
            width: 32,
            height: 32,
            spp,
            max_depth: 12,
            threads: 2,
            ..Settings::default()
        }
    }

    #[test]
    fn white_furnace_diffuse_sphere_is_invisible_to_energy_conservation() {
        // A white diffuse sphere inside a uniform white sky must never exceed the sky radiance.
        let mut s = make_sphere(1.0, 32, 16, 1);
        s.assign_material(mat([1.0, 1.0, 1.0], 0.0, 1.0, 0.0), None);
        let ts = TraceScene::from_meshes(&[("s", &s)]);
        let world = World::new(&ts, &[], uniform_sky(0.7));
        let cam = Camera::look_at(Vec3::new(0.0, -4.0, 0.0), Vec3::ZERO, 20.0);
        let img = render(&world, &cam, &settings(256));
        let c = mean_center(&img, 4);
        assert!(c[0] <= 0.7 * 1.05, "energy created: {c:?}");
        assert!(
            c[0] >= 0.7 * 0.70,
            "too dark (albedo 1 should pass most light): {c:?}"
        );
    }

    #[test]
    fn mirror_shows_the_sky_behind_the_camera() {
        let mut s = make_sphere(1.0, 48, 24, 1);
        s.assign_material(mat([1.0, 1.0, 1.0], 1.0, 0.0, 0.0), None);
        let ts = TraceScene::from_meshes(&[("s", &s)]);
        // Sky bright only up (+z): the sphere's top reflects it, the equator reflects the dark horizon.
        let sky = Sky {
            top: [1.0, 1.0, 1.0],
            bottom: [0.0, 0.0, 0.0],
            power: 1.0,
            bg: 1.0,
        };
        let world = World::new(&ts, &[], sky);
        let cam = Camera::look_at(Vec3::new(0.0, -4.0, 0.0), Vec3::ZERO, 24.0);
        let img = render(&world, &cam, &settings(8));
        let top = f64::from(img.rgb[(img.height / 2 - 10) * img.width * 3 + (img.width / 2) * 3]);
        let bottom =
            f64::from(img.rgb[(img.height / 2 + 10) * img.width * 3 + (img.width / 2) * 3]);
        assert!(
            top > bottom + 0.05,
            "top {top} should reflect brighter sky than bottom {bottom}"
        );
    }

    #[test]
    fn mirror_reflects_a_sphere_light() {
        // A perfect mirror skips light sampling, so the light must be found by the reflected ray.
        let mut floor = make_box(40.0, 40.0, 0.2, 1);
        floor.translate(Vec3::new(0.0, 0.0, -0.1));
        floor.assign_material(mat([1.0, 1.0, 1.0], 1.0, 0.0, 0.0), None);
        let ts = TraceScene::from_meshes(&[("f", &floor)]);
        let lights = [Light::sphere(
            Vec3::new(0.0, 4.0, 4.0),
            [1.0, 1.0, 1.0],
            50.0,
            0.5,
        )];
        let world = World::new(&ts, &lights, uniform_sky(0.0));
        let mut rng = Rng::new(7);
        // From (0, -4, 4) through the origin, the mirror sends the ray to (0, 4, 4): the light.
        let d = Vec3::new(0.0, 4.0, -4.0).normalized();
        let hit = world.radiance(Ray::new(Vec3::new(0.0, -4.0, 4.0), d), 4, &mut rng);
        let miss = world.radiance(Ray::new(Vec3::new(3.0, -4.0, 4.0), d), 4, &mut rng);
        assert!(hit[0] > 1.0, "highlight {hit:?}");
        assert!(miss[0] < 1e-6, "no highlight off-axis {miss:?}");
    }

    #[test]
    fn point_light_follows_inverse_square() {
        let mut floor = make_box(40.0, 40.0, 0.2, 1);
        floor.translate(Vec3::new(0.0, 0.0, -0.1));
        floor.assign_material(mat([1.0, 1.0, 1.0], 0.0, 1.0, 0.0), None);
        let ts = TraceScene::from_meshes(&[("f", &floor)]);
        let value_at = |h: f64| {
            let lights = [Light::point(Vec3::new(0.0, 0.0, h), [1.0, 1.0, 1.0], 100.0)];
            let world = World::new(&ts, &lights, uniform_sky(0.0));
            let cam = Camera::look_at(Vec3::new(0.0, -0.001, 10.0), Vec3::ZERO, 2.0);
            let st = Settings {
                width: 8,
                height: 8,
                spp: 4,
                max_depth: 1,
                threads: 1,
                ..Settings::default()
            };
            mean_center(&render(&world, &cam, &st), 2)[0]
        };
        let (a, b) = (value_at(2.0), value_at(4.0));
        assert!(
            (a / b - 4.0).abs() < 0.1,
            "irradiance ratio {} should be 4",
            a / b
        );
        // Lambert: albedo / pi * E, E = 100 / h^2 at normal incidence.
        assert!(
            (a - 100.0 / 4.0 / PI).abs() / a < 0.03,
            "{a} vs {}",
            100.0 / 4.0 / PI
        );
    }

    #[test]
    fn glass_sphere_focuses_light_onto_the_floor_behind_it() {
        let mut ball = make_sphere(1.0, 64, 32, 1);
        ball.translate(Vec3::new(0.0, 0.0, 3.0));
        ball.assign_material(mat([1.0, 1.0, 1.0], 0.0, 0.0, 1.0), None);
        let mut floor = make_box(40.0, 40.0, 0.2, 2);
        floor.translate(Vec3::new(0.0, 0.0, -0.1));
        floor.assign_material(mat([1.0, 1.0, 1.0], 0.0, 1.0, 0.0), None);
        let ts = TraceScene::from_meshes(&[("ball", &ball), ("floor", &floor)]);
        // A glass ball is a short-focus lens: rays near the axis converge ~0.75 R behind the back surface.
        let segs = ts.trace_optical(
            Ray::new(Vec3::new(0.15, 0.0, 6.0), Vec3::new(0.0, 0.0, -1.0)),
            8,
            0.0,
            20.0,
        );
        let last = segs.last().expect("segments");
        let end = last.b;
        assert!(
            segs.iter()
                .filter(|s| s.event == crate::raycast::RayEvent::Refract)
                .count()
                == 2,
            "{segs:?} bounds={:?} tris={} ball_bb={:?}",
            ts.bounds,
            ts.triangle_count(),
            ball.aabb()
        );
        assert!(
            end.x < 0.0,
            "paraxial ray crosses the axis after the ball: {end:?}"
        );
    }

    #[test]
    fn same_seed_same_pixels_regardless_of_thread_count() {
        let mut s = make_sphere(1.0, 24, 12, 1);
        s.assign_material(mat([0.8, 0.2, 0.2], 0.0, 0.5, 0.0), None);
        let ts = TraceScene::from_meshes(&[("s", &s)]);
        let lights = [Light::point(
            Vec3::new(2.0, -3.0, 3.0),
            [1.0, 1.0, 1.0],
            40.0,
        )];
        let world = World::new(&ts, &lights, uniform_sky(0.1));
        let cam = Camera::look_at(Vec3::new(0.0, -4.0, 0.0), Vec3::ZERO, 30.0);
        let a = render(
            &world,
            &cam,
            &Settings {
                threads: 1,
                ..settings(4)
            },
        );
        let b = render(
            &world,
            &cam,
            &Settings {
                threads: 3,
                ..settings(4)
            },
        );
        assert_eq!(a.rgb, b.rgb);
    }

    #[test]
    fn tonemap_is_monotonic_and_bounded() {
        let img = Image {
            width: 4,
            height: 1,
            rgb: vec![
                0.0, 0.0, 0.0, 0.2, 0.2, 0.2, 1.0, 1.0, 1.0, 50.0, 50.0, 50.0,
            ],
        };
        let b = tonemap(&img, 1.0);
        assert!(b[0] < b[3] && b[3] < b[6] && b[6] <= b[9] && b[9] == 255);
        assert_eq!(b[0], 0);
    }
}
