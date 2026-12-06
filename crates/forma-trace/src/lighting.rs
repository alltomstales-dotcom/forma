//! Lights, camera and sky declared by a `forma-trace` script.
//!
//! These are plain data used only by the renderer. They never affect geometry, booleans or exports.

use forma_core::math::Vec3;

/// Light source shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightKind {
    /// Infinitesimal point light at `pos`; `power` is radiant intensity (irradiance = power / d^2).
    Point,
    /// Spherical area light of `radius` at `pos` (soft shadows); same `power` meaning as `Point`.
    Sphere,
    /// Distant light travelling along `dir`; `power` is irradiance on a surface facing it.
    Sun,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Light {
    pub kind: LightKind,
    /// Position for `Point` / `Sphere` lights.
    pub pos: Vec3,
    /// Direction the light travels, for `Sun` lights (unit length).
    pub dir: Vec3,
    /// Display sRGB colour `0..=1`, like `mat(color=...)`; converted to linear when rendering.
    pub color: [f32; 3],
    pub power: f64,
    /// Sphere radius for `Sphere` lights.
    pub radius: f64,
}

impl Light {
    pub fn point(pos: Vec3, color: [f32; 3], power: f64) -> Self {
        Self {
            kind: LightKind::Point,
            pos,
            dir: Vec3::new(0.0, 0.0, -1.0),
            color,
            power,
            radius: 0.0,
        }
    }

    pub fn sphere(pos: Vec3, color: [f32; 3], power: f64, radius: f64) -> Self {
        Self {
            kind: LightKind::Sphere,
            pos,
            dir: Vec3::new(0.0, 0.0, -1.0),
            color,
            power,
            radius,
        }
    }

    pub fn sun(dir: Vec3, color: [f32; 3], power: f64) -> Self {
        Self {
            kind: LightKind::Sun,
            pos: Vec3::ZERO,
            dir: dir.normalized(),
            color,
            power,
            radius: 0.0,
        }
    }
}

/// Perspective camera with an optional thin-lens aperture for depth of field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    /// Vertical field of view in degrees.
    pub fov_deg: f64,
    /// Lens aperture radius (0 = pinhole).
    pub aperture: f64,
    /// Focus distance for depth of field (0 = distance to `target`).
    pub focus: f64,
}

impl Camera {
    pub fn look_at(eye: Vec3, target: Vec3, fov_deg: f64) -> Self {
        Self {
            eye,
            target,
            up: Vec3::Z,
            fov_deg,
            aperture: 0.0,
            focus: 0.0,
        }
    }

    /// Primary ray through normalised image coordinates `(sx, sy)` in `[-1, 1]` (x right, y up),
    /// with `aspect = width / height`. `lens` is a uniform disc sample in `[-1, 1]^2` used when `aperture > 0`.
    pub fn ray(&self, sx: f64, sy: f64, aspect: f64, lens: (f64, f64)) -> (Vec3, Vec3) {
        let fwd = (self.target - self.eye).normalized();
        let up_hint = if fwd.cross(self.up).len_sq() > 1e-12 {
            self.up
        } else if fwd.cross(Vec3::Y).len_sq() > 1e-12 {
            // Looking straight along `up` (e.g. a top-down shot): any other axis gives a valid frame.
            Vec3::Y
        } else {
            Vec3::X
        };
        let right = fwd.cross(up_hint).normalized();
        let up = right.cross(fwd);
        let half_h = (self.fov_deg.to_radians() * 0.5).tan();
        let dir = (fwd + right * (sx * half_h * aspect) + up * (sy * half_h)).normalized();
        if self.aperture <= 0.0 {
            return (self.eye, dir);
        }
        let focus = if self.focus > 0.0 {
            self.focus
        } else {
            (self.target - self.eye).len()
        };
        let focal_pt = self.eye + dir * (focus / dir.dot(fwd).max(1e-6));
        let origin = self.eye + right * (lens.0 * self.aperture) + up * (lens.1 * self.aperture);
        (origin, (focal_pt - origin).normalized())
    }
}

/// Vertical gradient environment light (`top` towards +Z, `bottom` towards -Z). Colours are linear RGB radiance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sky {
    pub top: [f32; 3],
    pub bottom: [f32; 3],
    pub power: f64,
    /// Multiplier applied only where the camera sees the sky directly (or through glass). Reflections and
    /// lighting use the full sky, so a dark backdrop can still light chrome and gold.
    pub bg: f64,
}

impl Default for Sky {
    fn default() -> Self {
        Self {
            top: [0.02, 0.02, 0.03],
            bottom: [0.0, 0.0, 0.0],
            power: 1.0,
            bg: 1.0,
        }
    }
}

impl Sky {
    /// Radiance seen along unit direction `d`.
    pub fn radiance(&self, d: Vec3) -> [f64; 3] {
        let t = (d.z * 0.5 + 0.5).clamp(0.0, 1.0);
        let mut out = [0.0; 3];
        for (k, o) in out.iter_mut().enumerate() {
            *o = (f64::from(self.bottom[k]) * (1.0 - t) + f64::from(self.top[k]) * t) * self.power;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_looking_straight_down_still_spans_the_image() {
        let cam = Camera::look_at(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, 40.0);
        let (_, a) = cam.ray(-1.0, -1.0, 1.0, (0.0, 0.0));
        let (_, b) = cam.ray(1.0, 1.0, 1.0, (0.0, 0.0));
        assert!(a.is_finite() && b.is_finite());
        assert!((a - b).len() > 0.1, "corner rays must differ: {a:?} {b:?}");
    }

    #[test]
    fn centre_ray_points_at_target_and_dof_converges_on_focus() {
        let mut cam = Camera::look_at(Vec3::new(0.0, -5.0, 0.0), Vec3::ZERO, 40.0);
        let (o, d) = cam.ray(0.0, 0.0, 1.0, (0.0, 0.0));
        assert!((o - cam.eye).len() < 1e-12 && (d - Vec3::new(0.0, 1.0, 0.0)).len() < 1e-9);
        cam.aperture = 0.2;
        let (o2, d2) = cam.ray(0.3, -0.2, 1.5, (0.7, -0.4));
        let (o3, d3) = cam.ray(0.3, -0.2, 1.5, (-0.5, 0.9));
        // Rays from different lens points meet at the focus plane (distance 5 along the view axis).
        let t2 = 5.0 / d2.dot(Vec3::new(0.0, 1.0, 0.0));
        let t3 = 5.0 / d3.dot(Vec3::new(0.0, 1.0, 0.0));
        let p2 = o2
            + d2 * (t2
                - (o2 - cam.eye).dot(Vec3::new(0.0, 1.0, 0.0)) / d2.dot(Vec3::new(0.0, 1.0, 0.0)));
        let p3 = o3
            + d3 * (t3
                - (o3 - cam.eye).dot(Vec3::new(0.0, 1.0, 0.0)) / d3.dot(Vec3::new(0.0, 1.0, 0.0)));
        assert!((p2 - p3).len() < 1e-6, "{p2:?} {p3:?}");
    }

    #[test]
    fn sky_gradient_runs_bottom_to_top() {
        let sky = Sky {
            top: [1.0, 0.0, 0.0],
            bottom: [0.0, 0.0, 1.0],
            power: 2.0,
            bg: 1.0,
        };
        assert!((sky.radiance(Vec3::Z)[0] - 2.0).abs() < 1e-12);
        assert!((sky.radiance(-Vec3::Z)[2] - 2.0).abs() < 1e-12);
    }
}
