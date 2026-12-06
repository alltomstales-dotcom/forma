//! Script front-end: evaluates a Forma-Pipe script and handles the trace-only statements.
//!
//! Core Forma knows nothing about lights or rays. `forma-trace` splits the script into statements,
//! hands ordinary statements to [`forma_lang::eval_script`] in order, and handles these itself:
//!
//! ```text
//! light(kind="point"|"sphere"|"sun", at=(x,y,z), dir=(x,y,z), color=(r,g,b), power=P, radius=R)
//! camera(at=(x,y,z), look=(x,y,z), fov=F, up=(x,y,z), aperture=A, focus=D)
//! sky(top=(r,g,b), bottom=(r,g,b), power=P, bg=B)
//! name = raycast((x,y,z), (dx,dy,dz))            # scalar: hit distance, -1 on miss
//! name = raypath((x,y,z), (dx,dy,dz), r=, reveal=, start=, ior_shift=, events=, sides=, length=) [| mat(...) ...]
//! ```
//!
//! `raypath` traces the light's path through the mirrors and glass declared *above* it and adds a
//! thin tube part along that path (e.g. a glowing beam). Arguments may be numbers, script variables
//! or expressions; tuples are evaluated component by component.

use crate::lighting::{Camera, Light, Sky};
use crate::raycast::{raypath_mesh_window, Ray, TraceScene};
use forma_core::math::Vec3;
use forma_core::Scene;
use forma_lang::{eval_script, Dialect};

/// Lights, camera and sky declared by a script, plus notes from `raycast`/`raypath`.
#[derive(Debug, Clone, Default)]
pub struct TraceSetup {
    pub lights: Vec<Light>,
    pub camera: Option<Camera>,
    pub sky: Option<Sky>,
    pub notes: Vec<String>,
}

/// Evaluate `src` into `scene`, returning the trace-only declarations.
pub fn eval_trace_script(scene: &mut Scene, src: &str) -> Result<TraceSetup, String> {
    let mut setup = TraceSetup::default();
    let mut pending = String::new();
    for (line_no, stmt) in split_statements(src) {
        match classify(&stmt) {
            Stmt::Forma => {
                pending.push_str(&stmt);
                pending.push('\n');
            }
            other => {
                flush(scene, &mut pending)?;
                handle(scene, &mut setup, other).map_err(|e| format!("line {line_no}: {e}"))?;
            }
        }
    }
    flush(scene, &mut pending)?;
    Ok(setup)
}

fn flush(scene: &mut Scene, pending: &mut String) -> Result<(), String> {
    if !pending.trim().is_empty() {
        eval_script(scene, Dialect::Pipe, pending)?;
    }
    pending.clear();
    Ok(())
}

#[derive(Debug, PartialEq)]
enum Stmt {
    Forma,
    Light(String),
    Camera(String),
    Sky(String),
    Raycast {
        name: Option<String>,
        args: String,
    },
    Raypath {
        name: String,
        args: String,
        tail: String,
    },
}

/// Split into top-level statements: a new statement starts on a line at bracket depth 0 that does
/// not continue a pipe (`| ...`). Comments (`#`) are kept inside the statement text. Returns the
/// 1-based line where each statement starts.
fn split_statements(src: &str) -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = Vec::new();
    let mut depth: i32 = 0;
    for (i, line) in src.lines().enumerate() {
        let t = line.trim_start();
        let continues = depth > 0 || t.starts_with('|');
        if continues && !out.is_empty() {
            let last = out.last_mut().map(|s| &mut s.1);
            if let Some(s) = last {
                s.push('\n');
                s.push_str(line);
            }
        } else {
            out.push((i + 1, line.to_string()));
        }
        depth += bracket_delta(line);
        if depth < 0 {
            depth = 0;
        }
    }
    out.retain(|(_, s)| !s.trim().is_empty());
    out
}

fn bracket_delta(line: &str) -> i32 {
    let mut d = 0;
    let mut in_str = false;
    for c in line.chars() {
        match c {
            '"' => in_str = !in_str,
            '#' if !in_str => break,
            '(' | '[' | '{' if !in_str => d += 1,
            ')' | ']' | '}' if !in_str => d -= 1,
            _ => {}
        }
    }
    d
}

fn classify(stmt: &str) -> Stmt {
    let t = stmt.trim();
    for (kw, mk) in [("light", 0), ("camera", 1), ("sky", 2), ("raycast", 3)] {
        if let Some(args) = call_args(t, kw) {
            if !args.1.trim().is_empty() && !args.1.trim_start().starts_with('#') {
                continue;
            }
            return match mk {
                0 => Stmt::Light(args.0),
                1 => Stmt::Camera(args.0),
                2 => Stmt::Sky(args.0),
                _ => Stmt::Raycast {
                    name: None,
                    args: args.0,
                },
            };
        }
    }
    if let Some((lhs, rhs)) = t.split_once('=') {
        let name = lhs.trim();
        let is_ident = !name.is_empty()
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            && !name.starts_with(|c: char| c.is_ascii_digit());
        if is_ident && !rhs.starts_with('=') {
            let rhs = rhs.trim();
            if let Some((args, tail)) = call_args(rhs, "raypath") {
                return Stmt::Raypath {
                    name: name.to_string(),
                    args,
                    tail: tail.trim().to_string(),
                };
            }
            if let Some((args, tail)) = call_args(rhs, "raycast") {
                if tail.trim().is_empty() {
                    return Stmt::Raycast {
                        name: Some(name.to_string()),
                        args,
                    };
                }
            }
        }
    }
    Stmt::Forma
}

/// If `s` starts with `kw(`, return the text inside the matching parentheses and what follows.
fn call_args(s: &str, kw: &str) -> Option<(String, String)> {
    let rest = s.strip_prefix(kw)?.trim_start();
    let inner = rest.strip_prefix('(')?;
    let mut depth = 1;
    let mut in_str = false;
    for (i, c) in inner.char_indices() {
        match c {
            '"' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return Some((inner[..i].to_string(), inner[i + 1..].to_string()));
                }
            }
            _ => {}
        }
    }
    None
}

/// Split call arguments at top-level commas into (keyword, value) pairs.
fn split_args(s: &str) -> Vec<(Option<String>, String)> {
    let mut parts = Vec::new();
    let mut depth = 0;
    let mut in_str = false;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '"' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => depth -= 1,
            ',' if !in_str && depth == 0 => {
                parts.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    if !cur.trim().is_empty() {
        parts.push(cur);
    }
    parts
        .into_iter()
        .map(|p| {
            let p = p.trim().to_string();
            match p.split_once('=') {
                Some((k, v))
                    if !k.trim().is_empty()
                        && k.trim()
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '_')
                        && !v.starts_with('=') =>
                {
                    (Some(k.trim().to_string()), v.trim().to_string())
                }
                _ => (None, p),
            }
        })
        .collect()
}

struct Args<'s> {
    pos: Vec<String>,
    kw: Vec<(String, String)>,
    scene: &'s mut Scene,
    call: &'static str,
}

impl<'s> Args<'s> {
    fn new(
        scene: &'s mut Scene,
        call: &'static str,
        text: &str,
        allowed: &[&str],
    ) -> Result<Self, String> {
        let mut pos = Vec::new();
        let mut kw = Vec::new();
        for (k, v) in split_args(text) {
            match k {
                Some(k) => {
                    if !allowed.contains(&k.as_str()) {
                        return Err(format!(
                            "{call}(): unknown argument '{k}' (allowed: {})",
                            allowed.join(", ")
                        ));
                    }
                    kw.push((k, v));
                }
                None => pos.push(v),
            }
        }
        Ok(Self {
            pos,
            kw,
            scene,
            call,
        })
    }

    fn raw(&self, idx: Option<usize>, names: &[&str]) -> Option<String> {
        for n in names {
            if let Some((_, v)) = self.kw.iter().find(|(k, _)| k == n) {
                return Some(v.clone());
            }
        }
        idx.and_then(|i| self.pos.get(i).cloned())
    }

    fn num(
        &mut self,
        idx: Option<usize>,
        names: &[&str],
        default: Option<f64>,
    ) -> Result<f64, String> {
        match self.raw(idx, names) {
            Some(v) => {
                eval_num(self.scene, &v).map_err(|e| format!("{}(): {}: {e}", self.call, names[0]))
            }
            None => default.ok_or(format!("{}(): missing {}", self.call, names[0])),
        }
    }

    fn vec3(&mut self, idx: Option<usize>, names: &[&str]) -> Result<Option<Vec3>, String> {
        let Some(v) = self.raw(idx, names) else {
            return Ok(None);
        };
        let c = eval_tuple(self.scene, &v)
            .map_err(|e| format!("{}(): {}: {e}", self.call, names[0]))?;
        if c.len() != 3 {
            return Err(format!("{}(): {} needs 3 numbers", self.call, names[0]));
        }
        let p = Vec3::new(c[0], c[1], c[2]);
        if !p.is_finite() {
            return Err(format!("{}(): {} must be finite", self.call, names[0]));
        }
        Ok(Some(p))
    }

    fn rgb(&mut self, names: &[&str]) -> Result<Option<[f32; 3]>, String> {
        let Some(v) = self.raw(None, names) else {
            return Ok(None);
        };
        let c = eval_tuple(self.scene, &v)
            .map_err(|e| format!("{}(): {}: {e}", self.call, names[0]))?;
        if c.len() < 3 || c.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(format!(
                "{}(): {} needs 3 non-negative numbers",
                self.call, names[0]
            ));
        }
        Ok(Some([c[0] as f32, c[1] as f32, c[2] as f32]))
    }

    fn string(&self, names: &[&str]) -> Option<String> {
        self.raw(None, names)
            .map(|v| v.trim().trim_matches('"').to_string())
    }
}

fn eval_num(scene: &mut Scene, expr: &str) -> Result<f64, String> {
    let e = expr.trim();
    if let Ok(v) = e.parse::<f64>() {
        return Ok(v);
    }
    if e.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        if let Some(v) = scene.get_scalar(e) {
            return Ok(v);
        }
    }
    // Scalars whose names start with `_` are not stored on the scene, so use a plain name.
    const TMP: &str = "forma_trace_tmp";
    eval_script(scene, Dialect::Pipe, &format!("{TMP} = ({e})"))?;
    scene
        .get_scalar(TMP)
        .ok_or_else(|| format!("'{e}' is not a number"))
}

fn eval_tuple(scene: &mut Scene, expr: &str) -> Result<Vec<f64>, String> {
    let e = expr.trim();
    let inner = e
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .or_else(|| e.strip_prefix('[').and_then(|s| s.strip_suffix(']')))
        .ok_or_else(|| format!("expected a tuple like (x, y, z), got '{e}'"))?;
    split_args(inner)
        .into_iter()
        .map(|(_, v)| eval_num(scene, &v))
        .collect()
}

fn handle(scene: &mut Scene, setup: &mut TraceSetup, stmt: Stmt) -> Result<(), String> {
    match stmt {
        Stmt::Forma => Ok(()),
        Stmt::Light(text) => {
            let mut a = Args::new(
                scene,
                "light",
                &text,
                &["kind", "at", "pos", "dir", "color", "power", "radius"],
            )?;
            let kind = a
                .string(&["kind"])
                .unwrap_or_else(|| "point".into())
                .to_ascii_lowercase();
            let color = a.rgb(&["color"])?.unwrap_or([1.0, 1.0, 1.0]);
            let power = a.num(None, &["power"], Some(1.0))?;
            if !power.is_finite() || power < 0.0 {
                return Err("light(): power must be a finite number >= 0".into());
            }
            let at = a.vec3(None, &["at", "pos"])?;
            let light = match kind.as_str() {
                "point" => Light::point(
                    at.ok_or("light(): point light needs at=(x, y, z)")?,
                    color,
                    power,
                ),
                "sphere" | "area" => {
                    let radius = a.num(None, &["radius"], Some(0.1))?;
                    if !radius.is_finite() || radius <= 0.0 {
                        return Err("light(): radius must be > 0".into());
                    }
                    Light::sphere(
                        at.ok_or("light(): sphere light needs at=(x, y, z)")?,
                        color,
                        power,
                        radius,
                    )
                }
                "sun" | "distant" => {
                    let d = a.vec3(None, &["dir"])?.ok_or(
                        "light(): sun light needs dir=(x, y, z) (direction the light travels)",
                    )?;
                    if d.len_sq() < 1e-18 {
                        return Err("light(): dir must be non-zero".into());
                    }
                    Light::sun(d, color, power)
                }
                other => {
                    return Err(format!(
                        "light(): unknown kind '{other}' (point, sphere, sun)"
                    ))
                }
            };
            setup.lights.push(light);
            Ok(())
        }
        Stmt::Camera(text) => {
            let mut a = Args::new(
                scene,
                "camera",
                &text,
                &[
                    "at", "eye", "look", "target", "up", "fov", "aperture", "focus",
                ],
            )?;
            let eye = a
                .vec3(None, &["at", "eye"])?
                .ok_or("camera(): missing at=(x, y, z)")?;
            let target = a.vec3(None, &["look", "target"])?.unwrap_or(Vec3::ZERO);
            if (target - eye).len_sq() < 1e-18 {
                return Err("camera(): look target must differ from camera position".into());
            }
            let fov = a.num(None, &["fov"], Some(40.0))?;
            if !(1.0..=170.0).contains(&fov) {
                return Err("camera(): fov must be within 1..=170 degrees".into());
            }
            let mut cam = Camera::look_at(eye, target, fov);
            if let Some(u) = a.vec3(None, &["up"])? {
                cam.up = u;
            }
            cam.aperture = a.num(None, &["aperture"], Some(0.0))?.max(0.0);
            cam.focus = a.num(None, &["focus"], Some(0.0))?.max(0.0);
            setup.camera = Some(cam);
            Ok(())
        }
        Stmt::Sky(text) => {
            let mut a = Args::new(scene, "sky", &text, &["top", "bottom", "power", "bg"])?;
            let mut sky = Sky::default();
            if let Some(c) = a.rgb(&["top"])? {
                sky.top = c;
            }
            if let Some(c) = a.rgb(&["bottom"])? {
                sky.bottom = c;
            }
            sky.power = a.num(None, &["power"], Some(1.0))?.max(0.0);
            sky.bg = a.num(None, &["bg"], Some(1.0))?.max(0.0);
            setup.sky = Some(sky);
            Ok(())
        }
        Stmt::Raycast { name, args } => {
            let mut a = Args::new(scene, "raycast", &args, &["origin", "o", "dir", "d"])?;
            let origin = a
                .vec3(Some(0), &["origin", "o"])?
                .ok_or("raycast(): missing origin (x, y, z)")?;
            let dir = a
                .vec3(Some(1), &["dir", "d"])?
                .ok_or("raycast(): missing dir (x, y, z)")?;
            if dir.len_sq() < 1e-18 {
                return Err("raycast(): dir must be non-zero".into());
            }
            drop(a);
            let ts = TraceScene::from_scene_optical(scene);
            let t = match ts.closest(&Ray::new(origin, dir), ts.epsilon(), f64::INFINITY) {
                Some(h) => {
                    let part = ts.obj_names.get(h.obj as usize).map_or("?", String::as_str);
                    setup.notes.push(format!(
                        "raycast: HIT {part} t={:.4} p=({:.4},{:.4},{:.4}) n=({:.3},{:.3},{:.3})",
                        h.t, h.point.x, h.point.y, h.point.z, h.geo_n.x, h.geo_n.y, h.geo_n.z
                    ));
                    h.t
                }
                None => {
                    setup.notes.push("raycast: MISS".into());
                    -1.0
                }
            };
            if let Some(n) = name {
                scene.set_scalar(n, t);
            }
            Ok(())
        }
        Stmt::Raypath { name, args, tail } => {
            let allowed = [
                "origin",
                "o",
                "dir",
                "d",
                "r",
                "radius",
                "reveal",
                "start",
                "ior_shift",
                "events",
                "sides",
                "length",
            ];
            let mut a = Args::new(scene, "raypath", &args, &allowed)?;
            let origin = a
                .vec3(Some(0), &["origin", "o"])?
                .ok_or("raypath(): missing origin (x, y, z)")?;
            let dir = a
                .vec3(Some(1), &["dir", "d"])?
                .ok_or("raypath(): missing dir (x, y, z)")?;
            if dir.len_sq() < 1e-18 {
                return Err("raypath(): dir must be non-zero".into());
            }
            let radius = a.num(None, &["r", "radius"], Some(0.01))?;
            if !radius.is_finite() || radius <= 0.0 {
                return Err("raypath(): r must be > 0".into());
            }
            let reveal = a.num(None, &["reveal"], Some(1.0))?;
            let start = a.num(None, &["start"], Some(0.0))?;
            let shift = a.num(None, &["ior_shift"], Some(0.0))?;
            let events = a.num(None, &["events"], Some(16.0))?.clamp(1.0, 64.0) as usize;
            let sides = a.num(None, &["sides"], Some(8.0))?.clamp(3.0, 32.0) as usize;
            let length = match a.raw(None, &["length"]) {
                Some(_) => Some(a.num(None, &["length"], None)?),
                None => None,
            };
            drop(a);
            let ts = TraceScene::from_scene_optical(scene);
            let length = length.unwrap_or_else(|| ts.diagonal().max(1.0));
            let segs = ts.trace_optical(Ray::new(origin, dir), events, shift, length);
            let op_id = scene.next_op();
            let mesh = raypath_mesh_window(&segs, radius, sides, start, reveal, op_id);
            if mesh.faces.is_empty() {
                return Ok(()); // nothing revealed yet: no part
            }
            scene
                .set_part(name.clone(), mesh)
                .map_err(|e| format!("raypath(): {e}"))?;
            setup.notes.push(format!(
                "raypath {name}: {} segments, last event {:?}",
                segs.len(),
                segs.last().map(|s| s.event)
            ));
            if !tail.is_empty() {
                let tail = tail.strip_prefix('|').unwrap_or(&tail).trim();
                eval_script(scene, Dialect::Pipe, &format!("{name} = {name} | {tail}"))?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_multiline_statements() {
        let s = "a = box(1, 1, 1)\n  | mat(\"m\", color=(1,\n 0, 0))\nlight(kind=\"point\", at=(0, 0, 3))\n\n# c\nb = sphere(1)";
        let st = split_statements(s);
        assert_eq!(st.len(), 4, "{st:?}");
        assert!(st[0].1.contains("mat(\"m\""));
        assert_eq!(st[1].0, 4);
    }

    #[test]
    fn classifies_trace_statements() {
        assert!(matches!(
            classify("light(kind=\"sun\", dir=(0, 0, -1))"),
            Stmt::Light(_)
        ));
        assert!(matches!(classify("camera(at=(1, 2, 3))"), Stmt::Camera(_)));
        assert!(matches!(classify("lights = box(1, 1, 1)"), Stmt::Forma));
        match classify(
            "beam = raypath((0, 0, 2), (0, 0, -1), r=0.01) | mat(\"b\", emissive=(1, 1, 0))",
        ) {
            Stmt::Raypath { name, args, tail } => {
                assert_eq!(name, "beam");
                assert!(args.contains("r=0.01"));
                assert!(tail.starts_with("| mat"));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            classify("t = raycast((0, 0, 2), (0, 0, -1))"),
            Stmt::Raycast { name: Some(_), .. }
        ));
    }

    #[test]
    fn full_script_with_variables_and_beam_through_glass() {
        let src = "k = 2\n\
            ball = sphere(1, segs=48) | mat(\"glass\", color=(1, 1, 1), transmission=1, ior=1.5, roughness=0)\n\
            light(kind=\"sphere\", at=(0, -3, k * 2), power=40, radius=0.3)\n\
            camera(at=(0, -6, 1), look=(0, 0, 0), fov=35)\n\
            sky(top=(0.3, 0.4, 0.8), bg=0.1)\n\
            hit = raycast((0, 0, 3), (0, 0, -1))\n\
            beam = raypath((0.3, 0, 3), (0, 0, -1), r=0.01, length=8)\n\
              | mat(\"beam\", color=(0, 0, 0), emissive=(1, 0.8, 0.3), emissive_strength=3)\n";
        let mut scene = Scene::new();
        let setup = eval_trace_script(&mut scene, src).expect("script evaluates");
        assert_eq!(setup.lights.len(), 1);
        assert!(
            (setup.lights[0].pos.z - 4.0).abs() < 1e-12,
            "expressions use script variables"
        );
        assert!(setup.camera.is_some() && setup.sky.is_some());
        assert!(
            (scene.get_scalar("hit").unwrap_or(-1.0) - 2.0).abs() < 1e-3,
            "raycast hits the top of the ball"
        );
        assert!(scene.part_names().iter().any(|n| n == "beam"));
        // In through the top of the ball, out through the bottom, then away: at least 3 segments.
        let segs: usize = setup
            .notes
            .iter()
            .find_map(|n| n.strip_prefix("raypath beam: "))
            .and_then(|r| r.split(' ').next())
            .and_then(|n| n.parse().ok())
            .unwrap_or(0);
        assert!(segs >= 3, "{:?}", setup.notes);
    }

    #[test]
    fn rejects_unknown_arguments() {
        let mut scene = Scene::new();
        let err = eval_trace_script(&mut scene, "light(kind=\"point\", at=(0, 0, 1), powr=3)")
            .unwrap_err();
        assert!(err.contains("powr"), "{err}");
    }
}
