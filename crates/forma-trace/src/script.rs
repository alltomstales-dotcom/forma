//! Script front-end: evaluates a Forma-Pipe script and handles the trace-only statements.
//!
//! Core Forma knows nothing about lights or rays. `forma-trace` finds these statements, evaluates the
//! rest of the script with [`forma_lang::eval_script`] in a single pass, and then handles them itself:
//!
//! ```text
//! light(kind="point"|"sphere"|"sun", at=(x,y,z), dir=(x,y,z), color=(r,g,b), power=P, radius=R)
//! camera(at=(x,y,z), look=(x,y,z), fov=F, up=(x,y,z), aperture=A, focus=D)
//! sky(top=(r,g,b), bottom=(r,g,b), power=P, bg=B)
//! name = raycast((x,y,z), (dx,dy,dz))            # scalar: hit distance, -1 on miss
//! name = raypath((x,y,z), (dx,dy,dz), r=, reveal=, start=, ior_shift=, events=, sides=, length=) [| mat(...) ...]
//! ```
//!
//! `raypath` traces the light's path through the mirrors and glass declared *above* it (every part
//! that is not purely emissive) and adds a thin tube part along that path, e.g. a glowing beam.
//!
//! Arguments may be any scalar Forma expression: numbers, variables (including `_locals`), `def`
//! macros and math. Each argument is evaluated where its statement stands in the script, so a variable
//! reassigned later does not change it. `raycast` results are scalars on the returned scene, but later
//! statements in the same script cannot use them.

use crate::lighting::{Camera, Light, Sky};
use crate::raycast::{raypath_mesh_window, Ray, TraceScene};
use forma_core::math::Vec3;
use forma_core::Scene;
use forma_lang::{eval_script, Dialect};
use std::collections::HashMap;

/// Lights, camera and sky declared by a script, plus notes from `raycast`/`raypath`.
#[derive(Debug, Clone, Default)]
pub struct TraceSetup {
    pub lights: Vec<Light>,
    pub camera: Option<Camera>,
    pub sky: Option<Sky>,
    pub notes: Vec<String>,
}

/// Prefix of the temporary scalars that carry trace-statement arguments through `forma-lang`.
/// No leading `_`: such names are not stored on the scene.
const SLOT: &str = "forma_trace_arg";
/// Prefix of the geometry checkpoints that `raycast`/`raypath` trace against.
const CP: &str = "forma_trace_cp";

/// A forma-lang error on a trace statement's line came from one of its argument expressions: find
/// which one (re-evaluating them one by one on a copy of the scene, only on this error path) and
/// name it, e.g. `line 3: light(): power: unknown identifier 'x'`.
fn label_error(
    err: &str,
    calls: &[(usize, Stmt)],
    slots: &Slots,
    lines: &[String],
    pristine: &Scene,
) -> String {
    let line = err
        .strip_prefix("line ")
        .and_then(|r| r.split(':').next())
        .and_then(|n| n.trim().parse::<usize>().ok());
    let Some((call, (l, st))) =
        line.and_then(|l| calls.iter().enumerate().find(|(_, (cl, _))| *cl == l))
    else {
        return err.to_string();
    };
    let prefix = lines[..l.saturating_sub(1).min(lines.len())].join("\n");
    for (k, expr, label) in &slots.exprs {
        if *k != call {
            continue;
        }
        let probe = format!("{prefix}\n{SLOT}_probe = ({expr})");
        let mut scratch = pristine.clone();
        if let Err(e) = eval_script(&mut scratch, Dialect::Pipe, &probe) {
            let rest = e.split_once(':').map_or(e.as_str(), |(_, r)| r).trim();
            return format!("line {l}: {label}: {rest}");
        }
    }
    let rest = err.split_once(':').map_or(err, |(_, r)| r).trim();
    format!("line {l}: {}(): {rest}", st.call_name())
}

/// Evaluate `src` into `scene`, returning the trace-only declarations.
///
/// The Forma part of the script runs in one `eval_script` call (so `def` macros, `_locals`, groups and
/// line numbers behave exactly as in `forma eval`). Each trace statement is replaced in place by
/// assignments of its non-literal arguments to temporary scalars, which are read back and removed.
pub fn eval_trace_script(scene: &mut Scene, src: &str) -> Result<TraceSetup, String> {
    let mut lines: Vec<String> = src.lines().map(str::to_string).collect();
    let mut calls: Vec<(usize, Stmt)> = Vec::new();
    let mut slots = Slots::default();
    // Geometry checkpoint each raycast/raypath traces against (a new one only after Forma statements).
    let mut cps: Vec<Option<String>> = Vec::new();
    let mut n_cps = 0usize;
    let mut forma_since_cp = true;
    for (line_no, stmt) in split_statements(src) {
        let st = classify(&stmt);
        if st == Stmt::Forma {
            forma_since_cp = true;
            continue;
        }
        let call = calls.len();
        let mut assigns = slots.collect(call, &st);
        if matches!(st, Stmt::Raycast { .. } | Stmt::Raypath { .. }) {
            if forma_since_cp {
                n_cps += 1;
                forma_since_cp = false;
                assigns.push(format!("checkpoint(\"{CP}{n_cps}\")"));
            }
            cps.push(Some(format!("{CP}{n_cps}")));
        } else {
            cps.push(None);
        }
        let first = line_no - 1;
        let span = stmt.lines().count().max(1);
        for line in lines.iter_mut().skip(first).take(span) {
            line.clear();
        }
        if let Some(line) = lines.get_mut(first) {
            *line = assigns.join("; ");
        }
        calls.push((line_no, st));
    }

    let program = lines.join("\n");
    if !program.trim().is_empty() {
        let pristine = scene.clone();
        if let Err(e) = eval_script(scene, Dialect::Pipe, &program) {
            return Err(label_error(&e, &calls, &slots, &lines, &pristine));
        }
    }
    let vals = slots.read_back(scene, &calls)?;

    let mut setup = TraceSetup::default();
    let mut optics: HashMap<String, TraceScene> = HashMap::new();
    let mut tails: Vec<(usize, String)> = Vec::new();
    for (call, (line_no, st)) in calls.into_iter().enumerate() {
        let ctx = Ctx {
            vals: &vals,
            call,
            line: line_no,
        };
        let optics = match cps.get(call).cloned().flatten() {
            Some(tag) => {
                if !optics.contains_key(&tag) {
                    let mut snap = scene.clone();
                    snap.rollback(&tag).map_err(|e| e.to_string())?;
                    optics.insert(tag.clone(), TraceScene::from_scene_optical(&snap));
                }
                optics.get(&tag)
            }
            None => None,
        };
        handle(scene, &mut setup, optics, &mut tails, &ctx, st)
            .map_err(|e| format!("line {line_no}: {e}"))?;
    }
    if !tails.is_empty() {
        // `name = name | mat(...)` for each raypath, at its own line so errors point at it.
        let mut prog = String::new();
        let mut at = 1;
        for (line_no, stmt) in tails {
            while at < line_no {
                prog.push('\n');
                at += 1;
            }
            prog.push_str(&stmt);
        }
        // Same strict exemption as when the beams were added.
        let strict = std::mem::replace(&mut scene.strict_manifold, false);
        let res = eval_script(scene, Dialect::Pipe, &prog);
        scene.strict_manifold = strict;
        res?;
    }
    Ok(setup)
}

/// Non-literal argument expressions of every trace statement, keyed by (statement, expression text).
#[derive(Default)]
struct Slots {
    exprs: Vec<(usize, String, String)>,
}

impl Slots {
    fn name(i: usize) -> String {
        format!("{SLOT}{i}")
    }

    /// Register the statement's scalar expressions; returns the assignments that replace it.
    fn collect(&mut self, call: usize, st: &Stmt) -> Vec<String> {
        let text = match st {
            Stmt::Forma => return Vec::new(),
            Stmt::Light(a) | Stmt::Camera(a) | Stmt::Sky(a) => a,
            Stmt::Raycast { args, .. } | Stmt::Raypath { args, .. } => args,
        };
        let mut out = Vec::new();
        for (k, v) in split_args(&strip_comments(text)) {
            let label = format!(
                "{}(): {}",
                st.call_name(),
                k.as_deref().unwrap_or("argument")
            );
            let v = v.trim();
            if v.starts_with('"') {
                continue;
            }
            let comps: Vec<String> = match tuple_inner(v) {
                Some(inner) => split_args(inner).into_iter().map(|(_, c)| c).collect(),
                None => vec![v.to_string()],
            };
            for c in comps {
                let c = c.trim().to_string();
                if c.is_empty() || c.parse::<f64>().is_ok() {
                    continue;
                }
                if !self.exprs.iter().any(|(k, e, _)| *k == call && *e == c) {
                    out.push(format!("{} = ({c})", Self::name(self.exprs.len())));
                    self.exprs.push((call, c, label.clone()));
                }
            }
        }
        out
    }

    /// Read every slot's value, then remove the slots from the scene again.
    fn read_back(&self, scene: &mut Scene, calls: &[(usize, Stmt)]) -> Result<Vals, String> {
        let mut vals = Vals::default();
        let mut err = None;
        for (i, (call, expr, label)) in self.exprs.iter().enumerate() {
            let name = Self::name(i);
            match scene.get_scalar(&name) {
                Some(v) => {
                    vals.map.insert((*call, expr.clone()), v);
                }
                None => {
                    if scene.part_names().contains(&name) {
                        scene.remove_part(&name).map_err(|e| e.to_string())?;
                    }
                    let line = calls.get(*call).map_or(0, |c| c.0);
                    err.get_or_insert(format!(
                        "line {line}: {label}: '{expr}' is not a finite number"
                    ));
                }
            }
        }
        if !self.exprs.is_empty() {
            let keep: Vec<(String, f64)> = scene
                .scalars()
                .iter()
                .filter(|(k, _)| !k.starts_with(SLOT))
                .map(|(k, v)| (k.clone(), *v))
                .collect();
            scene.clear_scalars();
            for (k, v) in keep {
                scene.set_scalar(k, v);
            }
        }
        match err {
            Some(e) => Err(e),
            None => Ok(vals),
        }
    }
}

#[derive(Default)]
struct Vals {
    map: HashMap<(usize, String), f64>,
}

/// Where a statement's argument values come from.
struct Ctx<'v> {
    vals: &'v Vals,
    call: usize,
    line: usize,
}

impl Ctx<'_> {
    fn num(&self, expr: &str) -> Result<f64, String> {
        let e = expr.trim();
        if let Ok(v) = e.parse::<f64>() {
            return Ok(v);
        }
        self.vals
            .map
            .get(&(self.call, e.to_string()))
            .copied()
            .ok_or_else(|| format!("'{e}' is not a number"))
    }

    fn tuple(&self, expr: &str) -> Result<Vec<f64>, String> {
        let e = expr.trim();
        let inner =
            tuple_inner(e).ok_or_else(|| format!("expected a tuple like (x, y, z), got '{e}'"))?;
        split_args(inner)
            .into_iter()
            .map(|(_, v)| self.num(&v))
            .collect()
    }
}

fn tuple_inner(e: &str) -> Option<&str> {
    e.strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .or_else(|| e.strip_prefix('[').and_then(|s| s.strip_suffix(']')))
}

/// Remove `#` comments (outside strings) from every line of `s`.
fn strip_comments(s: &str) -> String {
    s.lines()
        .map(|line| {
            let mut in_str = false;
            for (i, c) in line.char_indices() {
                match c {
                    '"' => in_str = !in_str,
                    '#' if !in_str => return &line[..i],
                    _ => {}
                }
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n")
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

impl Stmt {
    fn call_name(&self) -> &'static str {
        match self {
            Stmt::Forma => "forma",
            Stmt::Light(_) => "light",
            Stmt::Camera(_) => "camera",
            Stmt::Sky(_) => "sky",
            Stmt::Raycast { .. } => "raycast",
            Stmt::Raypath { .. } => "raypath",
        }
    }
}

/// Split into top-level statements: a new statement starts on a line at bracket depth 0 that does
/// not continue a pipe (`| ...`, possibly after blank or comment lines). Comments (`#`) are kept
/// inside the statement text. Returns the
/// 1-based line where each statement starts.
fn split_statements(src: &str) -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = Vec::new();
    let mut depth: i32 = 0;
    let lines: Vec<&str> = src.lines().collect();
    for (i, line) in lines.iter().copied().enumerate() {
        let t = line.trim_start();
        // Like forma-lang, a pipe may continue past blank and comment-only lines.
        let before_pipe = (t.is_empty() || t.starts_with('#'))
            && lines[i + 1..]
                .iter()
                .map(|l| l.trim_start())
                .find(|l| !l.is_empty() && !l.starts_with('#'))
                .is_some_and(|l| l.starts_with('|'));
        let continues = depth > 0 || t.starts_with('|') || before_pipe;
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
            if !strip_comments(&args.1).trim().is_empty() {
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
                    tail: strip_comments(&tail).trim().to_string(),
                };
            }
            if let Some((args, tail)) = call_args(rhs, "raycast") {
                if strip_comments(&tail).trim().is_empty() {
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

struct Args<'c> {
    pos: Vec<String>,
    kw: Vec<(String, String)>,
    ctx: &'c Ctx<'c>,
    call: &'static str,
}

impl<'c> Args<'c> {
    fn new(
        ctx: &'c Ctx<'c>,
        call: &'static str,
        text: &str,
        allowed: &[&str],
    ) -> Result<Self, String> {
        let mut pos = Vec::new();
        let mut kw = Vec::new();
        for (k, v) in split_args(&strip_comments(text)) {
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
        Ok(Self { pos, kw, ctx, call })
    }

    fn raw(&self, idx: Option<usize>, names: &[&str]) -> Option<String> {
        for n in names {
            if let Some((_, v)) = self.kw.iter().find(|(k, _)| k == n) {
                return Some(v.clone());
            }
        }
        idx.and_then(|i| self.pos.get(i).cloned())
    }

    fn num(&self, idx: Option<usize>, names: &[&str], default: Option<f64>) -> Result<f64, String> {
        match self.raw(idx, names) {
            Some(v) => self
                .ctx
                .num(&v)
                .map_err(|e| format!("{}(): {}: {e}", self.call, names[0])),
            None => default.ok_or(format!("{}(): missing {}", self.call, names[0])),
        }
    }

    fn vec3(&self, idx: Option<usize>, names: &[&str]) -> Result<Option<Vec3>, String> {
        let Some(v) = self.raw(idx, names) else {
            return Ok(None);
        };
        let c = self
            .ctx
            .tuple(&v)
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

    fn rgb(&self, names: &[&str]) -> Result<Option<[f32; 3]>, String> {
        let Some(v) = self.raw(None, names) else {
            return Ok(None);
        };
        let c = self
            .ctx
            .tuple(&v)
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

fn handle(
    scene: &mut Scene,
    setup: &mut TraceSetup,
    optics: Option<&TraceScene>,
    tails: &mut Vec<(usize, String)>,
    ctx: &Ctx<'_>,
    stmt: Stmt,
) -> Result<(), String> {
    match stmt {
        Stmt::Forma => Ok(()),
        Stmt::Light(text) => {
            let a = Args::new(
                ctx,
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
            let a = Args::new(
                ctx,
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
            let a = Args::new(ctx, "sky", &text, &["top", "bottom", "power", "bg"])?;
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
            let a = Args::new(ctx, "raycast", &args, &["origin", "o", "dir", "d"])?;
            let origin = a
                .vec3(Some(0), &["origin", "o"])?
                .ok_or("raycast(): missing origin (x, y, z)")?;
            let dir = a
                .vec3(Some(1), &["dir", "d"])?
                .ok_or("raycast(): missing dir (x, y, z)")?;
            if dir.len_sq() < 1e-18 {
                return Err("raycast(): dir must be non-zero".into());
            }
            let ts = optics.ok_or("raycast(): no geometry snapshot")?;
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
            let a = Args::new(ctx, "raypath", &args, &allowed)?;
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
            // The geometry as it stood at this statement; beams added here never block each other.
            let ts = optics.ok_or("raypath(): no geometry snapshot")?;
            let length = length.unwrap_or_else(|| ts.diagonal().max(1.0));
            let segs = ts.trace_optical(Ray::new(origin, dir), events, shift, length);
            let op_id = scene.next_op();
            let mesh = raypath_mesh_window(&segs, radius, sides, start, reveal, op_id);
            if mesh.faces.is_empty() {
                return Ok(()); // nothing revealed yet: no part
            }
            // Beams are display geometry: tube segments overlap at every bend, so they are exempt
            // from the strict watertight check that the rest of the script runs under.
            let strict = std::mem::replace(&mut scene.strict_manifold, false);
            let added = scene.set_part(name.clone(), mesh);
            scene.strict_manifold = strict;
            added.map_err(|e| format!("raypath(): {e}"))?;
            setup.notes.push(format!(
                "raypath {name}: {} segments, last event {:?}",
                segs.len(),
                segs.last().map(|s| s.event)
            ));
            if !tail.is_empty() {
                let tail = tail.strip_prefix('|').unwrap_or(&tail).trim();
                tails.push((ctx.line, format!("{name} = {name} | {tail}")));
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

    // ---- helpers -------------------------------------------------------------------------------

    fn eval(src: &str) -> (Scene, TraceSetup) {
        let mut scene = Scene::new();
        let setup = eval_trace_script(&mut scene, src)
            .unwrap_or_else(|e| panic!("script failed: {e}\n--- script ---\n{src}"));
        (scene, setup)
    }

    fn eval_err(src: &str) -> String {
        let mut scene = Scene::new();
        match eval_trace_script(&mut scene, src) {
            Ok(_) => panic!("script unexpectedly succeeded:\n{src}"),
            Err(e) => e,
        }
    }

    fn z_range(scene: &Scene, part: &str) -> (f64, f64) {
        let mesh = scene.get_part(part).expect("part exists");
        let zs = mesh.verts.iter().map(|v| v.z);
        (
            zs.clone().fold(f64::INFINITY, f64::min),
            zs.fold(f64::NEG_INFINITY, f64::max),
        )
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn macros_and_locals_survive_trace_statements() {
        let src = "def leg(h) = box(1, 1, h)\n\
                   _p = 3\n\
                   light(kind=\"point\", at=(0, 0, _p * 2))\n\
                   a = leg(_p) | move(_p - 1, 0, 0)\n\
                   camera(at=(0, -5, _p), look=(0, 0, 0))\n\
                   b = leg(1)";
        let (scene, setup) = eval(src);
        assert!(near(setup.lights[0].pos.z, 6.0));
        assert!(near(setup.camera.expect("camera").eye.z, 3.0));
        assert!(near(z_range(&scene, "a").1 - z_range(&scene, "a").0, 3.0));
        assert!(scene.part_names().iter().any(|n| n == "b"));
    }

    #[test]
    fn argument_slots_do_not_leak_into_the_scene() {
        let (scene, _) =
            eval("k = 2\nlight(kind=\"point\", at=(0, 0, k + 1), power=k * 10)\nc = box(1, 1, 1)");
        assert!(
            scene.scalars().keys().all(|k| !k.starts_with(SLOT)),
            "{:?}",
            scene.scalars()
        );
        assert!(scene.part_names().iter().all(|n| !n.starts_with(SLOT)));
        assert_eq!(scene.get_scalar("k"), Some(2.0));
    }

    #[test]
    fn mesh_valued_argument_is_an_error_and_leaves_no_part() {
        let mut scene = Scene::new();
        let e = eval_trace_script(
            &mut scene,
            "ball = sphere(1)\nlight(kind=\"point\", at=(0, 0, 3), power=ball)",
        )
        .unwrap_err();
        assert!(e.contains("light(): power"), "{e}");
        assert!(scene.part_names().iter().all(|n| !n.starts_with(SLOT)));
    }

    #[test]
    fn raypath_beams_are_exempt_from_strict_mode() {
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        let src =
            "m = box(2, 2, 0.1) | mat(\"mirror\", color=(1, 1, 1), metallic=1, roughness=0)\n\
                   beam = raypath((0.2, 0, 2), (0.3, 0, -1), r=0.01, length=6)\n\
                     | mat(\"beam\", color=(0, 0, 0), emissive=(1, 1, 0), emissive_strength=3)";
        eval_trace_script(&mut scene, src).expect("strict scene accepts the bent beam");
        assert!(scene.strict_manifold, "strict mode restored");
        assert!(scene.part_names().iter().any(|n| n == "beam"));
    }

    // ---- statement splitting ---------------------------------------------------------------------

    #[test]
    fn split_ignores_brackets_in_comments_and_strings() {
        let s = "# light( unbalanced (\n\
                 a = box(1, 1, 1) | mat(\"red (ish), #1\", color=(1, 0, 0)) # trailing ((\n\
                 b = sphere(1)  # ) ) )\n\
                 c = box(2, 2, 2)";
        let st = split_statements(s);
        let lines: Vec<usize> = st.iter().map(|(l, _)| *l).collect();
        assert_eq!(lines, vec![1, 2, 3, 4], "{st:?}");
    }

    #[test]
    fn split_keeps_multiline_tuples_and_pipes_together() {
        let s = "k = 1\n\
                 light(kind=\"point\",\n\
                       at=(0,\n\
                           0,\n\
                           3),\n\
                       power=5)\n\
                 a = box(1, 1, 1)\n\
                     | move(1, 0, 0)\n\
                     # a comment inside the pipe\n\
                     | mat(\"m\", color=(1, 0, 0))\n\
                 z = 3";
        let st = split_statements(s);
        let lines: Vec<usize> = st.iter().map(|(l, _)| *l).collect();
        assert_eq!(lines, vec![1, 2, 7, 11], "{st:?}");
    }

    #[test]
    fn split_handles_crlf_blank_lines_and_missing_trailing_newline() {
        let st = split_statements("\r\n\r\na = box(1, 1, 1)\r\n\r\n\r\nb = box(1, 1, 1)");
        let lines: Vec<usize> = st.iter().map(|(l, _)| *l).collect();
        assert_eq!(lines, vec![3, 6], "{st:?}");
        assert!(split_statements("").is_empty());
        assert!(split_statements("\n  \n\t\n").is_empty());
    }

    #[test]
    fn split_tolerates_stray_closing_brackets() {
        let st = split_statements("a = box(1, 1, 1))\nb = box(1, 1, 1)");
        assert_eq!(st.len(), 2, "{st:?}");
    }

    #[test]
    fn split_args_respects_strings_and_nesting() {
        let a = split_args("kind=\"a,b)\", at=(1, 2, 3), [4, 5], r = 2");
        assert_eq!(a.len(), 4, "{a:?}");
        assert_eq!(a[0], (Some("kind".into()), "\"a,b)\"".into()));
        assert_eq!(a[1], (Some("at".into()), "(1, 2, 3)".into()));
        assert_eq!(a[2], (None, "[4, 5]".into()));
        assert_eq!(a[3], (Some("r".into()), "2".into()));
        // `==` is not a keyword assignment; `=` inside a string value stays in the value.
        assert_eq!(split_args("a == b")[0].0, None);
        assert_eq!(
            split_args("kind=\"x=y\"")[0],
            (Some("kind".into()), "\"x=y\"".into())
        );
        assert!(split_args("").is_empty());
    }

    // ---- classification --------------------------------------------------------------------------

    #[test]
    fn keyword_prefixed_names_stay_forma_statements() {
        for stmt in [
            "lights = box(1, 1, 1)",
            "skyline = box(1, 1, 1)",
            "camera_rig = box(1, 1, 1)",
            "light_count = 3",
            "sky = box(1, 1, 1)",
            "light = box(1, 1, 1)",
            "raycasting = box(1, 1, 1)",
            "raypath_a = box(1, 1, 1)",
            "# light(kind=\"point\")",
            "x = 1 == 1",
        ] {
            assert_eq!(classify(stmt), Stmt::Forma, "{stmt}");
        }
        // But a space before the parenthesis is still a call.
        assert!(matches!(classify("light (at=(0, 0, 1))"), Stmt::Light(_)));
        assert!(matches!(
            classify("raypath_a = raypath((0, 0, 1), (0, 0, -1))"),
            Stmt::Raypath { .. }
        ));
    }

    #[test]
    fn parts_named_like_trace_keywords_are_normal_parts() {
        let src = "lights = box(1, 1, 1) | mat(\"m\", color=(1, 0, 0))\n\
                   skyline = sphere(1, segs=16) | move(0, 0, 3)\n\
                   light_count = 2\n\
                   camera_rig = box(1, 1, 1)\n\
                   light(kind=\"point\", at=(0, 0, light_count))\n";
        let (scene, setup) = eval(src);
        let names = scene.part_names();
        for n in ["lights", "skyline", "camera_rig"] {
            assert!(names.iter().any(|p| p == n), "missing {n}: {names:?}");
        }
        assert_eq!(setup.lights.len(), 1, "only the real light() is a light");
        assert!(near(setup.lights[0].pos.z, 2.0));
        assert!(setup.camera.is_none() && setup.sky.is_none());
    }

    // ---- comments, strings, layout ---------------------------------------------------------------

    #[test]
    fn comments_with_parens_and_trace_keywords_do_not_leak() {
        let src = "# light(kind=\"point\", at=(0, 0, 1)) -- not a real light (\n\
                   # camera( sky( raycast( raypath(\n\
                   a = box(1, 1, 1)  # trailing ) paren (\n\
                   light(kind=\"point\", at=(0, 0, 3)) # note: (see below\n\
                   sky(bg=0.5)  # )))\n\
                   camera(at=(0, -5, 2), look=(0, 0, 0)) # \"quoted\n\
                   # the end (";
        let (scene, setup) = eval(src);
        assert_eq!(setup.lights.len(), 1);
        assert!(setup.camera.is_some() && setup.sky.is_some());
        assert!(scene.part_names().iter().any(|n| n == "a"));
    }

    #[test]
    fn strings_with_commas_parens_and_hashes_survive() {
        let src = "a = box(1, 1, 1) | mat(\"red, (ish) #1\", color=(1, 0, 0))\n\
                   light(kind=\"point\", at=(0, 0, 2), color=(1, 1, 1))\n\
                   b = box(1, 1, 1) | move(3, 0, 0) | mat(\"x)y\", color=(0, 1, 0))\n";
        let (scene, setup) = eval(src);
        assert_eq!(setup.lights.len(), 1);
        assert!(scene.part_names().iter().any(|n| n == "b"));
    }

    #[test]
    fn trace_statements_at_start_and_end_of_file() {
        // First line is a trace statement, last line has no trailing newline.
        let src = "light(kind=\"point\", at=(0, 0, 3))\n\
                   a = box(1, 1, 1)\n\
                   t = raycast((0, 0, 5), (0, 0, -1))";
        let (scene, setup) = eval(src);
        assert_eq!(setup.lights.len(), 1);
        assert!(near(scene.get_scalar("t").expect("t set"), 4.5));
        // A script made only of trace statements works too (no Forma statement at all).
        let (scene, setup) = eval("sky(power=2)\ncamera(at=(0, -3, 1))");
        assert!(setup.sky.is_some() && setup.camera.is_some());
        assert!(scene.part_names().is_empty());
        // Empty / blank / comment-only scripts are fine.
        for src in ["", "\n\n", "# nothing here (\n"] {
            let (_, setup) = eval(src);
            assert!(setup.lights.is_empty() && setup.notes.is_empty());
        }
    }

    #[test]
    fn crlf_scripts_evaluate() {
        let src =
            "a = box(1, 1, 1)\r\nlight(kind=\"sun\",\r\n  dir=(0, 0, -1))\r\nb = box(1, 1, 1)\r\n";
        let (scene, setup) = eval(src);
        assert_eq!(setup.lights.len(), 1);
        assert_eq!(scene.part_names().len(), 2);
    }

    #[test]
    fn multiline_trace_statements_evaluate() {
        let src = "box_a = box(1, 1, 1)\n\
                   light(\n\
                     kind=\"sphere\",\n\
                     at=(\n\
                       1,\n\
                       2,\n\
                       3\n\
                     ),\n\
                     radius=0.5\n\
                   )\n\
                   beam = raypath((0, 0, 3),\n\
                                  (0, 0, -1),\n\
                                  r=0.01, length=2)\n\
                     | mat(\"b\", color=(0, 0, 0),\n\
                           emissive=(1, 1, 0))\n";
        let (scene, setup) = eval(src);
        assert_eq!(setup.lights.len(), 1);
        assert!(near(setup.lights[0].radius, 0.5));
        assert!(near(setup.lights[0].pos.z, 3.0));
        assert!(scene.part_names().iter().any(|n| n == "beam"));
    }

    #[test]
    fn forma_statements_run_in_order_around_trace_statements() {
        // `h` is redefined between two raycasts; each must see the value current at its own line.
        let src = "h = 2\n\
                   a = box(2, 2, 2) | move(0, 0, h)\n\
                   t1 = raycast((0, 0, 10), (0, 0, -1))\n\
                   del(\"a\")\n\
                   h = 5\n\
                   b = box(2, 2, 2) | move(0, 0, h)\n\
                   t2 = raycast((0, 0, 10), (0, 0, -1))\n";
        let (scene, _) = eval(src);
        assert!(
            near(scene.get_scalar("t1").expect("t1"), 7.0),
            "box a top at z=3"
        );
        assert!(
            near(scene.get_scalar("t2").expect("t2"), 4.0),
            "box b top at z=6"
        );
    }

    // ---- lights / camera / sky -------------------------------------------------------------------

    #[test]
    fn light_kinds_and_defaults() {
        let (_, setup) = eval(
            "light(at=(1, 2, 3))\n\
             light(kind=\"POINT\", pos=(0, 0, 1), color=(1, 0.5, 0.25), power=7)\n\
             light(kind=\"sphere\", at=(0, 0, 2), radius=0.4, power=3)\n\
             light(kind=\"area\", at=(0, 0, 2))\n\
             light(kind=\"sun\", dir=(0, 0, -4), power=2)\n\
             light(kind=\"distant\", dir=(3, 0, 0))\n",
        );
        use crate::lighting::LightKind::{Point, Sphere, Sun};
        let kinds: Vec<_> = setup.lights.iter().map(|l| l.kind).collect();
        assert_eq!(kinds, vec![Point, Point, Sphere, Sphere, Sun, Sun]);
        assert!(near(setup.lights[0].power, 1.0), "default power is 1");
        assert_eq!(setup.lights[0].color, [1.0, 1.0, 1.0]);
        assert_eq!(setup.lights[1].color, [1.0, 0.5, 0.25]);
        assert!(near(setup.lights[1].pos.z, 1.0), "pos= is an alias of at=");
        assert!(near(setup.lights[2].radius, 0.4));
        assert!(near(setup.lights[3].radius, 0.1), "default sphere radius");
        assert!(near(setup.lights[4].dir.z, -1.0), "sun dir is normalised");
        assert!(near(setup.lights[4].power, 2.0));
        assert!(near(setup.lights[5].dir.x, 1.0));
    }

    #[test]
    fn light_errors_name_the_problem() {
        let cases = [
            ("light(kind=\"point\")", "needs at="),
            ("light(kind=\"sphere\")", "needs at="),
            ("light(kind=\"sun\")", "needs dir="),
            ("light(kind=\"sun\", dir=(0, 0, 0))", "non-zero"),
            (
                "light(kind=\"laser\", at=(0, 0, 1))",
                "unknown kind 'laser'",
            ),
            ("light(at=(0, 0, 1), power=-1)", "power"),
            ("light(kind=\"sphere\", at=(0, 0, 1), radius=0)", "radius"),
            ("light(at=(0, 0))", "3 numbers"),
            ("light(at=(0, 0, 1), color=(1, -1, 0))", "non-negative"),
            ("light(at=(0, 0, 1), color=(1, 1))", "non-negative"),
            ("light(at=0, power=1)", "tuple"),
            ("light(at=(0, 0, 1/0))", "light()"),
            ("light(at=(0, 0, nosuchvar))", "light()"),
        ];
        for (src, want) in cases {
            let e = eval_err(src);
            assert!(e.contains(want), "{src}: {e}");
            assert!(e.starts_with("line 1:"), "{src}: {e}");
        }
    }

    #[test]
    fn camera_fov_range_and_arguments() {
        for bad in ["0.5", "0", "-10", "171", "180", "1/0"] {
            let e = eval_err(&format!("camera(at=(0, -5, 1), fov={bad})"));
            assert!(e.contains("fov"), "fov={bad}: {e}");
        }
        for ok in [1.0, 40.0, 170.0] {
            let (_, setup) = eval(&format!("camera(at=(0, -5, 1), fov={ok})"));
            assert!(setup.camera.is_some(), "fov={ok}");
        }
        // Defaults, aliases, up and lens settings.
        let (_, setup) =
            eval("camera(eye=(0, -5, 1), target=(0, 0, 1), up=(0, 1, 0), aperture=0.1, focus=5)");
        let cam = setup.camera.expect("camera");
        assert!(near(cam.aperture, 0.1) && near(cam.focus, 5.0));
        assert!(near(cam.up.y, 1.0));
        // Negative aperture / focus are clamped to zero rather than rejected.
        let (_, setup) = eval("camera(at=(0, -5, 1), aperture=-1, focus=-2)");
        let cam = setup.camera.expect("camera");
        assert!(near(cam.aperture, 0.0) && near(cam.focus, 0.0));
        // Missing / degenerate placement.
        assert!(eval_err("camera(fov=30)").contains("missing at"));
        assert!(eval_err("camera(at=(1, 2, 3), look=(1, 2, 3))").contains("differ"));
        // `look` defaults to the origin.
        assert!(eval_err("camera(at=(0, 0, 0))").contains("differ"));
    }

    #[test]
    fn sky_arguments() {
        let (_, setup) = eval("sky(top=(0.1, 0.2, 0.3), bottom=(0, 0, 0), power=2, bg=-5)");
        let sky = setup.sky.expect("sky");
        assert_eq!(sky.top, [0.1, 0.2, 0.3]);
        assert!(near(sky.power, 2.0));
        assert!(near(sky.bg, 0.0), "negative bg is clamped");
        let (_, setup) = eval("sky()");
        let sky = setup.sky.expect("sky");
        assert!(near(sky.power, 1.0) && near(sky.bg, 1.0));
        assert!(eval_err("sky(top=(1, 2))").contains("non-negative"));
    }

    #[test]
    fn unknown_keyword_arguments_are_rejected_everywhere() {
        let cases = [
            ("light(at=(0, 0, 1), powr=3)", "light", "powr"),
            ("camera(at=(0, -5, 1), foc=3)", "camera", "foc"),
            ("sky(topp=(1, 1, 1))", "sky", "topp"),
            (
                "t = raycast((0, 0, 1), (0, 0, -1), maxdist=3)",
                "raycast",
                "maxdist",
            ),
            (
                "raycast((0, 0, 1), (0, 0, -1), maxdist=3)",
                "raycast",
                "maxdist",
            ),
            (
                "b = raypath((0, 0, 1), (0, 0, -1), width=3)",
                "raypath",
                "width",
            ),
        ];
        for (src, call, kw) in cases {
            let e = eval_err(src);
            assert!(e.starts_with("line 1:"), "{src}: {e}");
            assert!(
                e.contains(&format!("{call}(): unknown argument '{kw}'")),
                "{src}: {e}"
            );
            assert!(e.contains("allowed:"), "{src}: {e}");
        }
    }

    // ---- error line numbers ----------------------------------------------------------------------

    #[test]
    fn trace_errors_report_the_line_where_the_statement_starts() {
        let src = "# header (\n\
                   \n\
                   a = box(1, 1, 1)\n\
                   b = box(1, 1, 1)\n\
                   \n\
                   light(\n\
                     kind=\"sun\"\n\
                   )\n\
                   sky(power=1)\n";
        let e = eval_err(src);
        assert!(e.starts_with("line 6:") && e.contains("dir"), "{e}");
        // A statement on the very first line.
        assert!(eval_err("camera(fov=30)\n").starts_with("line 1:"));
        // And on the last line without a trailing newline, after many comment lines.
        let e = eval_err("# a\n# b\n# c\n# d\nraycast((0, 0, 0), (0, 0, 0))");
        assert!(e.starts_with("line 5:") && e.contains("non-zero"), "{e}");
        // Errors in raypath too (after a multi-line pipe above).
        let e = eval_err(
            "a = box(1, 1, 1)\n  | move(1, 0, 0)\n  | move(1, 0, 0)\nbeam = raypath((0, 0, 1), (0, 0, -1), r=-1)",
        );
        assert!(
            e.starts_with("line 4:") && e.contains("r must be > 0"),
            "{e}"
        );
    }

    #[test]
    fn forma_errors_keep_original_line_numbers() {
        // The offending statement is on line 7 of the user's file, after trace statements, blank lines
        // and comments that never reach forma-lang.
        let src = "a = box(1, 1, 1)\n\
                   light(kind=\"point\", at=(0, 0, 3))\n\
                   \n\
                   # a comment\n\
                   camera(at=(0, -5, 1))\n\
                   \n\
                   b = box(1, 1, 1) @\n";
        let e = eval_err(src);
        assert!(e.contains("line 7"), "{e}");
    }

    #[test]
    fn forma_errors_after_a_multiline_pipe_keep_line_numbers() {
        let src = "a = box(1, 1, 1)\n\
                     | move(1, 0, 0)\n\
                     | move(1, 0, 0)\n\
                   sky()\n\
                   c = box(1, 1, 1) $\n";
        let e = eval_err(src);
        assert!(e.contains("line 5"), "{e}");
    }

    // ---- raycast ---------------------------------------------------------------------------------

    #[test]
    fn raycast_hit_miss_and_notes() {
        let (scene, setup) = eval(
            "floor = box(4, 4, 1)\n\
             hit = raycast((0, 0, 5), (0, 0, -2))\n\
             miss = raycast(o=(10, 10, 5), d=(0, 0, -1))\n\
             raycast((0, 0, 5), (0, 0, -1))\n",
        );
        // The direction is normalised, so the distance is in scene units.
        assert!(
            near(scene.get_scalar("hit").expect("hit"), 4.5),
            "{:?}",
            scene.scalars()
        );
        assert!(near(scene.get_scalar("miss").expect("miss"), -1.0));
        assert_eq!(setup.notes.len(), 3, "{:?}", setup.notes);
        assert!(
            setup.notes[0].starts_with("raycast: HIT floor"),
            "{:?}",
            setup.notes
        );
        assert!(setup.notes[1].contains("MISS"));
        assert!(
            setup.notes[2].contains("HIT floor"),
            "an unnamed raycast still reports"
        );
    }

    #[test]
    fn raycast_argument_errors() {
        assert!(eval_err("t = raycast((0, 0, 5))").contains("missing dir"));
        assert!(eval_err("t = raycast()").contains("missing origin"));
        assert!(eval_err("t = raycast((0, 0, 5), (0, 0, 0))").contains("non-zero"));
        assert!(eval_err("t = raycast((0, 0, 5), (0, 1))").contains("3 numbers"));
    }

    #[test]
    fn raycast_with_trailing_comment_is_still_a_raycast() {
        let (scene, _) = eval(
            "a = box(2, 2, 2)\n\
             t = raycast((0, 0, 5), (0, 0, -1))  # how far is the roof? (maybe)\n\
             raycast((0, 0, 5), (0, 0, -1)) # ditto\n",
        );
        assert!(near(scene.get_scalar("t").expect("t"), 4.0));
    }

    // ---- raypath ---------------------------------------------------------------------------------

    const BEAM: &str = "beam = raypath((0, 0, 3), (0, 0, -1), r=0.01, length=4";

    #[test]
    fn raypath_reveal_zero_adds_no_part() {
        let (scene, setup) = eval(&format!(
            "{BEAM}, reveal=0) | mat(\"b\", color=(0, 0, 0), emissive=(1, 1, 0))\n"
        ));
        assert!(scene.part_names().is_empty(), "{:?}", scene.part_names());
        assert!(
            setup.notes.is_empty(),
            "no note for an unrevealed beam: {:?}",
            setup.notes
        );
        // Also without a material tail, and via an expression (t * 0).
        let (scene, _) = eval(&format!("t = 3\n{BEAM}, reveal=t * 0)\n"));
        assert!(scene.part_names().is_empty());
    }

    #[test]
    fn raypath_start_and_reveal_window() {
        // Empty scene: one straight segment of `length` = 4 from z=3 down to z=-1.
        let (scene, _) = eval(&format!("{BEAM})\n"));
        let (lo, hi) = z_range(&scene, "beam");
        assert!(near(lo, -1.0) && near(hi, 3.0), "full beam: {lo}..{hi}");

        let (scene, _) = eval(&format!("{BEAM}, reveal=0.5)\n"));
        let (lo, hi) = z_range(&scene, "beam");
        assert!(near(lo, 1.0) && near(hi, 3.0), "first half: {lo}..{hi}");

        let (scene, _) = eval(&format!("{BEAM}, start=0.25, reveal=0.75)\n"));
        let (lo, hi) = z_range(&scene, "beam");
        assert!(near(lo, 0.0) && near(hi, 2.0), "middle half: {lo}..{hi}");

        // Values outside 0..=1 are clamped, so reveal=5 equals the whole beam.
        let (scene, _) = eval(&format!("{BEAM}, start=-3, reveal=5)\n"));
        let (lo, hi) = z_range(&scene, "beam");
        assert!(near(lo, -1.0) && near(hi, 3.0), "clamped: {lo}..{hi}");

        // An empty or inverted window adds no part.
        for w in ["start=0.5, reveal=0.5", "start=0.8, reveal=0.2"] {
            let (scene, _) = eval(&format!("{BEAM}, {w})\n"));
            assert!(scene.part_names().is_empty(), "{w}");
        }
    }

    #[test]
    fn raypath_bends_through_glass_and_reflects_off_mirrors() {
        let src = "lens = sphere(1, segs=48) | mat(\"glass\", color=(1, 1, 1), transmission=1, ior=1.5, roughness=0)\n\
                   m = box(4, 4, 0.1) | move(0, 0, -3) | mat(\"mirror\", color=(1, 1, 1), metallic=1, roughness=0)\n\
                   beam = raypath((0.2, 0, 3), (0, 0, -1), r=0.01, length=10, events=8)\n";
        let (scene, setup) = eval(src);
        let note = setup
            .notes
            .iter()
            .find(|n| n.starts_with("raypath beam:"))
            .expect("note");
        let n: usize = note
            .split(' ')
            .nth(2)
            .and_then(|x| x.parse().ok())
            .expect("segment count");
        // Enters the lens, leaves it, bounces off the mirror and goes back up: >= 4 segments.
        assert!(n >= 4, "{note}");
        let (_, hi) = z_range(&scene, "beam");
        assert!(hi >= 3.0 - 1e-9, "starts at the origin");
    }

    #[test]
    fn raypath_events_and_sides_are_clamped() {
        // events/sides outside their range are clamped; they must not panic or error.
        let (scene, _) = eval(&format!("{BEAM}, events=0, sides=1)\n"));
        // 3 sides (the minimum) -> 3 quads + 2 caps for the single segment.
        assert_eq!(scene.get_part("beam").expect("beam").faces.len(), 5);
        let (scene, _) = eval(&format!("{BEAM}, events=1000, sides=1000)\n"));
        assert_eq!(
            scene.get_part("beam").expect("beam").faces.len(),
            34,
            "32 sides is the maximum"
        );
    }

    #[test]
    fn raypath_argument_errors() {
        assert!(eval_err("b = raypath((0, 0, 1))").contains("missing dir"));
        assert!(eval_err("b = raypath((0, 0, 1), (0, 0, 0))").contains("non-zero"));
        assert!(eval_err("b = raypath((0, 0, 1), (0, 0, -1), r=0)").contains("r must be > 0"));
        assert!(eval_err("b = raypath((0, 0, 1), (0, 0, -1), length=nope)").contains("length"));
        // A bad op in the tail is reported (and the error is not swallowed).
        let e = eval_err("b = raypath((0, 0, 1), (0, 0, -1), length=2) | nosuchop(1)");
        assert!(e.contains("nosuchop"), "{e}");
    }

    #[test]
    fn raypath_tail_can_carry_comments_and_several_ops() {
        let (scene, _) = eval(
            "beam = raypath((0, 0, 3), (0, 0, -1), r=0.01, length=4) # plain beam (no material)\n\
             beam2 = raypath((1, 0, 3), (0, 0, -1), r=0.01, length=4)\n\
               # tint it (red)\n\
               | move(0, 1, 0)\n\
               | mat(\"red\", color=(0, 0, 0), emissive=(1, 0, 0)) # glow, (really)\n",
        );
        let names = scene.part_names();
        assert!(names.iter().any(|n| n == "beam"), "{names:?}");
        assert!(names.iter().any(|n| n == "beam2"), "{names:?}");
        let mesh = scene.get_part("beam2").expect("beam2");
        assert!(
            mesh.verts.iter().all(|v| (v.y - 1.0).abs() <= 0.0101),
            "beam2 was moved by +1 in y"
        );
    }

    // ---- variables (`--var` style `scene.set_scalar`) used inside trace arguments ----------------

    #[test]
    fn predefined_scalars_work_in_every_trace_statement() {
        let mut scene = Scene::new();
        scene.set_scalar("k", 2.5);
        scene.set_scalar("t", 0.5);
        scene.set_scalar("h", 4.0);
        let src = "ground = box(2, 2, 1)\n\
                   light(kind=\"sphere\", at=(0, 0, k * 2), power=k, radius=k / 10)\n\
                   light(kind=\"sun\", dir=(0, 0, 0 - k))\n\
                   camera(at=(0, 0 - k * 2, k), look=(0, 0, 0), fov=k * 10)\n\
                   sky(power=k, bg=t)\n\
                   d = raycast((0, 0, h + 1), (0, 0, -1))\n\
                   beam = raypath((0, 0, h), (0, 0, -1), r=k / 100, reveal=t, length=h)\n";
        let setup = eval_trace_script(&mut scene, src).expect("script evaluates");
        assert!(near(setup.lights[0].pos.z, 5.0));
        assert!(near(setup.lights[0].power, 2.5));
        assert!(near(setup.lights[0].radius, 0.25));
        assert!(near(setup.lights[1].dir.z, -1.0));
        let cam = setup.camera.expect("camera");
        assert!(near(cam.eye.y, -5.0) && near(cam.eye.z, 2.5));
        let sky = setup.sky.expect("sky");
        assert!(near(sky.power, 2.5) && near(sky.bg, 0.5));
        // Box top is at z = 0.5; the ray starts at 5.
        assert!(near(scene.get_scalar("d").expect("d"), 4.5));
        // The beam starts at z=4 and is absorbed by the ground top at z=0.5; half of it is revealed.
        let (lo, hi) = z_range(&scene, "beam");
        assert!(near(hi, 4.0) && near(lo, 4.0 - 3.5 / 2.0), "{lo}..{hi}");
        // Predefined values are left untouched.
        assert!(near(scene.get_scalar("k").expect("k"), 2.5));
    }

    #[test]
    fn unary_minus_in_trace_expressions() {
        let mut scene = Scene::new();
        scene.set_scalar("k", 2.0);
        let setup = eval_trace_script(&mut scene, "light(at=(-k, -k * 2, -1))").expect("evaluates");
        assert!(near(setup.lights[0].pos.x, -2.0) && near(setup.lights[0].pos.y, -4.0));
    }

    #[test]
    fn scalars_defined_in_the_script_are_visible_in_expressions() {
        let (_, setup) = eval(
            "r0 = 2\n\
             n = r0 + 1\n\
             light(at=(n, 0 - n, n * r0))\n\
             r0 = 10\n\
             light(at=(r0, 0, 0))\n",
        );
        assert!(near(setup.lights[0].pos.z, 6.0));
        assert!(near(setup.lights[1].pos.x, 10.0));
    }

    #[test]
    fn expression_errors_name_the_argument() {
        let e = eval_err("light(at=(0, 0, 1), power=missing_var)");
        assert!(
            e.starts_with("line 1:") && e.contains("light(): power"),
            "{e}"
        );
    }

    #[test]
    fn rejects_unknown_arguments() {
        let mut scene = Scene::new();
        let err = eval_trace_script(&mut scene, "light(kind=\"point\", at=(0, 0, 1), powr=3)")
            .unwrap_err();
        assert!(err.contains("powr"), "{err}");
    }
}
