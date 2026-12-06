//! `forma-trace` CLI: evaluate a Forma script and path-trace its scene to a PNG.

use forma_core::math::Vec3;
use forma_core::Scene;
use forma_trace::lighting::{Camera, Light, Sky};
use forma_trace::raycast::TraceScene;
use forma_trace::script::{eval_trace_script, TraceSetup};
use forma_trace::{apply_bloom, render, to_png, Settings, World};
use std::io::Read;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "forma-trace: path-trace a Forma scene (lights, reflections, refractions)

USAGE:
  forma-trace render <script.forma | -> --out img.png [options]
  forma-trace info   <script.forma | ->

OPTIONS:
  --size WxH        image size (default 640x480)
  --spp N           samples per pixel (default 32)
  --depth N         max bounces (default 8)
  --exposure E      exposure multiplier (default 1.0)
  --bloom B         glow strength (default 0, try 0.6)
  --seed N          noise seed (default 1; keep fixed across frames to avoid flicker)
  --threads N       worker threads (default: all cores)
  --var name=value  predefine a script variable (repeatable), e.g. --var t=0.25 for animation
  --no-strict       allow non-manifold geometry (strict watertight checks are on by default,
                    as in `forma eval`; raypath beams are always exempt)

Extra statements understood by forma-trace (everything else is normal Forma-Pipe):
  light(kind=\"point\"|\"sphere\"|\"sun\", at=(x,y,z), dir=(x,y,z), color=(r,g,b), power=P, radius=R)
  camera(at=(x,y,z), look=(x,y,z), fov=F, up=(x,y,z), aperture=A, focus=D)
  sky(top=(r,g,b), bottom=(r,g,b), power=P, bg=B)   (bg dims only the visible backdrop)
  name = raycast(origin, dir)   -> scalar hit distance (-1 on miss)
  name = raypath(origin, dir, r=, reveal=, start=, ior_shift=, events=, sides=, length=) [| mat(...)]
         -> thin tube part along the light's path through the mirrors and glass declared above it
";

struct Args {
    script: String,
    out: Option<String>,
    settings: Settings,
    vars: Vec<(String, f64)>,
    strict: bool,
}

fn parse(args: &[String]) -> Result<(String, Args), String> {
    let mut it = args.iter();
    let cmd = it.next().ok_or("missing command")?.clone();
    let script = it.next().ok_or("missing script path (or -)")?.clone();
    let mut a = Args {
        script,
        out: None,
        settings: Settings::default(),
        vars: Vec::new(),
        strict: true,
    };
    let take = |name: &str, it: &mut std::slice::Iter<'_, String>| -> Result<String, String> {
        it.next().cloned().ok_or(format!("{name} needs a value"))
    };
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--out" => a.out = Some(take("--out", &mut it)?),
            "--size" => {
                let v = take("--size", &mut it)?;
                let (w, h) = v.split_once('x').ok_or("--size must look like 1080x1920")?;
                a.settings.width = w.parse().map_err(|_| "bad width")?;
                a.settings.height = h.parse().map_err(|_| "bad height")?;
                if a.settings.width == 0
                    || a.settings.height == 0
                    || a.settings
                        .width
                        .checked_mul(a.settings.height)
                        .is_none_or(|px| px > 64_000_000)
                {
                    return Err("size out of range".into());
                }
            }
            "--spp" => a.settings.spp = take("--spp", &mut it)?.parse().map_err(|_| "bad --spp")?,
            "--depth" => {
                a.settings.max_depth = take("--depth", &mut it)?
                    .parse()
                    .map_err(|_| "bad --depth")?;
                if a.settings.max_depth == 0 {
                    return Err("--depth must be at least 1".into());
                }
            }
            "--exposure" => {
                a.settings.exposure = take("--exposure", &mut it)?
                    .parse()
                    .map_err(|_| "bad --exposure")?
            }
            "--bloom" => {
                a.settings.bloom = take("--bloom", &mut it)?
                    .parse()
                    .map_err(|_| "bad --bloom")?
            }
            "--seed" => {
                a.settings.seed = take("--seed", &mut it)?.parse().map_err(|_| "bad --seed")?
            }
            "--threads" => {
                a.settings.threads = take("--threads", &mut it)?
                    .parse()
                    .map_err(|_| "bad --threads")?
            }
            "--var" => {
                let v = take("--var", &mut it)?;
                let (k, val) = v.split_once('=').ok_or("--var needs name=value")?;
                a.vars.push((
                    k.to_string(),
                    val.parse()
                        .map_err(|_| format!("--var {k}: not a number"))?,
                ));
            }
            "--strict" => a.strict = true,
            "--no-strict" => a.strict = false,
            other => return Err(format!("unknown option {other}")),
        }
    }
    Ok((cmd, a))
}

fn load_scene(a: &Args) -> Result<(Scene, TraceSetup), String> {
    let src = if a.script == "-" {
        let mut s = String::new();
        std::io::stdin()
            .read_to_string(&mut s)
            .map_err(|e| e.to_string())?;
        s
    } else {
        std::fs::read_to_string(&a.script).map_err(|e| format!("{}: {e}", a.script))?
    };
    let mut scene = Scene::new();
    scene.strict_manifold = a.strict;
    scene.allow_fs_import = false;
    for (k, v) in &a.vars {
        scene.set_scalar(k.clone(), *v);
    }
    let setup = eval_trace_script(&mut scene, &src).map_err(|e| format!("script error: {e}"))?;
    Ok((scene, setup))
}

fn auto_camera(ts: &TraceScene) -> Camera {
    let c = ts.bounds.center();
    let r = ts.diagonal().max(1e-3) * 0.5;
    let fov = 35.0_f64;
    let dist = r / (fov.to_radians() * 0.5).tan() * 1.1;
    Camera::look_at(c + Vec3::new(0.6, -1.0, 0.55).normalized() * dist, c, fov)
}

fn auto_lights(ts: &TraceScene) -> Vec<Light> {
    let c = ts.bounds.center();
    let r = ts.diagonal().max(1e-3);
    let p = r * r * 1.2;
    vec![
        Light::sphere(
            c + Vec3::new(-0.8, -1.0, 1.4) * r,
            [1.0, 0.97, 0.92],
            p * 9.0,
            r * 0.25,
        ),
        Light::sphere(
            c + Vec3::new(1.2, -0.6, 0.6) * r,
            [0.8, 0.9, 1.0],
            p * 3.0,
            r * 0.25,
        ),
    ]
}

fn run(args: &[String]) -> Result<(), String> {
    let (cmd, a) = parse(args)?;
    let (scene, setup) = load_scene(&a)?;
    let ts = TraceScene::from_scene(&scene);
    match cmd.as_str() {
        "info" => {
            for n in &setup.notes {
                println!("{n}");
            }
            println!(
                "triangles={} parts={} materials={} lights={} camera={} sky={}",
                ts.triangle_count(),
                ts.obj_names.len(),
                ts.materials.len(),
                setup.lights.len(),
                setup.camera.is_some(),
                setup.sky.is_some()
            );
            Ok(())
        }
        "render" => {
            let out = a.out.clone().ok_or("--out is required")?;
            if ts.triangle_count() == 0 {
                return Err("scene is empty".into());
            }
            let cam = setup.camera.unwrap_or_else(|| auto_camera(&ts));
            let lights = if setup.lights.is_empty() {
                auto_lights(&ts)
            } else {
                setup.lights.clone()
            };
            let sky = setup.sky.unwrap_or_else(|| {
                if setup.lights.is_empty() {
                    Sky {
                        top: [0.55, 0.6, 0.7],
                        bottom: [0.12, 0.12, 0.14],
                        power: 1.0,
                        bg: 1.0,
                    }
                } else {
                    Sky::default()
                }
            });
            let world = World::new(&ts, &lights, sky);
            let t0 = Instant::now();
            let mut img = render(&world, &cam, &a.settings);
            apply_bloom(&mut img, a.settings.bloom, a.settings.exposure);
            let png = to_png(&img, a.settings.exposure);
            std::fs::write(&out, png).map_err(|e| format!("{out}: {e}"))?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "OK {} {}x{} spp={} tris={} lights={} {:.0} ms",
                out,
                a.settings.width,
                a.settings.height,
                a.settings.spp,
                ts.triangle_count(),
                lights.len(),
                ms
            );
            Ok(())
        }
        other => Err(format!("unknown command '{other}'")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERR: {e}");
            ExitCode::from(2)
        }
    }
}
