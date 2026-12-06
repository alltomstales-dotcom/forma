# forma-trace

Opt-in CPU path tracer for Forma scenes. It adds lights, reflections, refractions, soft shadows,
emissive glow and visible light paths (`raypath`), and renders a Forma-Pipe script straight to a PNG.

It lives in its own workspace crate, outside `default-members`. Core `forma`, `forma-mcp` and the
WASM bundle are unchanged (0 bytes, 0 MCP tokens): `forma-core` only makes its existing PNG encoder
`pub`. No new dependencies.

```bash
cargo run --release -p forma-trace -- render examples/trace/glass_and_chrome.forma \
  --out demo.png --size 960x640 --spp 64 --bloom 0.6
```

## Script statements

A `forma-trace` script is an ordinary Forma-Pipe script plus the statements below. `forma-trace`
evaluates the Forma part in a single `forma-lang` pass (so `def` macros, `_locals`, groups and line
numbers work as usual) and handles these statements itself. Plain `forma eval` does not know them and
reports an unknown function, so keep trace scripts for `forma-trace`.

| Statement | Meaning |
|---|---|
| `light(kind="point", at=(x,y,z), color=(r,g,b), power=P)` | Point light (hard shadows). |
| `light(kind="sphere", at=(x,y,z), radius=R, power=P)` | Spherical area light (soft shadows). |
| `light(kind="sun", dir=(x,y,z), power=P)` | Distant light travelling along `dir`. |
| `camera(at=(x,y,z), look=(x,y,z), fov=F, up=(x,y,z), aperture=A, focus=D)` | Pinhole or thin-lens camera. |
| `sky(top=(r,g,b), bottom=(r,g,b), power=P, bg=B)` | Gradient environment. `bg` dims only the directly visible backdrop, so a dark background can still light chrome. |
| `name = raycast((x,y,z), (dx,dy,dz))` | Scalar on the resulting scene: distance to the first hit (`-1` on a miss). Later statements cannot use it. |
| `name = raypath(origin, dir, r=, reveal=, start=, ior_shift=, events=, sides=, length=) \| mat(...)` | Traces a ray through the mirrors and glass declared above it (Snell's law, total internal reflection, mirror bounces) and adds a thin tube part along the path. `start`/`reveal` (0..1) show a window of it, e.g. a light pulse travelling through an instrument. `ior_shift` offsets the glass index for colour dispersion. |

Arguments can be any scalar expression (numbers, variables, `def` macros, math), evaluated where
the statement stands. `raycast`/`raypath` see the geometry as it was at that line. Without
`light`/`camera`/`sky` the renderer adds a studio setup that frames the scene.

Scripts run with strict watertight checks by default, like `forma eval` (`--no-strict` turns them
off). `raypath` beams are display geometry and always exempt: their tube segments overlap at bends.

Colours: `light(color=...)` is display sRGB like `mat(color=...)`; `sky` colours are linear radiance.

## Materials

The renderer reads the existing `mat(...)` fields: `color`, `metallic`, `roughness` (GGX),
`transmission` + `ior` (Fresnel glass with refraction and total internal reflection), `alpha`,
and `emissive` + `emissive_strength` (glowing parts; `--bloom` adds a glow halo).

## CLI

```text
forma-trace render <script.forma | -> --out img.png [--size WxH] [--spp N] [--depth N]
                   [--exposure E] [--bloom B] [--seed N] [--threads N] [--var name=value] [--no-strict]
forma-trace info   <script.forma | ->
```

`--var t=0.25` predefines a script variable, so one script can render every frame of an
animation. Output is deterministic for a given `--seed`, whatever the thread count.

## How it works

- `raycast`: BVH over all scene triangles (instances included), closest-hit and shadow queries,
  smooth shading normals for optics.
- `lib`: unidirectional path tracer with next-event estimation for point/sphere/sun lights,
  GGX metals and glossy dielectrics, Fresnel-weighted glass, thin-lens depth of field, a bloom
  pass and an ACES tone map. Pure Rust, multithreaded with `std::thread`.
- `script`: splits the script into statements and interleaves `forma-lang` evaluation with the
  trace statements, so `raypath` sees exactly the geometry declared before it.
