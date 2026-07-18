# spacesim-renderer

An interactive [Bevy](https://bevyengine.org/) front-end and sandbox for
`barnes-hut-core`. It steps the N-body simulation live on the CPU core each
frame and draws every body as a bloom-lit emissive sphere (sized by mass,
colored by speed) against a starfield, with motion trails, a HUD, a
flyable ship, and four scenarios.

The renderer is a separate workspace crate so the physics core stays
dependency-light: nothing here leaks Bevy back into `barnes-hut-core`.

## Run

```
cargo run -p spacesim-renderer            # debug (deps are optimized via the
                                          # workspace dev profile, so it's smooth)
cargo run -p spacesim-renderer --release  # fastest
```

The first build is slow — it compiles the whole Bevy engine — but subsequent
runs are quick.

## Controls

Camera / selection
- **Left-drag** orbit · **Scroll** zoom · **Left-click** select & inspect a body
- **F** cycle camera focus: origin → ship → selected (smooth follow)

Interact
- **WASD** fly the ship (thrust, camera-relative) — it feels the galaxy's gravity
- **Right-drag** on the disk plane spawns a body; the drag vector sets its
  velocity (a green aim line previews it)

Simulation
- **-** / **=** shrink / grow the galaxy body count (steps through scale presets
  up to 1M, rebuilding live — no restart needed; also selects the galaxy scenario)
- **Space** pause · **.** single-step · **[** / **]** slower / faster (steps per frame)
- **G** toggle GPU stepping (GPU direct-summation vs CPU block timesteps)
- **M** toggle merging (bodies coalesce, conserving mass & momentum via
  `merge_within`) · **T** toggle trails · **R** reset
- **1** galaxy · **2** two-galaxy collision · **3** solar system · **4** three-body
- **L** load the next **scene** file (an atom, a ringed planet, …) — see below

The HUD (top-left) shows FPS, body count, scenario, camera focus, ship speed,
toggle states, the selected body's stats, and **live energy / momentum drift**
(the conservation readout — energy drifts a little under block timestepping and
jumps when bodies merge; momentum stays put).

## Scenes (loadable designs)

Beyond the four built-in scenarios, you can load **scene files** — declarative
`.ron` descriptions of initial conditions (`barnes_hut_core::scene`). Press **L**
in-app to cycle through every `.ron` in `./scenes` (and `$SPACESIM_SCENES`), or
boot straight into one with `SPACESIM_SCENE=atom`. Built-ins live in
[`scenes/`](../scenes): `atom`, `saturn`, `binary`, `solar`.

A scene is a list of composable **parts**, each of which expands into bodies:

- **`Body`** — a single body (position, velocity, mass).
- **`Ring`** — bodies evenly spaced on one circular orbit in a plane (planetary
  rings, a coplanar solar system).
- **`Shell`** — bodies at a fixed radius on circular orbits in *random* planes —
  a spherical shell (electron shells for an "atom").
- **`Disk`** — a rotating galactic disk between two radii.
- **`Cloud`** — a diffuse ball of bodies with small random velocities.

Orbit speeds are circular around a `center_mass` you supply, so parts compose:
an atom is a heavy `Body` nucleus plus a few `Shell`s. The format is plain and
hand-editable — here's `scenes/atom.ron`, trimmed:

```ron
(
    g: 1.0,
    parts: [
        Body(pos: (0,0,0), vel: (0,0,0), mass: 200000.0),
        Shell(center: (0,0,0), center_mass: 200000.0, radius: 22.0, count: 2,  mass: 1.0, jitter: 0.05, seed: 11),
        Shell(center: (0,0,0), center_mass: 200000.0, radius: 40.0, count: 8,  mass: 1.0, jitter: 0.05, seed: 22),
        Shell(center: (0,0,0), center_mass: 200000.0, radius: 62.0, count: 18, mass: 1.0, jitter: 0.05, seed: 33),
    ],
)
```

Drop a new `.ron` in `scenes/` and it shows up under **L** — no recompile. You
can also build scenes in Rust (`Scene::new().with(Part::…)`) and `save()` them;
`cargo run --example gen_scenes --features scene` regenerates the built-ins.

## Scaling

Measured on an RTX 4060 Ti, single galaxy. **Press G** to toggle GPU stepping
(`SPACESIM_GPU=1` starts in it). GPU mode steps with the core's **GPU
Barnes-Hut** kernel — O(n log n), built on the CPU each step and traversed on
the GPU:

| bodies | CPU (block) | GPU (Barnes-Hut) |
|-------:|------------:|-----------------:|
| 100k   | ~2 fps      | vsync-capped     |
| 300k   | <1 fps      | ~96 fps          |
| 500k   | <1 fps      | ~70 fps          |
| 1M     | <1 fps      | ~28 fps          |

**Real-time (30+ fps) now holds past 500k; 1M runs at ~28 fps** and loads in a
couple of seconds — up from ~1 fps where this started. The optimization arc, in
rough order of impact:

- **O(n) Morton sort** — the key was being recomputed on every comparison.
- **GPU Barnes-Hut traversal** — O(n log n) forces on the GPU (θ=0 still equals
  direct summation exactly, so it stays verifiable).
- **Temporal tree reuse** — the CPU build dominates, so past `POINT_CLOUD_N` the
  tree is rebuilt only every 16 frames and traversed with current positions in
  between (visually fine at point-cloud density).
- **Leaf bucketing + direct bucketed build**, then **Morton-code reuse** in the
  build (skip a cache-bound recompute — 1M build 82 → 29 ms).
- **Parallel marshaling** — the per-frame cost at 1M turned out to be *CPU*
  gather/scatter of positions and results, not GPU work; parallelizing it (plus
  an inverse-permutation gather) cut the traverse 25 → 16 ms.
- **GPU-resident stepping** (large N) — positions and velocities live in VRAM and
  are advanced by a GPU integrate kernel, so a step needs no position upload or
  acceleration readback, only a position readback for rendering. Integration is
  f32 there (fine for viz; energy conservation matches the f64 path — see
  `examples/gpu_resident.rs`).

A warp-coherent (subgroup) traversal was tried and reverted: it was correct but
gave no speedup, because profiling showed the GPU *traversal compute* was never
the bottleneck — data movement was. At 1M the remaining per-frame cost is the
tree-build spike on rebuild frames plus the position readback for rendering.

Rendering is not the bottleneck at these counts. Above `POINT_CLOUD_N` (50k) the
renderer draws bodies as a single updated point-cloud mesh (one entity instead
of N) — this doesn't raise FPS (physics is the limit) but its low ECS/memory
footprint is what lets 100k–1M run at all. The points are **additively blended
and HDR-bright**, so overlapping points in the dense core *sum* into a hot
glowing center (density becomes brightness) that bloom spreads — a big galaxy
reads as a glowing disk, not a flat blob. Below 50k the nicer bloom-lit spheres
(with motion trails) are used. Trails auto-suppress above 4k bodies, and the
O(n²) energy readout is skipped above 6k so large scenes load instantly.

## Tuning

Simulation and scene parameters are constants at the top of
[`src/main.rs`](src/main.rs): body counts, masses, disk extents, `G`,
softening, `theta`, timestep, ship thrust, and spawn mass. The CPU integrator is
`step_block` (per-body block timesteps), so the dense inner disk is stepped more
finely than the slow outer bodies.

**Gravitational softening scales with body count** (`softening_for`). The disk
is a fixed size, so more bodies means a denser system, and the close-encounter
force spikes in a dense system are what a fixed-dt integrator (the GPU leapfrog)
can't resolve — it spuriously injects energy and the galaxy heats up and
disperses. Matching softening to the density (standard collisionless-N-body
practice) keeps big galaxies bound and coherent over time — a 1M galaxy that
used to puff apart now stays a stable glowing disk (measured: at 100k the energy
drift drops ~5× going from softening 0.6 to 2.0). Below ~4k the default 0.6
keeps small scenes crisp.

## Environment knobs (diagnostics)

- `SPACESIM_N=<n>` — starting galaxy body count (scenario 1). You can also change
  it live in-app with `-` / `=` (steps through presets 1.5k → 1M).
- `SPACESIM_SCENE=<name>` — boot into a loaded scene (by file stem, e.g. `atom`).
- `SPACESIM_SCENES=<dir>` — an extra directory to scan for `.ron` scene files.
- `SPACESIM_SCREENSHOT=<path>` — save a PNG once (at frame
  `SPACESIM_SCREENSHOT_FRAME`, default 90) — capture a moment, or verify visuals.
- `SPACESIM_GPU=1` — start in GPU stepping mode (falls back to CPU if no adapter).
- `SPACESIM_LOG_PERF=1` — bump the periodic status line (fps · ms/frame · bodies ·
  mode · steps) from every ~3 s to every 60 frames. The status line and event logs
  (scenario loads, resizes, toggles, merges) print by default without this.
- `SPACESIM_MAX_FRAMES=<n>` — exit after `n` frames instead of running until the
  window is closed (used for headless smoke-testing).
