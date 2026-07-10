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
- **Space** pause · **.** single-step · **[** / **]** slower / faster (steps per frame)
- **G** toggle GPU stepping (GPU direct-summation vs CPU block timesteps)
- **M** toggle merging (bodies coalesce, conserving mass & momentum via
  `merge_within`) · **T** toggle trails · **R** reset
- **1** galaxy · **2** two-galaxy collision · **3** solar system · **4** three-body

The HUD (top-left) shows FPS, body count, scenario, camera focus, ship speed,
toggle states, the selected body's stats, and **live energy / momentum drift**
(the conservation readout — energy drifts a little under block timestepping and
jumps when bodies merge; momentum stays put).

## Scaling

Measured on an RTX 4060 Ti, single galaxy. **Press G** to switch the sim
between CPU block timesteps and GPU direct-summation stepping:

| bodies | CPU FPS | GPU FPS |
|-------:|--------:|--------:|
| 20000  | ~12     | 56      |
| 50000  | ~5      | 30      |
| 100000 | ~2      | 10      |

GPU stepping makes **~50k bodies interactive** — a 5–6× lift, because the force
evaluation moves off the CPU. It's a separate wgpu instance from Bevy's; the two
coexist fine on one GPU. (`SPACESIM_GPU=1` starts in GPU mode.)

Two honest findings from measuring this:

- **Past ~50k the GPU force eval is the bottleneck, not rendering.** The GPU
  kernel is O(n²) direct summation; at 100k that's ~63 ms/step on its own.
  Real-time beyond 50k would need a *GPU Barnes-Hut* (O(n log n)) kernel — a
  much larger piece of work than this.
- **Instancing didn't help FPS.** Above `POINT_CLOUD_N` (50k) the renderer draws
  bodies as a single updated point-cloud mesh instead of one ECS entity each.
  This was expected to raise the render ceiling, but since physics is the limit,
  it made no FPS difference (spheres are actually a touch faster in the
  interactive range). Its real value is ECS/memory footprint — one entity
  instead of 100k+ — which is what lets 100k–200k run at all without an entity
  explosion. Below 50k the nicer bloom-lit spheres are used.

Lower-cost safeguards that do help responsiveness: trails auto-suppress above
4k bodies (visual mush at that density), and the O(n²) energy readout is skipped
above 6k (momentum, O(n), still shows).

## Tuning

Simulation and scene parameters are constants at the top of
[`src/main.rs`](src/main.rs): body counts, masses, disk extents, `G`,
softening, `theta`, timestep, ship thrust, and spawn mass. The integrator is
`step_block` (per-body block timesteps), so the dense inner disk is stepped more
finely than the slow outer bodies.

## Environment knobs (diagnostics)

- `SPACESIM_N=<n>` — override the galaxy body count (scenario 1), for exploring scale.
- `SPACESIM_GPU=1` — start in GPU stepping mode (falls back to CPU if no adapter).
- `SPACESIM_LOG_PERF=1` — print average FPS every 60 frames to stdout.
- `SPACESIM_MAX_FRAMES=<n>` — exit after `n` frames instead of running until the
  window is closed (used for headless smoke-testing).
