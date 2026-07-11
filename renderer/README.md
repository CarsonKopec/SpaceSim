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

Measured on an RTX 4060 Ti, single galaxy. **Press G** to toggle GPU stepping
(`SPACESIM_GPU=1` starts in it). GPU mode steps with the core's **GPU
Barnes-Hut** kernel — O(n log n), built on the CPU each step and traversed on
the GPU:

| bodies | CPU (block) | GPU (Barnes-Hut) |
|-------:|------------:|-----------------:|
| 100k   | ~2 fps      | ~14 fps          |
| 300k   | ~1 fps      | ~9 fps           |
| 1M     | <1 fps      | ~3 fps           |

**1M bodies runs and is navigable** (~3 fps), loading in a couple of seconds.
The GPU force eval was taken from ~1 fps to ~3 fps at 1M by, in order of impact:
computing the Morton sort key once instead of on every comparison; building the
octree subtrees in parallel (rayon); issuing the GPU queries in Morton order
(warp coherence); and skipping the quadrupole pass the monopole GPU kernel never
reads.

At 1M the remaining cost splits roughly build ~185 ms + GPU traverse ~120 ms per
step. Both are near the tractable CPU/GPU limit here; pushing further would mean
a *GPU tree build* or *temporal tree reuse* (reusing a slightly-stale tree across
frames) — larger or approximate changes left as future work.

Rendering is not the bottleneck at these counts. Above `POINT_CLOUD_N` (50k) the
renderer draws bodies as a single updated point-cloud mesh (one entity instead
of N) — this doesn't raise FPS (physics is the limit) but its low ECS/memory
footprint is what lets 100k–1M run at all. Below 50k the nicer bloom-lit spheres
are used. Trails auto-suppress above 4k bodies, and the O(n²) energy readout
(and its startup baseline) is skipped above 6k so large scenes load instantly.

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
