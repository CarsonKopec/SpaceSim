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
| 100k   | ~2 fps      | ~40 fps          |
| 500k   | <1 fps      | ~34 fps          |
| 750k   | <1 fps      | ~25 fps          |
| 1M     | <1 fps      | ~19 fps          |

**Real-time (30+ fps) holds to ~550k bodies; 1M runs at ~19 fps** and loads in
a couple of seconds — up from ~1 fps where this started. The optimization arc,
in order of impact:

- **O(n) Morton sort** — the key was being recomputed on every comparison.
- **GPU Barnes-Hut traversal** — O(n log n) forces on the GPU (θ=0 still equals
  direct summation exactly, so it stays verifiable).
- **Temporal tree reuse** — the CPU build dominates, so the tree is rebuilt only
  every 16 frames and traversed with current positions in between (visually fine
  for a drifting galaxy).
- **Leaf bucketing + direct bucketed build** — collapse ≤64-body cells into one
  leaf that's direct-summed; build that bucketed tree top-down directly (~32×
  fewer nodes, build 184 → ~52 ms), turning a deep memory-latency-bound walk
  into a shallow walk plus coherent contiguous sums.
- **Morton-ordered GPU queries**, parallel build/loops, thin LTO.

At 1M the per-frame cost is now the **GPU traverse (~28 ms)** — a hard
memory-latency floor (scattered node reads). Beating it would need a
warp-coherent (subgroup) traversal, which portable wgpu can't express, so **30
fps at 1M specifically is out of reach here**; it's cleared comfortably up to
~550k.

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

- `SPACESIM_N=<n>` — starting galaxy body count (scenario 1). You can also change
  it live in-app with `-` / `=` (steps through presets 1.5k → 1M).
- `SPACESIM_GPU=1` — start in GPU stepping mode (falls back to CPU if no adapter).
- `SPACESIM_LOG_PERF=1` — bump the periodic status line (fps · ms/frame · bodies ·
  mode · steps) from every ~3 s to every 60 frames. The status line and event logs
  (scenario loads, resizes, toggles, merges) print by default without this.
- `SPACESIM_MAX_FRAMES=<n>` — exit after `n` frames instead of running until the
  window is closed (used for headless smoke-testing).
