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
- **M** toggle merging (bodies coalesce, conserving mass & momentum via
  `merge_within`) · **T** toggle trails · **R** reset
- **1** galaxy · **2** two-galaxy collision · **3** solar system · **4** three-body

The HUD (top-left) shows FPS, body count, scenario, camera focus, ship speed,
toggle states, the selected body's stats, and **live energy / momentum drift**
(the conservation readout — energy drifts a little under block timestepping and
jumps when bodies merge; momentum stays put).

## Scaling

Measured on an RTX 4060 Ti, single galaxy, all features on:

| bodies | ~FPS |
|-------:|-----:|
| 1500   | 86   |
| 5000   | 41   |
| 10000  | 24   |
| 25000  | 9    |

Real-time (~60 FPS) holds to roughly 4k bodies. Past that the **CPU
simulation** (`step_block`), not rendering, is the bottleneck — the renderer
can draw more bodies than the core can step in real time. Two safeguards keep
the app responsive at scale: trails auto-suppress above 4k bodies (they're
visual mush at that density anyway), and the O(n²) energy readout is skipped
above 6k (momentum, O(n), still shows).

Pushing to 50k–100k in real time is future work on two fronts: step the sim on
the **GPU** (the core already has a `gpu` direct-summation feature) and draw the
bodies with a **custom instanced-rendering pipeline** (one instance buffer
instead of one ECS entity per body).

## Tuning

Simulation and scene parameters are constants at the top of
[`src/main.rs`](src/main.rs): body counts, masses, disk extents, `G`,
softening, `theta`, timestep, ship thrust, and spawn mass. The integrator is
`step_block` (per-body block timesteps), so the dense inner disk is stepped more
finely than the slow outer bodies.

## Environment knobs (diagnostics)

- `SPACESIM_N=<n>` — override the galaxy body count (scenario 1), for exploring scale.
- `SPACESIM_LOG_PERF=1` — print average FPS every 60 frames to stdout.
- `SPACESIM_MAX_FRAMES=<n>` — exit after `n` frames instead of running until the
  window is closed (used for headless smoke-testing).
