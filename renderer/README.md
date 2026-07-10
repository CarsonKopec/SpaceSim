# spacesim-renderer

An interactive [Bevy](https://bevyengine.org/) front-end for `barnes-hut-core`.
It steps the N-body simulation live on the CPU core each frame and draws every
body as a bloom-lit emissive sphere colored by its speed, with motion trails, a
HUD, and two switchable scenarios (a single rotating galaxy and a two-galaxy
collision).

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

- **Left-drag** — orbit the camera.
- **Scroll** — zoom in / out.
- **Space** — pause / resume the simulation.
- **R** — reset the current scenario.
- **M** — toggle merging (bodies within a small distance coalesce, conserving
  mass and momentum via `merge_within` — watch the disk accrete into clumps).
- **T** — toggle motion trails.
- **1** — single galaxy. **2** — two-galaxy collision.

The HUD (top-left) shows FPS, live body count, the active scenario, and the
current toggle states.

## Tuning

Simulation and scene parameters live as constants at the top of
[`src/main.rs`](src/main.rs): body count, central mass, disk extent, `G`,
softening, `theta`, and the timestep. The integrator is `step_block` (per-body
block timesteps), so the dense inner disk is stepped more finely than the slow
outer bodies.

## Notes

- Positions come from the core as `f64` and are cast to `f32` for rendering —
  fine at these scales; a much larger scene would want camera-relative
  coordinates.
- `SPACESIM_MAX_FRAMES=<n>` makes the app exit after `n` frames instead of
  running until the window is closed — used for headless smoke-testing.
