# spacesim-renderer

An interactive [Bevy](https://bevyengine.org/) front-end for `barnes-hut-core`.
It builds a rotating "galaxy" — a heavy central mass with a disk of orbiting
bodies — and steps the N-body simulation live on the CPU core each frame,
drawing every body as an emissive sphere colored by its speed.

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

- **Left-drag** — orbit the camera around the galaxy.
- **Scroll** — zoom in / out.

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
