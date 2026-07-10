# barnes-hut-core

A dependency-light Rust N-body gravity core built around a Barnes-Hut octree,
meant to sit underneath both an interactive renderer (e.g. Bevy) and a
Python/Gymnasium RL training loop later, without duplicating the physics.

## What's here

- `Body` — position/velocity/mass, using `glam::DVec3` (f64) rather than f32
  so precision holds up at large scales.
- `Octree` — arena-based Barnes-Hut octree. Rebuilt from scratch each
  timestep (simpler than incremental updates, and standard practice at
  moderate N). Bodies are inserted in **Morton (Z-order)** order and force
  queries are issued in that order too, for cache locality. Each internal
  node carries both a monopole (mass + center of mass) and a **quadrupole
  moment tensor**, so the far-field approximation is second-order accurate.
  Exposes `theta` (accuracy/speed trade) and `softening` (prevents singular
  forces at close range).
- `step` — fixed-dt velocity Verlet integrator, which conserves energy far
  better than semi-implicit Euler over long-running orbits.
- `step_adaptive` / `recommended_timestep` — a *global* adaptive timestep
  (one shared dt per step, chosen from the acceleration field). A robustness
  aid: the sim shrinks its step through a close encounter without a hand-tuned
  worst-case dt.
- `step_block` / `BlockStats` — **per-body block timesteps** (roadmap #3, the
  real thing): each body is placed on a power-of-two rung from its local
  force, so bodies in tight encounters are integrated finely while slow
  far-apart bodies take large steps and are barely touched. Measured ~26x
  fewer force evaluations than uniform fine stepping on a cloud-plus-tight-pair
  system — the waste a *global* dt cannot avoid.
- `merge_within` — collision/merge handling (roadmap #7): coalesces bodies
  that come within a given distance into one, conserving mass and momentum
  (a perfectly inelastic collision). Transitive overlaps merge together via
  union-find. The hook for a black hole or planet actually eating something.
- `GpuContext` (feature `gpu`, roadmap #5) — GPU direct-summation force
  evaluation via a wgpu compute shader, for when raw parallel throughput beats
  a tree. Opt-in so the default build stays lean; f32 precision.

## Verified, not just written

`cargo test --release` runs 14 tests:
- `theta_zero_matches_direct_summation` — theta=0 forces full traversal to
  every leaf, so it must exactly reproduce O(n²) direct summation. This
  actually caught a real bug during development (see below).
- `theta_half_stays_close_to_direct_summation_on_average` — RMS relative
  error at the standard theta=0.5 default stays under 2% against direct
  summation (checked via RMS across the ensemble, not worst-case, since a
  monopole-only approximation legitimately has some individual outliers).
- `two_body_orbit_conserves_energy` — a circular orbit run for 5000 steps
  drifts less than 1% in total energy.
- `adaptive_step_stays_stable_and_actually_adapts` — an eccentric orbit run
  under `step_adaptive` both varies its dt substantially (perihelion vs
  apoapsis) and keeps total energy bounded (<1%) across many orbits.
- `morton_ordered_query_scatters_back_to_original_indices` — the Morton-order
  batched query must return exactly what per-body queries in array order do,
  guarding the reorder/scatter permutation.
- `merge_*` (4 tests) — merging conserves total mass, momentum and center of
  mass; collapses transitive A-B-C overlap chains into one body; leaves
  well-separated bodies untouched; and stays conservative across a dense
  cloud with many simultaneous merges.
- `block_*` (3 tests) — block stepping with `max_rung=0` reproduces a plain
  Verlet `step` exactly; keeps energy bounded on a mixed-rung eccentric orbit;
  and does >5x fewer force evaluations than uniform fine stepping on a
  clustered system.
- `tree_node_count_is_reasonable`, `empty_and_single_body_dont_panic` —
  basic sanity/edge cases.

**Bug found by the theta=0 test during development:** the original
`is_subdivided()` check only looked at `children[0]`, assuming octant 0
always gets populated first when a node splits. If a split only ever
touched, say, octants 3 and 5, octant 0 stayed empty forever and the node
was misclassified as unsplit — which could cause a later insertion to
silently overwrite part of the tree. Fixed with an explicit `subdivided`
flag instead of inferring state from array contents. Left in the commit
history / comments as a reminder of why the theta=0 exactness test exists —
it's the cheapest possible correctness check and it earned its keep
immediately.

## Measured performance

`cargo run --release --example benchmark`, direct summation vs Barnes-Hut
(theta=0.5), with the `parallel` feature on (rayon, roadmap #1 — done) and
quadrupole moments (roadmap #2 — done), on this machine:

```
       N    direct (ms) barnes-hut (ms)    speedup
     100           0.03           0.44       0.1x
     500           0.66           0.34       1.9x
    1000           2.76           1.00       2.8x
    2000          11.49           1.41       8.1x
    4000          46.00           3.55      13.0x
    8000         196.47           6.64      29.6x
```

(Morton ordering, item #4, barely moves these N≤8000 numbers — its payoff
shows at much larger N; see that item below.)

The quadrupole term costs roughly 1.5x the per-node work of the monopole-only
tree (N=8000 went from ~4.4 ms to ~6.8 ms), but drops RMS error at theta=0.5
from ~1% to ~0.2%. Since accuracy is now second-order in node size, you can
push theta higher to buy that speed back at monopole-level accuracy — e.g.
theta=0.7 with quadrupoles lands near the ~0.6% that theta=0.5 gave without.

Two things worth noting:

- Below ~100–200 bodies the tree build + thread-pool dispatch overhead makes
  Barnes-Hut *slower* than brute force — worth keeping both code paths and
  picking based on N rather than assuming Barnes-Hut always wins.
- The single-threaded numbers this table used to show (4.8x at N=8000) are
  what you get with `--no-default-features`; parallel force evaluation lifts
  that to ~45x here. The build itself is still sequential, so the win grows
  with N as the O(n log n) force-query phase comes to dominate.

The benchmark uses `std::hint::black_box` on its inputs and results — without
it, LTO dead-code-eliminates the unused direct-summation result and it times
as 0.00 ms.

## Usage

```rust
use barnes_hut_core::{Body, DVec3, step, total_energy};

let mut bodies = vec![
    Body::new(DVec3::ZERO, DVec3::ZERO, 1000.0),
    Body::new(DVec3::new(10.0, 0.0, 0.0), DVec3::new(0.0, 10.0, 0.0), 1.0),
];

let (theta, softening, g, dt) = (0.5, 1e-3, 1.0, 0.01);
for _ in 0..1000 {
    step(&mut bodies, dt, theta, softening, g);
}
```

Other entry points, all covered above: `step_adaptive` (auto-picked global
dt), `step_block` (per-body block timesteps), `merge_within` (collision/merge),
`compute_accelerations` (forces without integrating), and `GpuContext` under
`--features gpu` (GPU direct summation).

## Roadmap — expanding this further

Roughly in order of effort vs. payoff:

1. ~~**Parallelize force evaluation with `rayon`.**~~ **Done.** Tree *build*
   is inherently sequential, but once built, every body's force query is
   independent, so `compute_accelerations` fans them out with `par_iter`
   behind the default `parallel` feature (opt out via
   `default-features = false` for a dependency-light single-threaded build).
   As predicted this was the single biggest win for the least code — see the
   ~45x-at-N=8000 numbers above.
2. ~~**Quadrupole moments.**~~ **Done.** Each internal node now stores the
   traceless quadrupole moment tensor about its center of mass, computed in a
   bottom-up pass after the tree is built (via the parallel-axis shift from
   each child's tensor). The far-field acceleration adds the
   `Q dr/d^5 - (5/2)(dr^T Q dr) dr/d^7` correction, which lets you use a
   larger theta for the same error budget — what serious N-body codes
   (GADGET, etc.) do instead of just shrinking theta everywhere. Measured ~6x
   accuracy improvement at theta=0.5 (see above).
3. ~~**Adaptive / block timestepping.**~~ **Done, in two layers.**

   First, `step_adaptive` + `recommended_timestep`: a **global** adaptive dt
   chosen from the acceleration field (`dt = eta * sqrt(softening / |a|_max)`).
   Useful as a robustness aid — the sim shrinks its step through a close
   encounter without a pre-tuned worst-case dt — but *not* the real payoff,
   for two measured reasons: (a) a global dt still forces every body onto the
   smallest step (adding one tight pair to a 200-body cloud collapsed the
   global dt ~53x, over-resolving all 200 calm bodies), and (b) variable-dt
   leapfrog isn't time-symmetric, so a well-chosen fixed dt conserves energy
   better at equal cost.

   So, second and properly: `step_block` — hierarchical **per-body block
   timesteps**. Each body is binned onto a power-of-two rung `dt = dt_max/2^r`
   from its local force; the base step is diced into `2^max_rung` sub-steps;
   every body drifts each sub-step (positions stay current, forces stay
   correct) but a body's velocity is kicked and its force recomputed only at
   *its own* step boundaries. A body in a tight encounter is integrated finely
   while a slow far body is touched a couple of times per base step. Measured
   **~26x fewer force evaluations** than uniform fine stepping on a
   cloud-plus-tight-pair system — exactly the waste a global dt could not
   avoid. With `max_rung=0` it degenerates to plain Verlet `step` (tested
   exactly). The trade: block stepping conserves energy a bit less tightly
   than uniform fine stepping (bounded, not machine-precision), standard for
   block schemes — reach for fixed `step` when you want the tightest energy
   behavior and all bodies share a timescale, `step_block` when timescales
   span a wide range.
4. ~~**Morton-code (Z-order) tree construction.**~~ **Done.** Bodies are
   sorted by a 21-bit-per-axis Z-order curve before the tree is built, *and*
   the force queries are issued in that same order (with results scattered
   back to the caller's body order), so spatially-near queries traverse
   overlapping parts of the tree and keep those nodes hot in cache. The
   insertion reorder alone measured as noise; the win came from also querying
   in Morton order — ~1.2x at N=100k, ~1.4x at N=200k, widening with N. This
   ordering is also the standard prerequisite for a GPU-friendly stackless
   traversal (item 5).
5. ~~**GPU compute.**~~ **Done (direct summation), behind the `gpu` feature.**
   `GpuContext::accelerations` runs the O(n^2) all-pairs kernel on the GPU via
   a small WGSL compute shader (wgpu). Direct summation — not tree traversal —
   is deliberately what runs there: it's branch-free and embarrassingly
   parallel, exactly what a GPU wants, and as the roadmap predicted it becomes
   very attractive again at scale despite being asymptotically worse. The
   whole wgpu stack is strictly opt-in (`--features gpu`), so the default build
   stays dependency-light. Verified on an RTX 4060 Ti against the CPU:

   ```
       N    gpu (ms)  cpu direct f64 (ms)   speedup   max rel err
    1000       0.88          3.20            3.6x       1.9e-5
    4000       1.40         48.17           34.3x       2.4e-5
   16000       2.97        768.30          258.6x       1.0e-4
   64000      26.57      12486.12          469.9x       1.2e-4
   ```

   The kernel works in **f32** (portable GPU compute has no reliable f64), so
   results carry single-precision error (~1e-4 rel above) — fine for direct
   summation; use the CPU path when you need f64. `GpuContext::new()` returns
   an `Err` (rather than panicking) when no adapter is available, so callers
   fall back to the CPU. Tests in `tests/gpu.rs` run only under `--features
   gpu` and skip gracefully when there's no GPU.
6. **Fast Multipole Method (FMM).** *Deliberately not started — documented
   future work.* FMM is O(n) instead of O(n log n), but it's a research-grade
   build: multipole *and* local (Taylor / spherical-harmonic) expansions, the
   M2M / M2L / L2L translation operators to move between them, and a dual-tree
   traversal driving cell-cell interactions. The M2L step in particular is
   notoriously easy to get subtly wrong, and a wrong FMM looks plausible while
   quietly giving bad forces — so a *verified* implementation is a multi-day
   effort, out of proportion to a gravity-sandbox's needs. The groundwork is
   already here (the octree carries monopole + quadrupole multipoles, i.e. the
   M2M side), so the remaining work is local expansions + translations + the
   tree-tree walk. Worth reaching for only after actually hitting Barnes-Hut's
   ceiling — which quadrupoles + rayon + Morton + the GPU path have pushed far
   past what this crate realistically needs. A dual-tree traversal (still
   O(n log n)) would be the natural first stepping stone if this is picked up.
7. ~~**Collision/merge handling.**~~ **Done.** `merge_within(bodies, dist)`
   coalesces bodies within `dist` into one, conserving mass and momentum
   (perfectly inelastic — kinetic energy is lost, as in a real merge), with
   union-find so overlapping chains collapse together. Detection is an O(n^2)
   pair scan (fine for moderate N and rare merges; a spatial hash would be the
   optimization if merges ever dominate). This is the hook for a black hole or
   planet eating something, as the original concept called for.

**Status:** items 1–5 and 7 are done. Only 6 (FMM) remains, intentionally left
as documented future work — it's a research-grade, hard-to-verify rewrite whose
O(n) payoff only matters far past what a gravity-sandbox game needs, now that
Barnes-Hut here carries quadrupoles, runs in parallel, is Morton-ordered, and
has a GPU direct-sum path.
