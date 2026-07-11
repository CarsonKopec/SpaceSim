use crate::body::Body;
use crate::octree::Octree;
use glam::DVec3;

/// Diagnostics returned by [`step_block`], mostly so tests and tuning can see
/// that the block scheme actually did less work than uniform fine stepping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockStats {
    /// Number of sub-steps the base step was divided into (`2^max_rung_used`).
    pub sub_steps: u64,
    /// Total per-body force queries issued across the whole base step. Uniform
    /// stepping at the finest rung would cost `n * sub_steps`; the whole point
    /// of block stepping is to come in well under that.
    pub force_evals: u64,
    /// How many bodies landed on each rung (index = rung, 0 = coarsest).
    pub rung_population: [u32; MAX_RUNGS],
}

/// Hard cap on rung count. `2^(MAX_RUNGS-1)` sub-steps at the finest rung is
/// already 32768 — far past anything a sane `dt_max`/`eta` pairing produces —
/// and it bounds the `period` shifts safely.
pub const MAX_RUNGS: usize = 16;

/// Advances the whole system by one base step `dt_max` using **per-body block
/// timesteps** — roadmap item #3, the real thing (as opposed to the single
/// global adaptive dt of [`crate::step_adaptive`]).
///
/// Each body is placed on a power-of-two rung from its acceleration: a body in
/// a tight encounter gets `dt = dt_max / 2^r` for large `r`, while a far-apart
/// slow body stays on `dt = dt_max`. The base step is diced into
/// `2^max_rung` sub-steps; **every** body drifts each sub-step (so positions
/// are always current and forces are correct), but a body's velocity is only
/// kicked — and its force only recomputed — at the boundaries of *its own*
/// timestep. Slow bodies are therefore integrated a handful of times per base
/// step instead of thousands, which is exactly the waste a single global dt
/// (adaptive or not) could not avoid.
///
/// Integrator is kick-drift-kick leapfrog per body, so each body follows a
/// standard velocity-Verlet trajectory at its own cadence; rungs are fixed for
/// the duration of the base step and re-derived on the next call.
///
/// `eta` controls rung selection (smaller → finer steps, same knob as
/// [`crate::recommended_timestep`]); `max_rung` caps how fine (clamped to
/// `MAX_RUNGS-1`). Returns [`BlockStats`] for the step.
pub fn step_block(
    bodies: &mut [Body],
    dt_max: f64,
    max_rung: u32,
    eta: f64,
    theta: f64,
    softening: f64,
    g: f64,
) -> BlockStats {
    // The CPU force backend: build an octree at the current positions and query
    // the active subset against it.
    step_block_with(bodies, dt_max, max_rung, eta, softening, |b, active| {
        let tree = Octree::build(b, theta, softening, g);
        accelerations_of(&tree, b, active)
    })
}

/// Like [`step_block`], but with a caller-supplied force backend
/// `forces(bodies, active) -> accelerations` — one acceleration per index in
/// `active`, in order, evaluated against the bodies' *current* positions. The
/// initial full-system evaluation is a call with `active == 0..n`.
///
/// This exists so a GPU (or any other) backend can drive the exact same
/// block-timestep scheme the CPU path uses — same rung selection, same
/// kick-drift-kick cadence — so the two modes agree to within the backends'
/// floating-point differences. `softening` is still needed here for rung
/// selection (it sets the acceleration→timestep scale).
pub fn step_block_with(
    bodies: &mut [Body],
    dt_max: f64,
    max_rung: u32,
    eta: f64,
    softening: f64,
    mut forces: impl FnMut(&[Body], &[usize]) -> Vec<DVec3>,
) -> BlockStats {
    let n = bodies.len();
    let mut stats = BlockStats::default();
    if n == 0 {
        stats.sub_steps = 1;
        return stats;
    }
    let max_rung = (max_rung as usize).min(MAX_RUNGS - 1) as u32;

    // 1. One full-system force evaluation to place bodies on rungs.
    let all: Vec<usize> = (0..n).collect();
    let mut acc = forces(bodies, &all);
    stats.force_evals += n as u64;

    let mut rung = vec![0u32; n];
    for (i, a) in acc.iter().enumerate() {
        let r = rung_for(a.length(), dt_max, eta, softening, max_rung);
        rung[i] = r;
        stats.rung_population[r as usize] += 1;
    }
    let rmax = *rung.iter().max().unwrap();
    let n_sub: u64 = 1 << rmax;
    let dt_min = dt_max / n_sub as f64;
    stats.sub_steps = n_sub;

    // Per-body timestep and sub-step period (how many fine steps between this
    // body's kicks): period_i = 2^(rmax - rung_i).
    let dt_i: Vec<f64> = rung.iter().map(|&r| dt_max / (1u64 << r) as f64).collect();
    let period: Vec<u64> = rung.iter().map(|&r| 1u64 << (rmax - r)).collect();

    // 2. Opening half-kick for every body (all bodies start a step at t=0).
    for (b, (a, dt)) in bodies.iter_mut().zip(acc.iter().zip(dt_i.iter())) {
        b.vel += 0.5 * *a * *dt;
    }

    // 3. Sub-step loop. Positions drift on the fine grid; velocities are
    //    kicked only at each body's own step boundaries.
    for step in 1..=n_sub {
        for b in bodies.iter_mut() {
            b.pos += b.vel * dt_min;
        }

        let active: Vec<usize> = (0..n).filter(|&i| step % period[i] == 0).collect();
        if active.is_empty() {
            continue;
        }

        // Recompute force only for the active bodies, against their current
        // (drifted) positions, via the caller's backend.
        let active_acc = forces(bodies, &active);
        stats.force_evals += active.len() as u64;

        let is_final = step == n_sub;
        for (idx, &i) in active.iter().enumerate() {
            acc[i] = active_acc[idx];
            // Interior boundary: closing half-kick of the finishing step plus
            // opening half-kick of the next = one full kick. Final boundary:
            // closing half-kick only (no new step opens).
            let factor = if is_final { 0.5 } else { 1.0 };
            bodies[i].vel += factor * acc[i] * dt_i[i];
        }
    }

    stats
}

/// Rung for a body: the smallest `r` (coarsest step) such that
/// `dt_max / 2^r <= eta * sqrt(softening / |a|)`, clamped to `[0, max_rung]`.
fn rung_for(a_mag: f64, dt_max: f64, eta: f64, softening: f64, max_rung: u32) -> u32 {
    if a_mag <= 0.0 {
        return 0; // no force → coarsest step is fine
    }
    let desired = eta * (softening / a_mag).sqrt();
    if desired >= dt_max {
        return 0;
    }
    // 2^r >= dt_max / desired  ->  r = ceil(log2(dt_max / desired)).
    let r = (dt_max / desired).log2().ceil();
    (r as u32).min(max_rung)
}

/// Accelerations for a subset of bodies against an already-built tree, in
/// parallel under the `parallel` feature. Mirrors [`Octree::accelerations`]
/// but only for the `indices` given.
fn accelerations_of(tree: &Octree, bodies: &[Body], indices: &[usize]) -> Vec<DVec3> {
    let query = |&i: &usize| tree.acceleration_at(bodies[i].pos, Some(i));
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        indices.par_iter().map(query).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        indices.iter().map(query).collect()
    }
}
