use crate::body::Body;
use crate::octree::Octree;
use glam::DVec3;

/// Computes the gravitational acceleration on every body.
///
/// The tree *build* is sequential, but once it exists each body's force query
/// is a read-only, independent traversal of `&tree` — so with the `parallel`
/// feature (on by default) `Octree::accelerations` fans the queries out
/// across a rayon thread pool (roadmap item #1: the biggest speedup for the
/// least code, since force evaluation is the O(n log n) part that dominates at
/// scale). It also issues those queries in Morton order for cache locality
/// (roadmap item #4).
pub fn compute_accelerations(bodies: &[Body], theta: f64, softening: f64, g: f64) -> Vec<DVec3> {
    Octree::build(bodies, theta, softening, g).accelerations(bodies)
}

/// Advances the system by one timestep using velocity Verlet.
///
/// This conserves energy far better than semi-implicit Euler over long
/// runs, which matters a lot here — a leaky integrator makes orbits slowly
/// spiral in or fly apart even when nothing "wrong" is happening physically.
/// The cost is building the tree twice per step (once at the old positions,
/// once at the new ones); that's inherent to velocity Verlet, not something
/// worth trying to optimize away.
pub fn step(bodies: &mut [Body], dt: f64, theta: f64, softening: f64, g: f64) {
    let acc_old = compute_accelerations(bodies, theta, softening, g);

    for (b, a) in bodies.iter_mut().zip(acc_old.iter()) {
        b.pos += b.vel * dt + 0.5 * *a * dt * dt;
    }

    let acc_new = compute_accelerations(bodies, theta, softening, g);

    for ((b, a_old), a_new) in bodies.iter_mut().zip(acc_old.iter()).zip(acc_new.iter()) {
        b.vel += 0.5 * (*a_old + *a_new) * dt;
    }
}

/// Picks a global timestep from the current acceleration field using the
/// standard softening-based stability criterion `dt = eta * sqrt(soft/|a|)`,
/// taken over the *most strongly accelerated* body so the whole system stays
/// resolved through the tightest encounter.
///
/// `eta` is a dimensionless accuracy knob (smaller = smaller steps = more
/// accurate/slower); ~0.01–0.05 is a typical range. Returns `dt_max` when the
/// system is quiescent (no body is accelerating), so a drifting, force-free
/// cloud doesn't ask for an infinite step.
pub fn recommended_timestep(accelerations: &[DVec3], eta: f64, softening: f64, dt_max: f64) -> f64 {
    let mut dt = dt_max;
    for a in accelerations {
        let amag = a.length();
        if amag > 0.0 {
            dt = dt.min(eta * (softening / amag).sqrt());
        }
    }
    dt
}

/// Like [`step`], but chooses the timestep adaptively from the acceleration
/// field instead of taking a fixed `dt`, and returns the `dt` actually used
/// (so the caller can accumulate simulation time). A single global dt is
/// shared by every body, which keeps the velocity-Verlet update intact —
/// this is the safe, energy-preserving flavor of roadmap item #3. It adapts
/// the step to the closest encounter in the system (e.g. shrinking sharply as
/// a body whips through perihelion) without the bookkeeping of true per-body
/// block timesteps.
///
/// `dt_max` caps the step when forces are weak; `eta` controls accuracy (see
/// [`recommended_timestep`]).
pub fn step_adaptive(
    bodies: &mut [Body],
    eta: f64,
    dt_max: f64,
    theta: f64,
    softening: f64,
    g: f64,
) -> f64 {
    let acc_old = compute_accelerations(bodies, theta, softening, g);
    let dt = recommended_timestep(&acc_old, eta, softening, dt_max);

    for (b, a) in bodies.iter_mut().zip(acc_old.iter()) {
        b.pos += b.vel * dt + 0.5 * *a * dt * dt;
    }

    let acc_new = compute_accelerations(bodies, theta, softening, g);

    for ((b, a_old), a_new) in bodies.iter_mut().zip(acc_old.iter()).zip(acc_new.iter()) {
        b.vel += 0.5 * (*a_old + *a_new) * dt;
    }
    dt
}

/// Total gravitational potential energy of the system (direct O(n^2), used
/// only for tests/diagnostics — not something you'd call every frame).
pub fn potential_energy(bodies: &[Body], softening: f64, g: f64) -> f64 {
    let mut pe = 0.0;
    for i in 0..bodies.len() {
        for j in (i + 1)..bodies.len() {
            let r = bodies[j].pos - bodies[i].pos;
            let dist = (r.length_squared() + softening * softening).sqrt();
            pe -= g * bodies[i].mass * bodies[j].mass / dist;
        }
    }
    pe
}

pub fn total_energy(bodies: &[Body], softening: f64, g: f64) -> f64 {
    let ke: f64 = bodies.iter().map(|b| b.kinetic_energy()).sum();
    ke + potential_energy(bodies, softening, g)
}
