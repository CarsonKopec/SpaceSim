use barnes_hut_core::{
    compute_accelerations, merge_within, step, step_adaptive, step_block, total_energy, Body,
    DVec3, Octree,
};
use rand::Rng;

fn total_mass(bodies: &[Body]) -> f64 {
    bodies.iter().map(|b| b.mass).sum()
}

fn total_momentum(bodies: &[Body]) -> DVec3 {
    bodies.iter().map(|b| b.vel * b.mass).fold(DVec3::ZERO, |a, p| a + p)
}

fn direct_accelerations(bodies: &[Body], softening: f64, g: f64) -> Vec<DVec3> {
    bodies
        .iter()
        .enumerate()
        .map(|(i, bi)| {
            let mut acc = DVec3::ZERO;
            for (j, bj) in bodies.iter().enumerate() {
                if i == j {
                    continue;
                }
                let r = bj.pos - bi.pos;
                let dist_sq = r.length_squared() + softening * softening;
                let dist = dist_sq.sqrt();
                acc += r * (g * bj.mass / (dist_sq * dist));
            }
            acc
        })
        .collect()
}

fn random_bodies(n: usize, seed_scale: f64) -> Vec<Body> {
    let mut rng = rand::thread_rng();
    (0..n)
        .map(|_| {
            let pos = DVec3::new(
                rng.gen_range(-seed_scale..seed_scale),
                rng.gen_range(-seed_scale..seed_scale),
                rng.gen_range(-seed_scale..seed_scale),
            );
            let vel = DVec3::new(
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
            );
            let mass = rng.gen_range(0.1..10.0);
            Body::new(pos, vel, mass)
        })
        .collect()
}

#[test]
fn theta_zero_matches_direct_summation() {
    let bodies = random_bodies(60, 100.0);
    let softening = 1e-3;
    let g = 1.0;

    let bh_acc = compute_accelerations(&bodies, 0.0, softening, g);
    let direct_acc = direct_accelerations(&bodies, softening, g);

    for (a, b) in bh_acc.iter().zip(direct_acc.iter()) {
        let diff = (*a - *b).length();
        let scale = b.length().max(1e-9);
        assert!(
            diff / scale < 1e-9,
            "theta=0 should reproduce direct summation exactly (within fp error), got diff/scale = {}",
            diff / scale
        );
    }
}

#[test]
fn theta_half_stays_close_to_direct_summation_on_average() {
    // theta=0.5 with a truncated multipole expansion has real, expected
    // error - this isn't a bug, it's the accuracy/speed trade the theta
    // parameter controls. The right way to validate it is RMS error across
    // the whole ensemble, not the single worst pair: a few individual bodies
    // near awkward cell boundaries can have much higher error than the
    // typical case even when the approximation as a whole is working
    // correctly.
    //
    // The tree now carries quadrupole moments (roadmap #2), not just a
    // monopole per node. That drops the typical theta=0.5 RMS error from
    // ~1% (monopole-only) to well under 0.4% here; the 0.008 bound below is
    // set with margin above the worst case seen across 200 random seeds
    // (~0.0036) and would fail loudly if the quadrupole term regressed or
    // its sign flipped (a wrong sign roughly *doubles* monopole error).
    let bodies = random_bodies(200, 50.0);
    let softening = 1e-2;
    let g = 1.0;

    let bh_acc = compute_accelerations(&bodies, 0.5, softening, g);
    let direct_acc = direct_accelerations(&bodies, softening, g);

    let mut sum_sq_rel_err = 0.0;
    let mut all_finite = true;
    for (a, b) in bh_acc.iter().zip(direct_acc.iter()) {
        if !a.is_finite() || !b.is_finite() {
            all_finite = false;
        }
        let diff = (*a - *b).length();
        let scale = b.length().max(1e-6);
        let rel = diff / scale;
        sum_sq_rel_err += rel * rel;
    }
    assert!(all_finite, "all accelerations must be finite");

    let rms_rel_err = (sum_sq_rel_err / bh_acc.len() as f64).sqrt();
    assert!(
        rms_rel_err < 0.008,
        "theta=0.5 RMS relative error should be small (quadrupole ~0.2%), got {}",
        rms_rel_err
    );
}

#[test]
fn two_body_orbit_conserves_energy() {
    // A near-circular orbit: central heavy body, lighter body given
    // circular-orbit velocity at some radius.
    let g: f64 = 1.0;
    let m_central: f64 = 1000.0;
    let r: f64 = 10.0;
    let v_circular = (g * m_central / r).sqrt();

    let mut bodies = vec![
        Body::new(DVec3::ZERO, DVec3::ZERO, m_central),
        Body::new(DVec3::new(r, 0.0, 0.0), DVec3::new(0.0, v_circular, 0.0), 1.0),
    ];

    let softening = 1e-4;
    let dt = 0.01;
    let e0 = total_energy(&bodies, softening, g);

    for _ in 0..5000 {
        step(&mut bodies, dt, 0.0, softening, g);
    }

    let e1 = total_energy(&bodies, softening, g);
    let rel_drift = ((e1 - e0) / e0).abs();
    assert!(
        rel_drift < 0.01,
        "energy should stay roughly conserved over 5000 steps, got relative drift {}",
        rel_drift
    );
}

#[test]
fn adaptive_step_stays_stable_and_actually_adapts() {
    // Eccentric orbit: body placed at apoapsis r=10 with a tangential speed
    // (3.0) well below circular (~10), so it plunges to a tight perihelion
    // where |a| is ~20x larger. The adaptive stepper should (a) shrink dt
    // sharply through perihelion and grow it again near apoapsis, and (b)
    // keep total energy bounded across many orbits despite the variable step.
    //
    // Note: this is the *global* adaptive stepper, so it does not beat a
    // well-chosen fixed dt on energy conservation (variable-dt leapfrog isn't
    // time-symmetric) — its value is auto-picking a safe dt without hand
    // tuning. The real "don't over-resolve slow bodies" payoff needs per-body
    // block timesteps, which this crate does not yet implement.
    let g = 1.0;
    let softening = 0.1;
    let mut bodies = vec![
        Body::new(DVec3::ZERO, DVec3::ZERO, 1000.0),
        Body::new(DVec3::new(10.0, 0.0, 0.0), DVec3::new(0.0, 3.0, 0.0), 1.0),
    ];

    let e0 = total_energy(&bodies, softening, g);
    let (mut t, mut steps) = (0.0f64, 0u32);
    let (mut dt_min, mut dt_max) = (f64::INFINITY, 0.0f64);
    while t < 100.0 {
        let dt = step_adaptive(&mut bodies, 0.05, 0.05, 0.0, softening, g);
        dt_min = dt_min.min(dt);
        dt_max = dt_max.max(dt);
        t += dt;
        steps += 1;
        assert!(steps < 5_000_000, "adaptive stepper made no progress");
    }
    let rel_drift = ((total_energy(&bodies, softening, g) - e0) / e0).abs();

    assert!(
        dt_max / dt_min > 3.0,
        "dt should adapt substantially over an eccentric orbit, got ratio {}",
        dt_max / dt_min
    );
    assert!(
        rel_drift < 0.01,
        "adaptive stepping should keep energy bounded, got relative drift {}",
        rel_drift
    );
}

#[test]
fn merge_conserves_mass_momentum_and_com() {
    // Two bodies well within the merge distance become one, carrying the sum
    // of the masses, the total momentum, and the mass-weighted position.
    let mut bodies = vec![
        Body::new(DVec3::new(0.0, 0.0, 0.0), DVec3::new(1.0, 0.0, 0.0), 2.0),
        Body::new(DVec3::new(0.1, 0.0, 0.0), DVec3::new(0.0, 4.0, 0.0), 6.0),
    ];
    let m0 = total_mass(&bodies);
    let p0 = total_momentum(&bodies);

    let removed = merge_within(&mut bodies, 0.5);

    assert_eq!(removed, 1);
    assert_eq!(bodies.len(), 1);
    assert!((total_mass(&bodies) - m0).abs() < 1e-12);
    assert!((total_momentum(&bodies) - p0).length() < 1e-12);
    // COM of the two inputs: (2*0 + 6*0.1)/8 = 0.075 on x.
    assert!((bodies[0].pos.x - 0.075).abs() < 1e-12);
    // COM velocity: (2*(1,0,0) + 6*(0,4,0))/8 = (0.25, 3.0, 0).
    assert!((bodies[0].vel - DVec3::new(0.25, 3.0, 0.0)).length() < 1e-12);
}

#[test]
fn merge_collapses_transitive_chains() {
    // A-B and B-C each overlap, but A and C are further apart than the merge
    // distance. Union-find should still collapse all three into one body.
    let mut bodies = vec![
        Body::new(DVec3::new(0.0, 0.0, 0.0), DVec3::ZERO, 1.0),
        Body::new(DVec3::new(0.4, 0.0, 0.0), DVec3::ZERO, 1.0),
        Body::new(DVec3::new(0.8, 0.0, 0.0), DVec3::ZERO, 1.0),
    ];
    let removed = merge_within(&mut bodies, 0.5);
    assert_eq!(removed, 2);
    assert_eq!(bodies.len(), 1);
    assert!((bodies[0].mass - 3.0).abs() < 1e-12);
    // COM sits at the middle body.
    assert!((bodies[0].pos.x - 0.4).abs() < 1e-12);
}

#[test]
fn merge_leaves_well_separated_bodies_untouched() {
    let original = random_bodies(50, 1000.0); // spread over a huge volume
    let mut bodies = original.clone();
    let removed = merge_within(&mut bodies, 0.01); // tiny threshold
    assert_eq!(removed, 0);
    assert_eq!(bodies.len(), original.len());
}

#[test]
fn merge_conserves_totals_on_a_dense_cloud() {
    // A tight cloud with a threshold large enough to trigger many merges;
    // total mass and momentum must be invariant regardless of how bodies
    // group.
    let bodies_src = random_bodies(400, 2.0);
    let mut bodies = bodies_src.clone();
    let m0 = total_mass(&bodies);
    let p0 = total_momentum(&bodies);

    let removed = merge_within(&mut bodies, 0.3);

    assert!(removed > 0, "expected some merges in a dense cloud");
    assert!(bodies.len() + removed == bodies_src.len());
    assert!((total_mass(&bodies) - m0).abs() < 1e-9);
    assert!((total_momentum(&bodies) - p0).length() < 1e-9);
}

#[test]
fn block_step_with_max_rung_zero_equals_one_verlet_step() {
    // With max_rung=0 every body is forced onto the coarsest rung, so the
    // base step isn't subdivided: block stepping degenerates to exactly one
    // velocity-Verlet `step`. They must agree to floating-point precision.
    let bodies = random_bodies(120, 60.0);
    let (theta, softening, g, dt) = (0.5, 1e-2, 1.0, 0.01);

    let mut a = bodies.clone();
    step(&mut a, dt, theta, softening, g);

    let mut b = bodies.clone();
    let stats = step_block(&mut b, dt, 0, 0.05, theta, softening, g);
    assert_eq!(stats.sub_steps, 1);

    for (ba, bb) in a.iter().zip(b.iter()) {
        assert!((ba.pos - bb.pos).length() < 1e-9, "position mismatch vs plain step");
        assert!((ba.vel - bb.vel).length() < 1e-9, "velocity mismatch vs plain step");
    }
}

#[test]
fn block_step_conserves_energy_on_eccentric_orbit() {
    // Heavy central body (tiny acceleration → coarse rung) and a light body
    // plunging to a tight perihelion (large acceleration → fine rung): rungs
    // are genuinely mixed. Block stepping keeps energy bounded across many
    // orbits (looser than uniform fine stepping — that's the accepted trade
    // for concentrating work where it's needed).
    let (g, softening) = (1.0, 0.1);
    let mut bodies = vec![
        Body::new(DVec3::ZERO, DVec3::ZERO, 1000.0),
        Body::new(DVec3::new(10.0, 0.0, 0.0), DVec3::new(0.0, 3.0, 0.0), 1.0),
    ];
    let e0 = total_energy(&bodies, softening, g);

    let mut finest = 1u64;
    for _ in 0..1000 {
        let s = step_block(&mut bodies, 0.05, 12, 0.05, 0.0, softening, g);
        finest = finest.max(s.sub_steps);
    }
    let drift = ((total_energy(&bodies, softening, g) - e0) / e0).abs();

    assert!(finest > 1, "expected the plunging body to force a finer rung");
    assert!(
        drift < 0.01,
        "block stepping should keep energy bounded, got drift {drift}"
    );
}

#[test]
fn block_step_saves_force_evals_on_a_clustered_system() {
    // A cloud of slow, far-apart bodies plus one tight, fast pair. The pair
    // lands on a fine rung and the cloud on coarse rungs, so the number of
    // force evaluations comes in far under uniform finest-rung stepping —
    // the whole point of block timesteps (and exactly what a *global*
    // adaptive dt cannot achieve).
    let (g, softening) = (1.0, 0.1);
    let mut bodies: Vec<Body> = (0..200)
        .map(|i| {
            let a = i as f64 * 0.1;
            Body::new(DVec3::new(a.cos() * 50.0, a.sin() * 50.0, 0.0), DVec3::ZERO, 1.0)
        })
        .collect();
    bodies.push(Body::new(DVec3::new(-0.15, 0.0, 0.0), DVec3::new(0.0, 40.0, 0.0), 500.0));
    bodies.push(Body::new(DVec3::new(0.15, 0.0, 0.0), DVec3::new(0.0, -40.0, 0.0), 500.0));

    let s = step_block(&mut bodies, 0.05, 12, 0.05, 0.5, softening, g);

    assert!(s.sub_steps > 1, "tight pair should force sub-stepping");
    let uniform = bodies.len() as u64 * s.sub_steps;
    assert!(
        s.force_evals * 5 < uniform,
        "expected >5x force-eval savings, got {} vs uniform {}",
        s.force_evals,
        uniform
    );
}

#[test]
fn empty_and_single_body_dont_panic() {
    let empty: Vec<Body> = vec![];
    let _ = compute_accelerations(&empty, 0.5, 1e-3, 1.0);

    let one = vec![Body::new(DVec3::ZERO, DVec3::ZERO, 5.0)];
    let acc = compute_accelerations(&one, 0.5, 1e-3, 1.0);
    assert_eq!(acc[0], DVec3::ZERO);
}

#[test]
fn morton_ordered_query_scatters_back_to_original_indices() {
    // `Octree::accelerations` issues queries in Morton order and scatters the
    // results back into the caller's body order. This checks that permutation
    // is exact: it must match querying each body individually in array order
    // via `acceleration_at`. A bug in the scatter would silently hand body i
    // the acceleration computed for some other body.
    let bodies = random_bodies(300, 100.0);
    let (softening, g) = (1e-3, 1.0);
    let tree = Octree::build(&bodies, 0.5, softening, g);

    let batched = compute_accelerations(&bodies, 0.5, softening, g);
    for (i, b) in bodies.iter().enumerate() {
        let individual = tree.acceleration_at(b.pos, Some(i));
        assert!(
            (batched[i] - individual).length() < 1e-12,
            "body {i}: batched Morton-ordered result disagrees with direct query"
        );
    }
}

#[test]
fn tree_node_count_is_reasonable() {
    let bodies = random_bodies(500, 100.0);
    let tree = Octree::build(&bodies, 0.5, 1e-3, 1.0);
    // Sanity check more than a strict bound: shouldn't be wildly more nodes
    // than a small multiple of body count for a well-spread cloud.
    assert!(tree.node_count() < bodies.len() * 20);
}
