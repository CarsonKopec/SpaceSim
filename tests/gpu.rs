// GPU tests, only compiled with `--features gpu`. They skip gracefully (pass
// with a printed note) when no GPU adapter is available, so they don't fail on
// headless CI while still validating real hardware when it's present.
#![cfg(feature = "gpu")]

use barnes_hut_core::{Body, DVec3, GpuContext};

fn cpu_direct(bodies: &[Body], softening: f64, g: f64) -> Vec<DVec3> {
    bodies
        .iter()
        .enumerate()
        .map(|(i, bi)| {
            let mut a = DVec3::ZERO;
            for (j, bj) in bodies.iter().enumerate() {
                if i == j {
                    continue;
                }
                let r = bj.pos - bi.pos;
                let d2 = r.length_squared() + softening * softening;
                a += r * (g * bj.mass / (d2 * d2.sqrt()));
            }
            a
        })
        .collect()
}

#[test]
fn gpu_direct_matches_cpu_within_f32_precision() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("no GPU adapter ({e}); skipping GPU test");
            return;
        }
    };

    let (softening, g) = (1e-2, 1.0);
    let mut s = 999u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f64 / (1u64 << 31) as f64) - 1.0
    };
    let bodies: Vec<Body> = (0..1500)
        .map(|_| {
            Body::new(
                DVec3::new(rnd() * 200.0, rnd() * 200.0, rnd() * 200.0),
                DVec3::ZERO,
                (rnd() + 1.5) * 3.0,
            )
        })
        .collect();

    let gpu = ctx.accelerations(&bodies, softening, g);
    let cpu = cpu_direct(&bodies, softening, g);
    assert_eq!(gpu.len(), cpu.len());

    let mut max_rel = 0.0f64;
    for (a, b) in gpu.iter().zip(cpu.iter()) {
        assert!(a.is_finite(), "GPU produced a non-finite acceleration");
        max_rel = max_rel.max((*a - *b).length() / b.length().max(1e-6));
    }
    // f32 accumulation over ~1500 terms: expect ~1e-4, allow generous margin.
    assert!(
        max_rel < 5e-3,
        "GPU f32 result should track CPU f64 to ~f32 precision, got max rel err {max_rel}"
    );
}

fn random_bodies(n: usize, seed: u64, scale: f64) -> Vec<Body> {
    let mut s = seed;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f64 / (1u64 << 31) as f64) - 1.0
    };
    (0..n)
        .map(|_| {
            Body::new(
                DVec3::new(rnd() * scale, rnd() * scale, rnd() * scale),
                DVec3::ZERO,
                (rnd() + 1.5) * 3.0,
            )
        })
        .collect()
}

#[test]
fn gpu_bh_theta_zero_matches_direct_summation() {
    // At theta=0 the GPU Barnes-Hut traversal must descend to every leaf, so it
    // reproduces direct summation exactly (within f32). This is the cheapest,
    // strongest correctness check on the traversal + tree flattening.
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("no GPU adapter ({e}); skipping");
            return;
        }
    };
    let (softening, g) = (1e-2, 1.0);
    let bodies = random_bodies(2000, 4242, 300.0);

    let bh = ctx.accelerations_bh(&bodies, 0.0, softening, g);
    let direct = cpu_direct(&bodies, softening, g);

    let mut max_rel = 0.0f64;
    for (a, b) in bh.iter().zip(direct.iter()) {
        assert!(a.is_finite(), "GPU BH produced a non-finite acceleration");
        max_rel = max_rel.max((*a - *b).length() / b.length().max(1e-6));
    }
    assert!(
        max_rel < 5e-3,
        "theta=0 GPU BH should equal direct summation (f32), got max rel err {max_rel}"
    );
}

#[test]
fn gpu_bh_theta_half_is_close_to_direct() {
    // At theta=0.5 the monopole traversal has real, bounded approximation error
    // (no quadrupole on the GPU). Check the RMS relative error is small.
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(_) => return,
    };
    let (softening, g) = (1e-2, 1.0);
    let bodies = random_bodies(3000, 77, 300.0);

    let bh = ctx.accelerations_bh(&bodies, 0.5, softening, g);
    let direct = cpu_direct(&bodies, softening, g);

    let mut sum_sq = 0.0;
    for (a, b) in bh.iter().zip(direct.iter()) {
        assert!(a.is_finite());
        let rel = (*a - *b).length() / b.length().max(1e-6);
        sum_sq += rel * rel;
    }
    let rms = (sum_sq / bh.len() as f64).sqrt();
    assert!(
        rms < 0.03,
        "theta=0.5 monopole GPU BH RMS error should be small, got {rms}"
    );
}

#[test]
fn gpu_bh_massive_central_body_has_no_self_force() {
    // Regression: a heavy body sitting at the domain center (a galactic core)
    // must not feel its own mass. The traversal used to (a) monopole-approximate
    // a leaf that contained the querying body and (b) mis-sort a body exactly on
    // a cell-center plane into a cell that didn't contain it — either way the
    // core felt a huge spurious self-force (~1e4 vs ~0) and launched the whole
    // system. theta=0 can't catch this (it opens every node); theta>0 with a
    // big mass ratio does. Check against direct summation.
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("no GPU adapter ({e}); skipping");
            return;
        }
    };
    let (softening, g) = (0.6, 1.0);

    let mut s = 0x5eed_1234u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    // Central 20000-mass body at the exact center, plus a light disk around it.
    let mut bodies = vec![Body::new(DVec3::ZERO, DVec3::ZERO, 20_000.0)];
    for _ in 0..3000 {
        let r = 6.0 + 54.0 * rnd().sqrt();
        let a = rnd() * std::f64::consts::TAU;
        bodies.push(Body::new(
            DVec3::new(r * a.cos(), (rnd() - 0.5) * 2.0, r * a.sin()),
            DVec3::ZERO,
            0.2 + rnd() * 0.8,
        ));
    }

    let bh = ctx.accelerations_bh(&bodies, 0.6, softening, g);
    let direct = cpu_direct(&bodies, softening, g);

    // The central body feels a near-zero net force by symmetry; the buggy path
    // gave it ~1e4. Assert it stays small in absolute terms.
    assert!(
        bh[0].length() < 1.0,
        "central body should feel ~no net force, got |a| = {}",
        bh[0].length()
    );

    // And every body should track direct summation within monopole tolerance —
    // no body should have an order-of-magnitude wrong force.
    let mut max_rel = 0.0f64;
    for (a, d) in bh.iter().zip(direct.iter()) {
        assert!(a.is_finite());
        max_rel = max_rel.max((*a - *d).length() / d.length().max(1e-6));
    }
    assert!(
        max_rel < 0.2,
        "max relative force error with a massive core should be small, got {max_rel}"
    );
}

#[test]
fn gpu_handles_empty_and_single() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(_) => return,
    };
    assert!(ctx.accelerations(&[], 1e-2, 1.0).is_empty());
    assert!(ctx.accelerations_bh(&[], 0.5, 1e-2, 1.0).is_empty());
    let one = vec![Body::new(DVec3::ZERO, DVec3::ZERO, 5.0)];
    let a = ctx.accelerations(&one, 1e-2, 1.0);
    assert_eq!(a.len(), 1);
    assert!(a[0].length() < 1e-6, "a lone body feels no force");
}
