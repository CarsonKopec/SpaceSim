use barnes_hut_core::{compute_accelerations, Body, DVec3};
use rand::Rng;
use std::hint::black_box;
use std::time::Instant;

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

fn random_bodies(n: usize) -> Vec<Body> {
    let mut rng = rand::thread_rng();
    (0..n)
        .map(|_| {
            let pos = DVec3::new(
                rng.gen_range(-500.0..500.0),
                rng.gen_range(-500.0..500.0),
                rng.gen_range(-500.0..500.0),
            );
            Body::new(pos, DVec3::ZERO, rng.gen_range(0.1..10.0))
        })
        .collect()
}

fn main() {
    println!("{:>8} {:>14} {:>14} {:>10}", "N", "direct (ms)", "barnes-hut (ms)", "speedup");
    for &n in &[100usize, 500, 1000, 2000, 4000, 8000] {
        let bodies = random_bodies(n);

        // black_box the inputs and results so the optimizer can't hoist or
        // dead-code-eliminate the work we're trying to time (with LTO on,
        // an unused result gets dropped entirely and reads as 0.00 ms).
        let t0 = Instant::now();
        let direct = direct_accelerations(black_box(&bodies), 1e-2, 1.0);
        black_box(&direct);
        let direct_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let bh = compute_accelerations(black_box(&bodies), 0.5, 1e-2, 1.0);
        black_box(&bh);
        let bh_ms = t1.elapsed().as_secs_f64() * 1000.0;

        println!(
            "{:>8} {:>14.2} {:>14.2} {:>9.1}x",
            n,
            direct_ms,
            bh_ms,
            direct_ms / bh_ms
        );
    }
}
