// How fast does temporal tree reuse heat the galaxy? Run the GPU leapfrog with
// the tree rebuilt every `interval` steps and traversed with current positions
// in between, and report energy drift dE/E over time for several intervals.
// Stale node centers-of-mass lag the rotating mass distribution, which pumps
// energy in — this quantifies the tradeoff so we can pick a rebuild cadence.
//
//   cargo run --release --example reuse_energy --features gpu
use barnes_hut_core::{total_energy, Body, DVec3};
#[cfg(feature = "gpu")]
use barnes_hut_core::GpuContext;

const G: f64 = 1.0;
const SOFTENING: f64 = 0.6;
const THETA: f64 = 0.6;
const DT: f64 = 0.02;

fn galaxy(n: usize) -> Vec<Body> {
    let mut seed = 0x5eed_1234u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let central = 20_000.0;
    let mut bodies = vec![Body::new(DVec3::ZERO, DVec3::ZERO, central)];
    for _ in 1..n {
        let r = 6.0 + 54.0 * rnd().sqrt();
        let a = rnd() * std::f64::consts::TAU;
        let (sa, ca) = a.sin_cos();
        let z = (rnd() - 0.5) * 2.0;
        let v = (G * central / r).sqrt() * (0.9 + 0.1 * rnd());
        bodies.push(Body::new(
            DVec3::new(r * ca, z, r * sa),
            DVec3::new(-sa * v, 0.0, ca * v),
            0.2 + rnd() * 0.8,
        ));
    }
    bodies
}

fn main() {
    #[cfg(not(feature = "gpu"))]
    eprintln!("build with --features gpu");

    #[cfg(feature = "gpu")]
    {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("no GPU adapter: {e}");
                return;
            }
        };
        let n = 100_000;
        let steps = 600;
        let interval = 4u32; // low staleness; isolate the softening effect
        let base = galaxy(n);
        let e0 = total_energy(&base, SOFTENING, G);
        println!("N={n}, dt={DT}, theta={THETA}, rebuild every {interval}, {steps} steps");
        println!("dE/E as a function of softening (encounter-smoothing scale):");
        println!("soften   step150   step300   step450   step600");

        for softening in [0.6f64, 1.2, 2.0, 3.0, 4.0] {
            let mut b = base.clone();
            let mut tree = ctx.build_bh_tree(&b, THETA, softening, G);
            let mut acc = ctx.accelerations_cached(&tree, &b);
            let mut since = 0u32;
            let mut row = format!("{softening:>5.1}   ");
            for step in 1..=steps {
                if since >= interval {
                    tree = ctx.build_bh_tree(&b, THETA, softening, G);
                    since = 0;
                }
                since += 1;
                // KDK leapfrog against the (possibly stale) tree.
                for (bd, a) in b.iter_mut().zip(acc.iter()) {
                    bd.vel += *a * (0.5 * DT);
                }
                for bd in b.iter_mut() {
                    bd.pos += bd.vel * DT;
                }
                acc = ctx.accelerations_cached(&tree, &b);
                for (bd, a) in b.iter_mut().zip(acc.iter()) {
                    bd.vel += *a * (0.5 * DT);
                }
                if step % 150 == 0 {
                    let de = (total_energy(&b, softening, G) - e0) / e0.abs();
                    row.push_str(&format!("{de:+8.3}  "));
                }
            }
            println!("{row}");
        }
    }
}
