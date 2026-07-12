// Does plain fixed-dt GPU leapfrog conserve energy as well as CPU block
// timesteps, now that the self-force bug is fixed? If so, GPU mode can use the
// cheap leapfrog (2 GPU dispatches/frame) at all N instead of block stepping
// (~16 dispatches/frame), which is slow and stuttery at small N.
//
//   cargo run --release --example gpu_energy --features gpu
use barnes_hut_core::{step_block, total_energy, Body, DVec3};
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
        let n = 3000;
        let mut cpu = galaxy(n);
        let mut leap = cpu.clone();
        let e0 = total_energy(&cpu, SOFTENING, G);
        println!("N={n}, dt={DT}, theta={THETA}, E0={e0:.3e}");
        println!("step     CPU block dE/E     GPU leapfrog dE/E");

        let gpu_all = |b: &[Body]| {
            let tree = ctx.build_bh_tree(b, THETA, SOFTENING, G);
            ctx.accelerations_cached(&tree, b)
        };
        // Prime the leapfrog acceleration.
        let mut acc = gpu_all(&leap);
        for step in 1..=3000 {
            step_block(&mut cpu, DT, 4, 0.2, THETA, SOFTENING, G);

            // KDK leapfrog with a fresh tree each step.
            for (b, a) in leap.iter_mut().zip(acc.iter()) {
                b.vel += *a * (0.5 * DT);
            }
            for b in leap.iter_mut() {
                b.pos += b.vel * DT;
            }
            acc = gpu_all(&leap);
            for (b, a) in leap.iter_mut().zip(acc.iter()) {
                b.vel += *a * (0.5 * DT);
            }

            if step % 500 == 0 {
                let de = |b: &[Body]| (total_energy(b, SOFTENING, G) - e0) / e0.abs();
                println!("{step:>4}     {:+.4}            {:+.4}", de(&cpu), de(&leap));
            }
        }
    }
}
