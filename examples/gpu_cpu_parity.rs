// Verify the GPU block-timestep path agrees with the CPU one. Both run the
// identical `step_block` scheme (same dt/rungs/eta/theta/softening) from the
// same initial conditions; the only difference is the force backend (CPU
// octree vs GPU Barnes-Hut). At matched theta the forces are nearly identical,
// so positions should track to float precision for many steps (they diverge
// only slowly, as any two backends must on a chaotic N-body system).
//
//   cargo run --release --example gpu_cpu_parity --features gpu
use barnes_hut_core::{step_block, step_block_with, Body, DVec3, Octree};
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

fn max_mean_divergence(a: &[Body], b: &[Body]) -> (f64, f64) {
    let mut max = 0.0f64;
    let mut sum = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (x.pos - y.pos).length();
        max = max.max(d);
        sum += d;
    }
    (max, sum / a.len() as f64)
}

fn main() {
    #[cfg(not(feature = "gpu"))]
    {
        eprintln!("build with --features gpu");
    }

    #[cfg(feature = "gpu")]
    {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("no GPU adapter: {e}");
                return;
            }
        };
        println!("GPU: {}", ctx.adapter_name());

        let n = 2000;
        let mut cpu = galaxy(n);
        let mut gpu = cpu.clone();

        // Direct force-model comparison at the initial state: CPU octree
        // (+quadrupoles) vs GPU bucketed Barnes-Hut, same theta. This is the
        // algorithmic gap between the two backends, independent of integration.
        {
            let tree = Octree::build(&cpu, THETA, SOFTENING, G);
            let cpu_acc: Vec<DVec3> = (0..n)
                .map(|i| tree.acceleration_at(cpu[i].pos, Some(i)))
                .collect();
            let gtree = ctx.build_bh_tree(&cpu, THETA, SOFTENING, G);
            let gpu_acc = ctx.accelerations_cached(&gtree, &cpu);
            let mut max_rel = 0.0f64;
            let mut sum_rel = 0.0f64;
            for (c, g) in cpu_acc.iter().zip(gpu_acc.iter()) {
                let rel = (*c - *g).length() / c.length().max(1e-30);
                max_rel = max_rel.max(rel);
                sum_rel += rel;
            }
            println!(
                "force model gap (CPU octree+quad vs GPU bucketed monopole), theta={THETA}:",
            );
            println!(
                "  max relative {:.3e}   mean relative {:.3e}\n",
                max_rel,
                sum_rel / n as f64
            );
        }

        // Control: an identical CPU run whose forces are perturbed by a
        // relative ~1e-6 every step — exactly what any non-bit-identical backend
        // (GPU, a different CPU build, reordered summation) does. If this tracks
        // the GPU-vs-CPU curve, the divergence is the block scheme amplifying
        // tiny force differences (rung flips), not a GPU-specific discrepancy.
        let mut cpu_ref = cpu.clone();
        let mut cpu_pert = cpu.clone();
        let mut noise_seed = 1u64;

        println!("N={n}, theta={THETA}, dt={DT}");
        println!("       GPU vs CPU                 CPU vs CPU+1e-6-force-noise (control)");
        println!("step   max|Δpos|   mean|Δpos|     max|Δpos|   mean|Δpos|");
        for step in 1..=80 {
            let gpu_force = |b: &[Body], active: &[usize]| {
                let tree = ctx.build_bh_tree(b, THETA, SOFTENING, G);
                let acc = ctx.accelerations_cached(&tree, b);
                active.iter().map(|&i| acc[i]).collect::<Vec<_>>()
            };
            step_block(&mut cpu, DT, 4, 0.2, THETA, SOFTENING, G);
            step_block_with(&mut gpu, DT, 4, 0.2, SOFTENING, gpu_force);

            step_block(&mut cpu_ref, DT, 4, 0.2, THETA, SOFTENING, G);
            step_block_with(&mut cpu_pert, DT, 4, 0.2, SOFTENING, |b, active| {
                let tree = Octree::build(b, THETA, SOFTENING, G);
                active
                    .iter()
                    .map(|&i| {
                        noise_seed = noise_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let r = (noise_seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5; // ~[-0.5,0.5]
                        tree.acceleration_at(b[i].pos, Some(i)) * (1.0 + 1e-6 * r)
                    })
                    .collect()
            });

            if step % 10 == 0 || step <= 3 {
                let (gmax, gmean) = max_mean_divergence(&cpu, &gpu);
                let (cmax, cmean) = max_mean_divergence(&cpu_ref, &cpu_pert);
                println!(
                    "{step:>4}   {gmax:>9.2e}   {gmean:>9.2e}     {cmax:>9.2e}   {cmean:>9.2e}"
                );
            }
        }
    }
}
