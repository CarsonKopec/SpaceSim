// Verify the GPU-resident leapfrog (positions/velocities live in VRAM, stepped
// by a GPU integrate kernel) against the existing CPU-marshaled GPU path
// (accelerations read back each step, kick/drift on the CPU in f64). Both use
// the same GPU Barnes-Hut forces and the same tree-reuse cadence, so they should
// track closely; the resident path integrates in f32, so a slow divergence and a
// slightly larger energy drift are expected — we check both stay small.
//
//   cargo run --release --example gpu_resident --features gpu
use barnes_hut_core::{total_energy, Body, DVec3};
#[cfg(feature = "gpu")]
use barnes_hut_core::GpuContext;

const G: f64 = 1.0;
const SOFTENING: f64 = 0.6;
const THETA: f64 = 0.6;
const DT: f64 = 0.02;
const REBUILD: u32 = 16;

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

#[cfg(feature = "gpu")]
fn half_kick(bodies: &mut [Body], acc: &[DVec3]) {
    for (b, a) in bodies.iter_mut().zip(acc.iter()) {
        b.vel += *a * (0.5 * DT);
    }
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
        let n = 50_000;

        // --- CPU-marshaled path (reference): the current renderer scheme. ---
        let mut cpu = galaxy(n);
        let mut cpu_tree = ctx.build_bh_tree(&cpu, THETA, SOFTENING, G);
        let mut cpu_acc = ctx.accelerations_cached(&cpu_tree, &cpu);
        let mut since = 0u32;

        // --- GPU-resident path. ---
        let mut res = galaxy(n); // identical ICs; only used to sync on rebuild
        let mut res_tree = ctx.build_bh_tree(&res, THETA, SOFTENING, G);
        let resident = ctx.resident_new(&res_tree, &res, DT);
        let mut res_since = 0u32;

        let e0 = total_energy(&cpu, SOFTENING, G);
        println!("N={n}, dt={DT}, theta={THETA}, rebuild every {REBUILD}, E0={e0:.4e}");
        println!("step   max|Δpos|   CPU dE/E    resident dE/E");

        for step in 1..=400 {
            // CPU-marshaled KDK against a reused tree.
            if since >= REBUILD {
                cpu_tree = ctx.build_bh_tree(&cpu, THETA, SOFTENING, G);
                since = 0;
            }
            since += 1;
            half_kick(&mut cpu, &cpu_acc);
            for b in cpu.iter_mut() {
                b.pos += b.vel * DT;
            }
            cpu_acc = ctx.accelerations_cached(&cpu_tree, &cpu);
            half_kick(&mut cpu, &cpu_acc);

            // GPU-resident KDK against a reused tree; sync positions+velocities
            // into the fresh Morton order on rebuild.
            if res_since >= REBUILD {
                // Pull current state to CPU (body order), rebuild, re-upload.
                let p = ctx.resident_positions(&res_tree, &resident);
                let v = ctx.resident_velocities(&res_tree, &resident);
                for (b, (np, nv)) in res.iter_mut().zip(p.iter().zip(v.iter())) {
                    b.pos = *np;
                    b.vel = *nv;
                }
                res_tree = ctx.build_bh_tree(&res, THETA, SOFTENING, G);
                ctx.resident_resync(&res_tree, &resident, &res);
                res_since = 0;
            }
            res_since += 1;
            ctx.resident_step(&res_tree, &resident);

            if step % 50 == 0 {
                let rp = ctx.resident_positions(&res_tree, &resident);
                let mut max = 0.0f64;
                for (b, p) in cpu.iter().zip(rp.iter()) {
                    max = max.max((b.pos - *p).length());
                }
                // Reconstruct resident bodies for an energy read.
                let rv = ctx.resident_velocities(&res_tree, &resident);
                let res_bodies: Vec<Body> = cpu
                    .iter()
                    .zip(rp.iter().zip(rv.iter()))
                    .map(|(b, (p, v))| Body::new(*p, *v, b.mass))
                    .collect();
                let de = |b: &[Body]| (total_energy(b, SOFTENING, G) - e0) / e0.abs();
                println!(
                    "{step:>4}   {max:>9.3e}   {:+.4}      {:+.4}",
                    de(&cpu),
                    de(&res_bodies)
                );
            }
        }
    }
}
