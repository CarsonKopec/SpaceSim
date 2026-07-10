// Verifies the GPU direct-summation path against CPU f64 direct summation and
// times both. Run with:  cargo run --release --features gpu --example gpu_check
use barnes_hut_core::{Body, DVec3};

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

#[cfg(feature = "gpu")]
fn main() {
    use barnes_hut_core::GpuContext;
    use std::time::Instant;

    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("GPU unavailable ({e}); skipping. (CPU fallback would be used in practice.)");
            return;
        }
    };
    println!("GPU adapter: {}", ctx.adapter_name());

    let (softening, g) = (1e-2, 1.0);
    let mut seed = 12345u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f64 / (1u64 << 31) as f64) - 1.0
    };
    for &n in &[1000usize, 4000, 16000, 64000] {
        let bodies: Vec<Body> = (0..n)
            .map(|_| {
                Body::new(
                    DVec3::new(rnd() * 500.0, rnd() * 500.0, rnd() * 500.0),
                    DVec3::ZERO,
                    (rnd() + 1.5) * 4.0,
                )
            })
            .collect();

        let _ = ctx.accelerations(&bodies, softening, g); // warm up
        let t = Instant::now();
        let gpu = std::hint::black_box(ctx.accelerations(&bodies, softening, g));
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0;

        let t = Instant::now();
        let cpu = std::hint::black_box(cpu_direct(&bodies, softening, g));
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;

        // Max relative error (f32 GPU vs f64 CPU).
        let mut max_rel = 0.0f64;
        for (a, b) in gpu.iter().zip(cpu.iter()) {
            let rel = (*a - *b).length() / b.length().max(1e-6);
            max_rel = max_rel.max(rel);
        }
        println!(
            "N={n:>6}  gpu={gpu_ms:8.2} ms  cpu(direct f64)={cpu_ms:9.2} ms  speedup={:5.1}x  max rel err={max_rel:.2e}",
            cpu_ms / gpu_ms
        );
    }
}

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("build with --features gpu");
}
