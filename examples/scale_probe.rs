// Scratch: measure the CPU-side costs that gate large-N stepping — tree build
// (sequential) and full parallel Barnes-Hut force eval — so we know where the
// 1M bottleneck is before building a GPU traversal.
use barnes_hut_core::{compute_accelerations, Body, DVec3, Octree};
#[cfg(feature = "gpu")]
use barnes_hut_core::GpuContext;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let mut seed = 1u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f64 / (1u64 << 31) as f64) - 1.0
    };
    for &n in &[100_000usize, 300_000, 1_000_000] {
        let bodies: Vec<Body> = (0..n)
            .map(|_| {
                Body::new(
                    DVec3::new(rnd() * 1000.0, rnd() * 1000.0, rnd() * 1000.0),
                    DVec3::ZERO,
                    rnd() + 1.5,
                )
            })
            .collect();

        let t = Instant::now();
        let tree = black_box(Octree::build(&bodies, 0.6, 0.6, 1.0));
        let build_ms = t.elapsed().as_secs_f64() * 1000.0;
        let nodes = tree.node_count();
        drop(tree);

        let t = Instant::now();
        black_box(compute_accelerations(&bodies, 0.6, 0.6, 1.0));
        let full_ms = t.elapsed().as_secs_f64() * 1000.0;

        println!(
            "N={n:>8}  build={build_ms:8.1} ms ({nodes} nodes)  full BH (build+parallel query)={full_ms:8.1} ms  -> {:.1} fps",
            1000.0 / full_ms
        );

        #[cfg(feature = "gpu")]
        {
            if let Ok(ctx) = GpuContext::new() {
                // Time the GPU tree build (direct bucketed construction + upload).
                ctx.build_bh_tree(&bodies, 1.5, 0.6, 1.0); // warm
                let mut bb = f64::INFINITY;
                for _ in 0..3 {
                    let t = Instant::now();
                    black_box(ctx.build_bh_tree(&bodies, 1.5, 0.6, 1.0));
                    bb = bb.min(t.elapsed().as_secs_f64() * 1000.0);
                }
                println!("           GPU tree build (bucketed) = {bb:8.1} ms");
                // The renderer reuses one tree across frames, so the per-frame
                // cost is a *cached* traverse, not a full build+traverse.
                let tree = ctx.build_bh_tree(&bodies, 1.5, 0.6, 1.0);
                black_box(ctx.accelerations_cached(&tree, &bodies)); // warm
                let mut best = f64::INFINITY;
                for _ in 0..5 {
                    let t = Instant::now();
                    black_box(ctx.accelerations_cached(&tree, &bodies));
                    best = best.min(t.elapsed().as_secs_f64() * 1000.0);
                }
                println!("           cached traverse (per frame) = {best:8.1} ms  -> {:.1} fps", 1000.0 / best);
            }
        }
    }
}
