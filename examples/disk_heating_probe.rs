// Measure whether a dark-matter halo keeps a galactic disk thin, or heats it.
// Loads the `milkyway` scene, separates disk stars (light) from halo particles
// (heavy), and reports the disk's RMS thickness and RMS radius over time. A
// stable disk keeps a small, roughly constant thickness; a heating disk puffs
// up. Also reports the halo's RMS radius (does the live halo hold its shape?).
//
//   cargo run --release --example disk_heating_probe --features "scene parallel"
#[cfg(feature = "scene")]
use barnes_hut_core::scene::Scene;
use barnes_hut_core::{compute_accelerations, Body};

const G: f64 = 1.0;
const THETA: f64 = 0.6;
const DT: f64 = 0.02;

// Disk normal is +y, so disk thickness is |y| and disk radius is sqrt(x²+z²).
fn thickness(b: &Body) -> f64 {
    b.pos.y.abs()
}
fn cyl_radius(b: &Body) -> f64 {
    (b.pos.x * b.pos.x + b.pos.z * b.pos.z).sqrt()
}
fn rms(vals: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for v in vals {
        s += v * v;
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        (s / n as f64).sqrt()
    }
}

#[cfg(not(feature = "scene"))]
fn main() {
    eprintln!("build with --features scene");
}

#[cfg(feature = "scene")]
fn main() {
    let scene = match Scene::load("scenes/milkyway.ron") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("load milkyway.ron: {e}");
            return;
        }
    };
    let mut bodies = scene.build();
    // Light = disk/bulge stars (mass < 1); heavy = halo particles.
    let disk: Vec<usize> = bodies
        .iter()
        .enumerate()
        .filter(|(_, b)| b.mass < 1.0)
        .map(|(i, _)| i)
        .collect();
    let halo: Vec<usize> = bodies
        .iter()
        .enumerate()
        .filter(|(_, b)| b.mass >= 1.0)
        .map(|(i, _)| i)
        .collect();
    println!("{} disk stars, {} halo particles", disk.len(), halo.len());

    let softening = (1.7 * (bodies.len() as f64 / 4000.0).powf(0.37)).clamp(1.7, 4.5);
    let report = |bodies: &[Body], frame: usize| {
        // Only count disk stars in the working part of the disk (r in 15..80) so
        // a few escapers don't dominate the RMS.
        let inner: Vec<&Body> = disk
            .iter()
            .map(|&i| &bodies[i])
            .filter(|b| (15.0..80.0).contains(&cyl_radius(b)))
            .collect();
        let disk_thick = rms(inner.iter().map(|b| thickness(b)));
        let disk_r = rms(inner.iter().map(|b| cyl_radius(b)));
        let halo_r = rms(halo.iter().map(|&i| bodies[i].pos.length()));
        println!(
            "frame {frame:5}  disk: thickness {disk_thick:6.2}  radius {disk_r:6.2}  ({} in-disk)   halo radius {halo_r:6.2}",
            inner.len()
        );
    };

    // Apply the scene's rigid dark-matter halos (the field the disk is sized
    // for), exactly as the renderer does.
    let halos = scene.halos();
    let accel = |bodies: &[Body]| {
        let mut a = compute_accelerations(bodies, THETA, softening, G);
        barnes_hut_core::add_halo_accelerations(bodies, &halos, G, &mut a);
        a
    };

    report(&bodies, 0);
    // Plain KDK leapfrog (rebuild the tree each step), matching the renderer's
    // integrator closely enough to measure disk heating.
    let mut acc = accel(&bodies);
    for frame in 1..=1600 {
        for (b, a) in bodies.iter_mut().zip(acc.iter()) {
            b.vel += *a * (0.5 * DT);
        }
        for b in bodies.iter_mut() {
            b.pos += b.vel * DT;
        }
        acc = accel(&bodies);
        for (b, a) in bodies.iter_mut().zip(acc.iter()) {
            b.vel += *a * (0.5 * DT);
        }
        if frame % 200 == 0 {
            report(&bodies, frame);
        }
    }
}
