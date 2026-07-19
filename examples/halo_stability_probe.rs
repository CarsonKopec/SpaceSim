// Is a live Plummer halo, on its own, in equilibrium? Build a halo-only scene
// (no central point mass), integrate, and watch the RMS radius and the virial
// ratio 2T/|W|. A halo in equilibrium holds a steady radius and 2T/|W| ≈ 1.
// If this is stable but `disk_heating_probe` (halo + central mass) blows up,
// the culprit is numerical heating around the central point mass, not the
// halo sampling.
//
//   cargo run --release --example halo_stability_probe --features "scene parallel"
#[cfg(feature = "scene")]
use barnes_hut_core::scene::{Part, Scene};
use barnes_hut_core::{compute_accelerations, potential_energy, Body};

const G: f64 = 1.0;
const THETA: f64 = 0.6;
const DT: f64 = 0.02;
const SOFTENING: f64 = 4.5;

fn rms_radius(bodies: &[Body]) -> f64 {
    (bodies.iter().map(|b| b.pos.length_squared()).sum::<f64>() / bodies.len() as f64).sqrt()
}
fn kinetic(bodies: &[Body]) -> f64 {
    bodies.iter().map(|b| 0.5 * b.mass * b.vel.length_squared()).sum()
}

#[cfg(not(feature = "scene"))]
fn main() {
    eprintln!("build with --features scene");
}

#[cfg(feature = "scene")]
fn main() {
    // Halo only — same parameters as the milkyway halo, but nothing at the center.
    let scene = Scene::new().with(Part::Halo {
        center: [0.0; 3],
        bulk: [0.0; 3],
        mass: 400_000.0,
        scale_radius: 45.0,
        count: 20_000,
        seed: 150,
    });
    let mut bodies = scene.build();

    let report = |bodies: &[Body], frame: usize| {
        let t = kinetic(bodies);
        let w = potential_energy(bodies, SOFTENING, G); // negative
        let virial = if w.abs() > 0.0 { 2.0 * t / w.abs() } else { 0.0 };
        println!(
            "frame {frame:5}  rms radius {:7.2}   2T/|W| {virial:.3}",
            rms_radius(bodies)
        );
    };

    report(&bodies, 0);
    let mut acc = compute_accelerations(&bodies, THETA, SOFTENING, G);
    for frame in 1..=1600 {
        for (b, a) in bodies.iter_mut().zip(acc.iter()) {
            b.vel += *a * (0.5 * DT);
        }
        for b in bodies.iter_mut() {
            b.pos += b.vel * DT;
        }
        acc = compute_accelerations(&bodies, THETA, SOFTENING, G);
        for (b, a) in bodies.iter_mut().zip(acc.iter()) {
            b.vel += *a * (0.5 * DT);
        }
        if frame % 200 == 0 {
            report(&bodies, frame);
        }
    }
}
