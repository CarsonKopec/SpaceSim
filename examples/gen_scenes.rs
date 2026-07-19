// Generates the built-in `.ron` scene files under `scenes/`. Run once to
// (re)produce them:  cargo run --example gen_scenes --features scene
#[cfg(feature = "scene")]
use barnes_hut_core::scene::{Part, Scene};

fn main() {
    #[cfg(not(feature = "scene"))]
    eprintln!("build with --features scene");

    #[cfg(feature = "scene")]
    {
        std::fs::create_dir_all("scenes").unwrap();

        // --- Atom: a heavy nucleus with electron shells in random planes. ---
        let m = 200_000.0;
        let atom = Scene::new()
            .with(Part::Body { pos: [0.0; 3], vel: [0.0; 3], mass: m })
            .with(Part::shell([0.0; 3], m, 22.0, 2, 11))
            .with(Part::shell([0.0; 3], m, 40.0, 8, 22))
            .with(Part::shell([0.0; 3], m, 62.0, 18, 33));
        save(&atom, "atom");

        // --- Ringed planet: a planet, flat rings, and two moons. ---
        let p = 120_000.0;
        let saturn = Scene::new()
            .with(Part::Body { pos: [0.0; 3], vel: [0.0; 3], mass: p })
            .with(Part::Disk {
                center: [0.0; 3],
                bulk: [0.0; 3],
                normal: [0.2, 1.0, 0.0],
                central_mass: p,
                inner: 16.0,
                outer: 34.0,
                count: 4000,
                mass: 0.05,
                seed: 7,
                halo_mass: 0.0,
                halo_radius: 0.0,
            })
            .with(Part::Ring {
                center: [0.0; 3],
                center_mass: p,
                radius: 55.0,
                count: 1,
                mass: 40.0,
                normal: [0.2, 1.0, 0.0],
            })
            .with(Part::Ring {
                center: [0.0; 3],
                center_mass: p,
                radius: 80.0,
                count: 1,
                mass: 25.0,
                normal: [0.0, 1.0, 0.3],
            });
        save(&saturn, "saturn");

        // --- Binary stars, each with a small planetary ring. ---
        let star: f64 = 60_000.0;
        let sep: f64 = 70.0;
        let vorb = (star / (2.0 * sep)).sqrt(); // rough circular speed of each about the barycenter
        let binary = Scene::new()
            .with(Part::Body { pos: [-sep, 0.0, 0.0], vel: [0.0, 0.0, vorb], mass: star })
            .with(Part::Body { pos: [sep, 0.0, 0.0], vel: [0.0, 0.0, -vorb], mass: star })
            .with(Part::Ring {
                center: [-sep, 0.0, 0.0],
                center_mass: star,
                radius: 18.0,
                count: 6,
                mass: 1.0,
                normal: [0.0, 1.0, 0.0],
            })
            .with(Part::Ring {
                center: [sep, 0.0, 0.0],
                center_mass: star,
                radius: 18.0,
                count: 6,
                mass: 1.0,
                normal: [0.0, 1.0, 0.0],
            });
        save(&binary, "binary");

        // --- Milky Way: a barred-spiral disk with a bright central bulge,
        // embedded in a live dark-matter halo that flattens the rotation curve
        // and holds the disk together. ---
        let core = 80_000.0;
        let halo_mass = 400_000.0; // ~4x the luminous mass, as in real galaxies
        let halo_a = 45.0; // Plummer scale radius (comparable to the disk)
        let milkyway = Scene::new()
            // Dark-matter halo: a rigid Plummer force field (not particles — a
            // live halo pours mass into the deep central potential and heats the
            // disk apart). Sized so the disk's rotation curve stays flat to the
            // rim, and it holds the spiral together indefinitely.
            .with_halo([0.0; 3], halo_mass, halo_a)
            // Galactic center (anchors the orbits; reads as the bright core).
            .with(Part::Body { pos: [0.0; 3], vel: [0.0; 3], mass: core })
            // Central bulge: a rounded, slowly-rotating spheroid of stars. Kept
            // outside the softening length (r >= ~7) so the orbit speeds are
            // valid and the inner stars don't fling out.
            .with(Part::Shell {
                center: [0.0; 3],
                center_mass: core,
                radius: 13.0,
                count: 9_000,
                mass: 0.4,
                jitter: 0.45,
                seed: 101,
            })
            // The spiral disk — the bulk of the galaxy, in crisp log-spiral arms.
            // Orbit speeds account for the halo's enclosed mass (flat curve).
            .with(Part::Spiral {
                center: [0.0; 3],
                bulk: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                central_mass: core,
                inner: 12.0,
                outer: 85.0,
                count: 78_000,
                mass: 0.3,
                arms: 4,
                winding: 4.0,
                spread: 0.22,
                thickness: 1.4,
                seed: 202,
                halo_mass,
                halo_radius: halo_a,
            });
        save(&milkyway, "milkyway");

        // --- Colliding spirals: two tilted disks on an encounter course. (A
        // rigid halo can't follow the moving galaxies, and a live one heats the
        // disks apart, so this scene stays purely stellar for now — it already
        // makes crisp arms and long tidal tails through first passage.) ---
        let gm = 45_000.0;
        let spiral_at = |pos: [f64; 3], vel: [f64; 3], normal: [f64; 3], seed: u64| Part::Spiral {
            center: pos,
            bulk: vel,
            normal,
            central_mass: gm,
            inner: 10.0,
            outer: 48.0,
            count: 35_000,
            mass: 0.3,
            arms: 2,
            winding: 3.8,
            spread: 0.25,
            thickness: 1.3,
            seed,
            halo_mass: 0.0,
            halo_radius: 0.0,
        };
        let antennae = Scene::new()
            .with(Part::Body { pos: [-55.0, 0.0, 0.0], vel: [13.0, 0.0, 4.0], mass: gm })
            .with(Part::Body { pos: [55.0, 0.0, 0.0], vel: [-13.0, 0.0, -4.0], mass: gm })
            .with(spiral_at([-55.0, 0.0, 0.0], [13.0, 0.0, 4.0], [0.0, 1.0, 0.0], 301))
            .with(spiral_at([55.0, 0.0, 0.0], [-13.0, 0.0, -4.0], [0.0, 1.0, 0.0], 302));
        save(&antennae, "antennae");

        // --- Solar system: a star and planets on a coplanar ring each. ---
        let sun = 80_000.0;
        let mut solar = Scene::new().with(Part::Body {
            pos: [0.0; 3],
            vel: [0.0; 3],
            mass: sun,
        });
        for (k, r) in [16.0, 28.0, 44.0, 66.0, 95.0, 130.0].into_iter().enumerate() {
            solar = solar.with(Part::Ring {
                center: [0.0; 3],
                center_mass: sun,
                radius: r,
                count: 1,
                mass: 20.0 + 20.0 * k as f64,
                normal: [0.0, 1.0, 0.0],
            });
        }
        save(&solar, "solar");
    }
}

#[cfg(feature = "scene")]
fn save(scene: &Scene, name: &str) {
    let path = format!("scenes/{name}.ron");
    scene.save(&path).unwrap();
    println!("wrote {path} ({} bodies)", scene.build().len());
}
