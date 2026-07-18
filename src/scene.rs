//! Declarative scene descriptions (behind the `scene` feature).
//!
//! A [`Scene`] is a list of composable [`Part`]s — a single body, an orbital
//! ring, a spherical shell of orbiters, a rotating disk, a random cloud — that
//! build into `Vec<Body>` initial conditions. Because it's plain data with
//! serde derives, a scene round-trips to RON, so new designs (an atom, a ringed
//! planet, a binary star) are just files — no recompile:
//!
//! ```no_run
//! # #[cfg(feature = "scene")] {
//! use barnes_hut_core::scene::{Scene, Part};
//! // An "atom": a heavy nucleus with electron shells orbiting in random planes.
//! let atom = Scene::new()
//!     .with(Part::Body { pos: [0.0; 3], vel: [0.0; 3], mass: 200_000.0 })
//!     .with(Part::shell([0.0; 3], 200_000.0, 25.0, 2, 1))
//!     .with(Part::shell([0.0; 3], 200_000.0, 45.0, 8, 2));
//! let bodies = atom.build();
//! let ron = atom.to_ron();                 // save
//! let same = Scene::from_ron(&ron).unwrap(); // load
//! # }
//! ```

use crate::body::Body;
use glam::DVec3;
use serde::{Deserialize, Serialize};

fn v(a: [f64; 3]) -> DVec3 {
    DVec3::new(a[0], a[1], a[2])
}

/// One buildable component of a [`Scene`]. Orbit velocities are circular around
/// `center_mass` at the given radius (`v = sqrt(g*M/r)`); the containing
/// [`Scene`] supplies `g`. Add the central mass itself as a separate
/// [`Part::Body`] so several rings/shells can share one center.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Part {
    /// A single body at an absolute position/velocity.
    Body {
        pos: [f64; 3],
        vel: [f64; 3],
        mass: f64,
    },
    /// `count` equal bodies evenly spaced on one circular orbit in the plane
    /// with the given `normal` (a flat ring, like a planet's rings or a
    /// coplanar solar system).
    Ring {
        center: [f64; 3],
        center_mass: f64,
        radius: f64,
        count: usize,
        mass: f64,
        normal: [f64; 3],
    },
    /// `count` bodies at `radius` from `center`, each on a circular orbit in a
    /// *random* plane — a spherical shell that stays roughly spherical. This is
    /// the electron-shell look for an "atom". `jitter` (0..1) randomizes the
    /// radius a little.
    Shell {
        center: [f64; 3],
        center_mass: f64,
        radius: f64,
        count: usize,
        mass: f64,
        jitter: f64,
        seed: u64,
    },
    /// A rotating disk (a galaxy): `count` bodies between `inner` and `outer`
    /// radius in the plane of `normal`, on near-circular orbits around
    /// `central_mass`, with an optional bulk drift `bulk`.
    Disk {
        center: [f64; 3],
        bulk: [f64; 3],
        normal: [f64; 3],
        central_mass: f64,
        inner: f64,
        outer: f64,
        count: usize,
        mass: f64,
        seed: u64,
    },
    /// `count` bodies randomly placed in a ball of `radius` with small random
    /// velocities of magnitude up to `speed` — a diffuse cloud.
    Cloud {
        center: [f64; 3],
        radius: f64,
        count: usize,
        mass: f64,
        speed: f64,
        seed: u64,
    },
    /// A rotating disk whose stars are concentrated along **logarithmic spiral
    /// arms** — a spiral galaxy. Each star's arm angle grows with `winding *
    /// ln(r / inner)` (a log spiral, like real galaxies), offset onto one of
    /// `arms` arms and scattered by `spread` radians so the arms have width.
    /// Circular orbits around `central_mass`; `bulk` drifts the whole galaxy.
    Spiral {
        center: [f64; 3],
        bulk: [f64; 3],
        normal: [f64; 3],
        central_mass: f64,
        inner: f64,
        outer: f64,
        count: usize,
        mass: f64,
        /// Number of spiral arms (a grand-design spiral is 2; the Milky Way ~4).
        arms: usize,
        /// Tightness: arm angle = `winding * ln(r/inner)`. Larger = more tightly
        /// wound. ~3–4 gives a galaxy-like ~1.5 turns over the disk.
        winding: f64,
        /// Angular half-width of an arm, in radians (arm "fuzziness").
        spread: f64,
        /// Vertical disk thickness (Gaussian std).
        thickness: f64,
        seed: u64,
    },
}

impl Part {
    /// Convenience: a spherical electron-style shell with sensible defaults.
    pub fn shell(center: [f64; 3], center_mass: f64, radius: f64, count: usize, seed: u64) -> Part {
        Part::Shell {
            center,
            center_mass,
            radius,
            count,
            mass: 1.0,
            jitter: 0.05,
            seed,
        }
    }
}

/// A composable set of [`Part`]s plus the gravitational constant used to size
/// orbit velocities. Build it into bodies with [`Scene::build`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scene {
    /// Gravitational constant for orbit-velocity sizing (the sim runs at G = 1).
    pub g: f64,
    pub parts: Vec<Part>,
}

impl Default for Scene {
    fn default() -> Self {
        Scene {
            g: 1.0,
            parts: Vec::new(),
        }
    }
}

impl Scene {
    pub fn new() -> Self {
        Scene::default()
    }

    /// Add a part (builder style).
    pub fn with(mut self, part: Part) -> Self {
        self.parts.push(part);
        self
    }

    /// Realize the scene into bodies.
    pub fn build(&self) -> Vec<Body> {
        let mut bodies = Vec::new();
        for part in &self.parts {
            self.build_part(part, &mut bodies);
        }
        bodies
    }

    fn build_part(&self, part: &Part, out: &mut Vec<Body>) {
        match part {
            Part::Body { pos, vel, mass } => out.push(Body::new(v(*pos), v(*vel), *mass)),
            Part::Ring {
                center,
                center_mass,
                radius,
                count,
                mass,
                normal,
            } => {
                let (u, w) = basis(v(*normal));
                let speed = orbit_speed(self.g, *center_mass, *radius);
                for k in 0..*count {
                    let a = std::f64::consts::TAU * k as f64 / (*count).max(1) as f64;
                    let (sa, ca) = a.sin_cos();
                    let dir = u * ca + w * sa;
                    let tangent = -u * sa + w * ca;
                    out.push(Body::new(
                        v(*center) + dir * *radius,
                        tangent * speed,
                        *mass,
                    ));
                }
            }
            Part::Shell {
                center,
                center_mass,
                radius,
                count,
                mass,
                jitter,
                seed,
            } => {
                let mut rng = Rng::new(*seed);
                for _ in 0..*count {
                    let dir = rng.unit_vec();
                    let r = *radius * (1.0 + (rng.f64() - 0.5) * 2.0 * *jitter);
                    let speed = orbit_speed(self.g, *center_mass, r);
                    let tangent = rng.perpendicular(dir);
                    out.push(Body::new(v(*center) + dir * r, tangent * speed, *mass));
                }
            }
            Part::Disk {
                center,
                bulk,
                normal,
                central_mass,
                inner,
                outer,
                count,
                mass,
                seed,
            } => {
                let (u, w) = basis(v(*normal));
                let n = v(*normal).normalize_or_zero();
                let mut rng = Rng::new(*seed);
                for _ in 0..*count {
                    let r = *inner + (*outer - *inner) * rng.f64().sqrt();
                    let a = std::f64::consts::TAU * rng.f64();
                    let (sa, ca) = a.sin_cos();
                    let dir = u * ca + w * sa;
                    let z = (rng.f64() - 0.5) * 2.0;
                    let speed = orbit_speed(self.g, *central_mass, r) * (0.9 + 0.1 * rng.f64());
                    let tangent = -u * sa + w * ca;
                    out.push(Body::new(
                        v(*center) + dir * r + n * z,
                        v(*bulk) + tangent * speed,
                        *mass * (0.4 + rng.f64()),
                    ));
                }
            }
            Part::Cloud {
                center,
                radius,
                count,
                mass,
                speed,
                seed,
            } => {
                let mut rng = Rng::new(*seed);
                for _ in 0..*count {
                    let dir = rng.unit_vec();
                    let r = *radius * rng.f64().cbrt();
                    out.push(Body::new(
                        v(*center) + dir * r,
                        rng.unit_vec() * (*speed * rng.f64()),
                        *mass,
                    ));
                }
            }
            Part::Spiral {
                center,
                bulk,
                normal,
                central_mass,
                inner,
                outer,
                count,
                mass,
                arms,
                winding,
                spread,
                thickness,
                seed,
            } => {
                let (u_ax, w_ax) = basis(v(*normal));
                let n = v(*normal).normalize_or_zero();
                let mut rng = Rng::new(*seed);
                let arms = (*arms).max(1);
                for _ in 0..*count {
                    // Radius, weighted toward the inner disk (denser center).
                    let r = *inner + (*outer - *inner) * rng.f64().powf(1.3);
                    // Log-spiral arm angle, put on one arm, fuzzed by `spread`.
                    let arm = (rng.f64() * arms as f64) as usize % arms;
                    let arm_base = std::f64::consts::TAU * arm as f64 / arms as f64;
                    let angle = arm_base + winding * (r / *inner).ln() + rng.gaussian() * *spread;
                    let (sa, ca) = angle.sin_cos();
                    let dir = u_ax * ca + w_ax * sa;
                    let z = rng.gaussian() * *thickness;
                    let speed = orbit_speed(self.g, *central_mass, r) * (0.95 + 0.05 * rng.f64());
                    let tangent = -u_ax * sa + w_ax * ca;
                    out.push(Body::new(
                        v(*center) + dir * r + n * z,
                        v(*bulk) + tangent * speed,
                        *mass * (0.5 + rng.f64()),
                    ));
                }
            }
        }
    }

    /// Parse a scene from RON text.
    pub fn from_ron(s: &str) -> Result<Self, String> {
        ron::from_str(s).map_err(|e| e.to_string())
    }

    /// Serialize the scene to pretty RON text.
    pub fn to_ron(&self) -> String {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .unwrap_or_else(|e| format!("/* serialize error: {e} */"))
    }

    /// Load a scene from a `.ron` file.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        Self::from_ron(&text)
    }

    /// Save the scene to a `.ron` file.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<(), String> {
        std::fs::write(path.as_ref(), self.to_ron())
            .map_err(|e| format!("{}: {e}", path.as_ref().display()))
    }
}

fn orbit_speed(g: f64, center_mass: f64, radius: f64) -> f64 {
    if radius <= 0.0 || center_mass <= 0.0 {
        0.0
    } else {
        (g * center_mass / radius).sqrt()
    }
}

/// Two orthonormal vectors spanning the plane perpendicular to `normal`.
fn basis(normal: DVec3) -> (DVec3, DVec3) {
    let n = normal.normalize_or_zero();
    let n = if n.length_squared() < 0.5 { DVec3::Z } else { n };
    // Pick a reference not parallel to n.
    let reference = if n.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    let u = reference.cross(n).normalize();
    let w = n.cross(u);
    (u, w)
}

/// Tiny deterministic xorshift RNG so scenes are reproducible without a `rand`
/// dependency.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
    /// A standard-normal sample (Box–Muller).
    fn gaussian(&mut self) -> f64 {
        let u1 = self.f64().max(1e-12);
        let u2 = self.f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    /// Uniformly distributed unit vector on the sphere.
    fn unit_vec(&mut self) -> DVec3 {
        let z = 2.0 * self.f64() - 1.0;
        let a = std::f64::consts::TAU * self.f64();
        let r = (1.0 - z * z).max(0.0).sqrt();
        DVec3::new(r * a.cos(), r * a.sin(), z)
    }
    /// A random unit vector perpendicular to `dir` (an orbit tangent).
    fn perpendicular(&mut self, dir: DVec3) -> DVec3 {
        for _ in 0..8 {
            let a = self.unit_vec();
            let t = a - dir * a.dot(dir);
            if t.length_squared() > 1e-9 {
                return t.normalize();
            }
        }
        // Degenerate fallback.
        basis(dir).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shell_bodies_sit_at_radius_and_orbit_tangentially() {
        let s = Scene::new()
            .with(Part::Body { pos: [0.0; 3], vel: [0.0; 3], mass: 10_000.0 })
            .with(Part::shell([0.0; 3], 10_000.0, 30.0, 20, 7));
        let bodies = s.build();
        assert_eq!(bodies.len(), 21);
        for b in &bodies[1..] {
            let r = b.pos.length();
            assert!((25.0..=35.0).contains(&r), "shell radius off: {r}");
            // Velocity should be ~perpendicular to the radius (circular orbit).
            let radial = b.vel.dot(b.pos.normalize()).abs();
            assert!(radial < 1e-6, "orbit not tangential: {radial}");
            // Circular speed check.
            let expect = (10_000.0f64 / r).sqrt();
            assert!((b.vel.length() - expect).abs() < 1e-6);
        }
    }

    #[test]
    fn spiral_builds_a_finite_rotating_disk() {
        let s = Scene::new()
            .with(Part::Body { pos: [0.0; 3], vel: [0.0; 3], mass: 50_000.0 })
            .with(Part::Spiral {
                center: [0.0; 3],
                bulk: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                central_mass: 50_000.0,
                inner: 10.0,
                outer: 60.0,
                count: 2_000,
                mass: 0.3,
                arms: 3,
                winding: 3.0,
                spread: 0.3,
                thickness: 1.5,
                seed: 5,
            });
        let bodies = s.build();
        assert_eq!(bodies.len(), 2_001);
        for b in &bodies[1..] {
            assert!(b.pos.is_finite() && b.vel.is_finite());
            let r = b.pos.length();
            assert!((8.0..=64.0).contains(&r), "disk radius off: {r}");
            // Orbit is roughly in-plane and tangential (small y velocity).
            assert!(b.vel.y.abs() < 1e-9);
        }
    }

    #[test]
    fn ron_round_trips() {
        let s = Scene::new()
            .with(Part::Body { pos: [1.0, 2.0, 3.0], vel: [0.0; 3], mass: 5.0 })
            .with(Part::shell([0.0; 3], 100.0, 10.0, 4, 1));
        let ron = s.to_ron();
        let back = Scene::from_ron(&ron).expect("parse");
        assert_eq!(back.build().len(), s.build().len());
    }

    #[test]
    fn all_bodies_finite() {
        let s = Scene::new()
            .with(Part::Body { pos: [0.0; 3], vel: [0.0; 3], mass: 20_000.0 })
            .with(Part::Disk {
                center: [0.0; 3],
                bulk: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                central_mass: 20_000.0,
                inner: 5.0,
                outer: 50.0,
                count: 500,
                mass: 1.0,
                seed: 3,
            })
            .with(Part::Cloud {
                center: [0.0; 3],
                radius: 80.0,
                count: 100,
                mass: 0.5,
                speed: 2.0,
                seed: 9,
            });
        for b in s.build() {
            assert!(b.pos.is_finite() && b.vel.is_finite());
        }
    }
}
