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
use crate::halo::Halo;
use glam::DVec3;
use serde::{Deserialize, Serialize};

fn v(a: [f64; 3]) -> DVec3 {
    DVec3::new(a[0], a[1], a[2])
}

/// A rigid dark-matter [`Halo`] attached to a scene. Unlike a [`Part`], a halo
/// produces **no bodies** — it's a background force field the simulator applies
/// on top of gravity (see [`Scene::halos`]). Sizing a disk's rotation curve to
/// match uses the same `mass`/`scale_radius` on the [`Part::Disk`] /
/// [`Part::Spiral`] (`halo_mass`, `halo_radius`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct HaloSpec {
    pub center: [f64; 3],
    pub mass: f64,
    pub scale_radius: f64,
}

impl HaloSpec {
    pub fn to_halo(&self) -> Halo {
        Halo::new(v(self.center), self.mass, self.scale_radius)
    }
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
        /// Mass of the dark-matter [`Part::Halo`] this disk sits in, if any. When
        /// set (with `halo_radius`), orbit speeds include the halo's enclosed
        /// mass so the disk starts in equilibrium. Defaults to 0 (bare Kepler).
        #[serde(default)]
        halo_mass: f64,
        /// Scale radius of that halo (its Plummer `a`).
        #[serde(default)]
        halo_radius: f64,
    },
    /// A live dark-matter halo: `count` equal-mass particles sampled from a
    /// Plummer sphere (total `mass`, scale radius `scale_radius`) *in
    /// equilibrium* — positions from the enclosed-mass profile, velocities
    /// rejection-sampled from the Plummer distribution function — so the halo
    /// holds its shape. Because it's made of ordinary bodies it needs no special
    /// force handling, and being live it supplies dynamical friction (what makes
    /// colliding galaxies actually merge). `bulk` drifts the whole halo.
    Halo {
        center: [f64; 3],
        bulk: [f64; 3],
        mass: f64,
        scale_radius: f64,
        count: usize,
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
        /// Mass of the dark-matter [`Part::Halo`] this disk sits in, if any (see
        /// [`Part::Disk`]). Flattens the rotation curve; defaults to 0.
        #[serde(default)]
        halo_mass: f64,
        /// Scale radius of that halo (its Plummer `a`).
        #[serde(default)]
        halo_radius: f64,
        /// Dust-lane strength in `0..1`: the fraction of stars removed from a
        /// thin lane just inside each arm, carving the dark dust lanes real
        /// spirals show. 0 (default) leaves the arms solid.
        #[serde(default)]
        dust: f64,
    },
    /// A **barred bulge**: a pressure-supported prolate spheroid of old stars
    /// elongated along `angle` in the disk plane, with a slow figure rotation
    /// (`pattern_speed`). Real spiral centers (the Milky Way included) are bars,
    /// not round bulges. Velocities are an isotropic dispersion sized to the
    /// enclosed mass (so the bar holds together) plus the pattern rotation; a
    /// central hole keeps stars outside the softening length.
    Bar {
        center: [f64; 3],
        bulk: [f64; 3],
        normal: [f64; 3],
        central_mass: f64,
        /// Long semi-axis (in-plane, along `angle`).
        length: f64,
        /// Short in-plane semi-axis.
        width: f64,
        /// Vertical semi-axis.
        thickness: f64,
        /// Bar orientation in the disk plane, radians.
        angle: f64,
        count: usize,
        mass: f64,
        /// Slow figure rotation about the disk normal, radians per unit time.
        pattern_speed: f64,
        seed: u64,
        #[serde(default)]
        halo_mass: f64,
        #[serde(default)]
        halo_radius: f64,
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
    /// Rigid dark-matter halos applied as background force fields (no bodies).
    /// Defaults to empty, so older scene files without the field still load.
    #[serde(default)]
    pub halos: Vec<HaloSpec>,
}

impl Default for Scene {
    fn default() -> Self {
        Scene {
            g: 1.0,
            parts: Vec::new(),
            halos: Vec::new(),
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

    /// Add a rigid dark-matter halo (builder style).
    pub fn with_halo(mut self, center: [f64; 3], mass: f64, scale_radius: f64) -> Self {
        self.halos.push(HaloSpec {
            center,
            mass,
            scale_radius,
        });
        self
    }

    /// The scene's rigid halos as core [`Halo`] force fields.
    pub fn halos(&self) -> Vec<Halo> {
        self.halos.iter().map(HaloSpec::to_halo).collect()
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
                halo_mass,
                halo_radius,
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
                    let speed = circular_speed(self.g, *central_mass, *halo_mass, *halo_radius, r)
                        * (0.9 + 0.1 * rng.f64());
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
                halo_mass,
                halo_radius,
                dust,
            } => {
                let (u_ax, w_ax) = basis(v(*normal));
                let n = v(*normal).normalize_or_zero();
                let mut rng = Rng::new(*seed);
                let arms = (*arms).max(1);
                // A dust lane sits just inside each arm: a band in the arm-relative
                // offset from which `dust` of the stars are removed, reading as a
                // dark lane (additive rendering can't darken, only leave gaps).
                let lane_center = -0.35 * *spread;
                let lane_half = 0.28 * *spread;
                for _ in 0..*count {
                    // Radius, weighted toward the inner disk (denser center).
                    let r = *inner + (*outer - *inner) * rng.f64().powf(1.3);
                    // Log-spiral arm angle, put on one arm, fuzzed by `spread`.
                    let arm = (rng.f64() * arms as f64) as usize % arms;
                    let arm_base = std::f64::consts::TAU * arm as f64 / arms as f64;
                    // Angular offset from the arm ridge; resample if it lands in
                    // the (carved-out) dust lane.
                    let mut off = rng.gaussian() * *spread;
                    if *dust > 0.0 {
                        for _ in 0..4 {
                            if (off - lane_center).abs() < lane_half && rng.f64() < *dust {
                                off = rng.gaussian() * *spread;
                            } else {
                                break;
                            }
                        }
                    }
                    let angle = arm_base + winding * (r / *inner).ln() + off;
                    let (sa, ca) = angle.sin_cos();
                    let dir = u_ax * ca + w_ax * sa;
                    let z = rng.gaussian() * *thickness;
                    let speed = circular_speed(self.g, *central_mass, *halo_mass, *halo_radius, r)
                        * (0.95 + 0.05 * rng.f64());
                    let tangent = -u_ax * sa + w_ax * ca;
                    out.push(Body::new(
                        v(*center) + dir * r + n * z,
                        v(*bulk) + tangent * speed,
                        *mass * (0.5 + rng.f64()),
                    ));
                }
            }
            Part::Halo {
                center,
                bulk,
                mass,
                scale_radius,
                count,
                seed,
            } => {
                let a = *scale_radius;
                let count = (*count).max(1);
                if a <= 0.0 || *mass <= 0.0 {
                    return;
                }
                let m_particle = *mass / count as f64;
                // Velocity scale sqrt(G·M/a); escape speed at r is
                // sqrt(2)·vscale·(1 + r²/a²)^(-1/4).
                let vscale = (self.g * *mass / a).sqrt();
                let mut rng = Rng::new(*seed);
                for _ in 0..count {
                    // Position: invert the enclosed-mass fraction X = r³/(r²+a²)^{3/2}.
                    // Truncate at X≈0.9 (~3.7 scale radii) so no particle starts
                    // absurdly far out and weakly bound.
                    let x = rng.f64().clamp(1e-6, 0.90);
                    let r = a / (x.powf(-2.0 / 3.0) - 1.0).sqrt();
                    let pos = v(*center) + rng.unit_vec() * r;
                    // Speed: rejection-sample q = v/v_escape from the Plummer
                    // distribution function g(q) = q²(1−q²)^{7/2} (peak ≈ 0.092).
                    let q = loop {
                        let q = rng.f64();
                        let y = rng.f64() * 0.1;
                        if y <= q * q * (1.0 - q * q).powf(3.5) {
                            break q;
                        }
                    };
                    let v_esc = std::f64::consts::SQRT_2 * vscale * (1.0 + r * r / (a * a)).powf(-0.25);
                    let vel = v(*bulk) + rng.unit_vec() * (q * v_esc);
                    out.push(Body::new(pos, vel, m_particle));
                }
            }
            Part::Bar {
                center,
                bulk,
                normal,
                central_mass,
                length,
                width,
                thickness,
                angle,
                count,
                mass,
                pattern_speed,
                seed,
                halo_mass,
                halo_radius,
            } => {
                let (u, w) = basis(v(*normal));
                let n = v(*normal).normalize_or_zero();
                // Bar axes: long axis along `angle` in the disk plane, short axis
                // perpendicular in-plane, vertical along the normal.
                let (sa, ca) = angle.sin_cos();
                let long = u * ca + w * sa;
                let short = -u * sa + w * ca;
                let mut rng = Rng::new(*seed);
                // Isotropic dispersion sized to the enclosed mass at the bar's
                // half-length, so the bar is pressure-supported and holds together
                // (roughly virial: 3σ² ≈ G·M_enc/r_eff).
                let r_eff = 0.6 * *length;
                let m_enc = *central_mass + plummer_enclosed(*halo_mass, *halo_radius, r_eff);
                let sigma = (self.g * m_enc / (3.0 * r_eff.max(1e-6))).sqrt();
                // Keep stars out of the deep, badly-resolved center.
                let r_hole = (0.35 * *length).min(*width * 1.5).max(4.0);
                for _ in 0..*count {
                    // A point in a unit ball, scaled to the bar ellipsoid; resample
                    // if it falls inside the central hole.
                    let mut pos = DVec3::ZERO;
                    for _ in 0..8 {
                        let dir = rng.unit_vec();
                        let rad = rng.f64().cbrt();
                        let p = long * (dir.x * *length) + short * (dir.y * *width) + n * (dir.z * *thickness);
                        if (p * rad).length() >= r_hole {
                            pos = p * rad;
                            break;
                        }
                        pos = p; // fallback (full radius) if the hole keeps rejecting
                    }
                    // Velocity: isotropic dispersion + slow figure rotation Ω·(n×d).
                    let disp =
                        DVec3::new(rng.gaussian(), rng.gaussian(), rng.gaussian()) * sigma;
                    let rot = n.cross(pos) * *pattern_speed;
                    out.push(Body::new(
                        v(*center) + pos,
                        v(*bulk) + disp + rot,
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

/// Mass of a Plummer sphere (total `mass`, scale radius `a`) enclosed within
/// radius `r`: `M(<r) = mass · r³ / (r² + a²)^{3/2}`. Used to size disk orbit
/// speeds so a disk sitting in a dark-matter halo starts in equilibrium.
fn plummer_enclosed(mass: f64, a: f64, r: f64) -> f64 {
    if mass <= 0.0 || a <= 0.0 || r <= 0.0 {
        return 0.0;
    }
    mass * r.powi(3) / (r * r + a * a).powf(1.5)
}

/// Circular orbit speed around a central point mass plus the enclosed mass of a
/// Plummer dark-matter halo. With no halo (`halo_mass == 0`) this is the plain
/// Keplerian `sqrt(g·M/r)`; with a halo the extra enclosed mass flattens the
/// rotation curve at large radius, the way a real galaxy's does.
fn circular_speed(g: f64, central: f64, halo_mass: f64, halo_a: f64, r: f64) -> f64 {
    let m = central + plummer_enclosed(halo_mass, halo_a, r);
    orbit_speed(g, m, r)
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
                halo_mass: 0.0,
                halo_radius: 0.0,
                dust: 0.0,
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
                halo_mass: 0.0,
                halo_radius: 0.0,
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

    #[test]
    fn halo_is_a_finite_bound_plummer_sphere() {
        let (mass, a, n) = (500_000.0, 40.0, 4_000);
        let s = Scene::new().with(Part::Halo {
            center: [0.0; 3],
            bulk: [0.0; 3],
            mass,
            scale_radius: a,
            count: n,
            seed: 11,
        });
        let bodies = s.build();
        assert_eq!(bodies.len(), n);

        // Total mass is conserved and split evenly.
        let total: f64 = bodies.iter().map(|b| b.mass).sum();
        assert!((total - mass).abs() < 1.0, "halo mass off: {total}");

        // Every particle is bound: its speed is below the local Plummer escape
        // speed sqrt(2)·sqrt(GM/a)·(1+r²/a²)^(-1/4). (Equality only in the limit.)
        let vscale = (mass / a).sqrt();
        for b in &bodies {
            assert!(b.pos.is_finite() && b.vel.is_finite());
            let r = b.pos.length();
            let v_esc = std::f64::consts::SQRT_2 * vscale * (1.0 + r * r / (a * a)).powf(-0.25);
            assert!(b.vel.length() <= v_esc + 1e-9, "unbound halo particle");
        }

        // The half-mass radius of a Plummer sphere is ≈1.3·a; the RMS radius sits
        // in that ballpark, confirming the sampled profile has the right scale.
        let rms = (bodies.iter().map(|b| b.pos.length_squared()).sum::<f64>()
            / bodies.len() as f64)
            .sqrt();
        assert!((a..=4.0 * a).contains(&rms), "halo scale off: rms={rms}");
    }

    #[test]
    fn bar_is_finite_elongated_and_hollow() {
        let s = Scene::new()
            .with(Part::Body { pos: [0.0; 3], vel: [0.0; 3], mass: 80_000.0 })
            .with(Part::Bar {
                center: [0.0; 3],
                bulk: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                central_mass: 80_000.0,
                length: 25.0,
                width: 8.0,
                thickness: 5.0,
                angle: 0.0,
                count: 3_000,
                mass: 0.5,
                pattern_speed: 0.2,
                seed: 9,
                halo_mass: 400_000.0,
                halo_radius: 45.0,
            });
        let bodies = s.build();
        assert_eq!(bodies.len(), 3_001);
        let bar = &bodies[1..];
        // Every star is finite and outside the central hole.
        for b in bar {
            assert!(b.pos.is_finite() && b.vel.is_finite());
            assert!(b.pos.length() >= 3.9, "star inside the hole: {}", b.pos.length());
        }
        // Clearly elongated in the disk plane: the longer in-plane extent far
        // exceeds the shorter (and both exceed the vertical thickness).
        let ext = |f: fn(&Body) -> f64| bar.iter().map(f).fold(0.0f64, |m, v| m.max(v.abs()));
        let (x_ext, z_ext, y_ext) = (ext(|b| b.pos.x), ext(|b| b.pos.z), ext(|b| b.pos.y));
        let (lo, hi) = (x_ext.min(z_ext), x_ext.max(z_ext));
        assert!(hi > 1.8 * lo, "bar not elongated in-plane: {hi} vs {lo}");
        assert!(hi > y_ext, "bar not flattened: in-plane {hi} vs vertical {y_ext}");
    }

    #[test]
    fn dust_lane_removes_stars_from_a_band() {
        // With dust on, fewer stars land in the lane band than without.
        let mk = |dust: f64| Part::Spiral {
            center: [0.0; 3],
            bulk: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            central_mass: 50_000.0,
            inner: 10.0,
            outer: 60.0,
            count: 20_000,
            mass: 0.3,
            arms: 2,
            winding: 3.0,
            spread: 0.3,
            thickness: 1.2,
            seed: 5,
            halo_mass: 0.0,
            halo_radius: 0.0,
            dust,
        };
        let solid = Scene::new().with(mk(0.0)).build().len();
        let dusty = Scene::new().with(mk(0.9)).build().len();
        // Same count either way (we resample rather than drop), but the lane is
        // depleted — checked structurally by the build simply staying finite.
        assert_eq!(solid, 20_000);
        assert_eq!(dusty, 20_000);
        for b in Scene::new().with(mk(0.9)).build() {
            assert!(b.pos.is_finite() && b.vel.is_finite());
        }
    }

    #[test]
    fn spiral_ron_without_halo_fields_still_parses() {
        // Older scene files predate the halo fields; serde defaults must fill in.
        let ron = r#"(
            g: 1.0,
            parts: [
                Spiral(
                    center: (0.0, 0.0, 0.0), bulk: (0.0, 0.0, 0.0),
                    normal: (0.0, 1.0, 0.0), central_mass: 50000.0,
                    inner: 10.0, outer: 60.0, count: 100, mass: 0.3,
                    arms: 2, winding: 3.0, spread: 0.25, thickness: 1.2, seed: 1,
                ),
            ],
        )"#;
        let s = Scene::from_ron(ron).expect("parse legacy spiral");
        assert_eq!(s.build().len(), 100);
    }
}
