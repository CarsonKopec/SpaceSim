//! Rigid analytic dark-matter halos.
//!
//! A galactic disk on Keplerian orbits around a central mass has a rotation
//! curve that falls off as `1/sqrt(r)` and no "glue" at large radius — so a
//! simulated disk winds up and disperses. Real galaxies sit in massive
//! dark-matter halos whose extra enclosed mass flattens the rotation curve and
//! holds the disk together.
//!
//! We model each halo as a **rigid** [Plummer] force field rather than live
//! particles. A live particle halo is self-consistent and even supplies
//! dynamical friction, but its particles plunge through the deep central
//! potential where fixed-step leapfrog can't resolve the fast orbits, injecting
//! energy and heating the disk apart (measured: a live-halo disk puffs from a
//! thickness of 1.5 to 60+ in a few hundred steps). A rigid field adds no such
//! noise: it is a smooth, conservative acceleration evaluated from position
//! alone, applied on top of the Barnes-Hut force from the luminous bodies.
//!
//! [Plummer]: https://en.wikipedia.org/wiki/Plummer_model

use crate::body::Body;
use glam::DVec3;

/// A rigid [Plummer](https://en.wikipedia.org/wiki/Plummer_model) dark-matter
/// halo: total `mass` with scale radius `scale_radius`, centered at `center`.
/// Its potential is `Φ(d) = -G·M / sqrt(d² + a²)`, giving the acceleration and
/// enclosed-mass profile below. The halo does not move or respond to the bodies
/// (that's the point — it stays a clean, non-heating background field).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Halo {
    pub center: DVec3,
    pub mass: f64,
    pub scale_radius: f64,
}

impl Halo {
    pub fn new(center: DVec3, mass: f64, scale_radius: f64) -> Self {
        Halo {
            center,
            mass,
            scale_radius,
        }
    }

    /// Gravitational acceleration this halo exerts at world position `pos`:
    /// `a = -G·M·d / (d² + a²)^{3/2}`, where `d = pos - center`. Softened by the
    /// scale radius, so it is finite and smooth everywhere (including the center).
    pub fn acceleration(&self, pos: DVec3, g: f64) -> DVec3 {
        if self.mass <= 0.0 || self.scale_radius <= 0.0 {
            return DVec3::ZERO;
        }
        let d = pos - self.center;
        let denom = (d.length_squared() + self.scale_radius * self.scale_radius).powf(1.5);
        -d * (g * self.mass / denom)
    }

    /// Mass enclosed within radius `r` of the halo center:
    /// `M(<r) = mass · r³ / (r² + a²)^{3/2}`. Useful for sizing disk orbit
    /// speeds so the disk starts in equilibrium with the halo.
    pub fn enclosed_mass(&self, r: f64) -> f64 {
        if self.mass <= 0.0 || self.scale_radius <= 0.0 || r <= 0.0 {
            return 0.0;
        }
        self.mass * r.powi(3) / (r * r + self.scale_radius * self.scale_radius).powf(1.5)
    }
}

/// Add the combined acceleration of every halo in `halos` to `acc` (one entry
/// per body, same order). A no-op when `halos` is empty. Used by the CPU and
/// GPU-marshaled step paths, which integrate on the CPU, to fold the rigid halo
/// field on top of the Barnes-Hut force from the luminous bodies.
pub fn add_halo_accelerations(bodies: &[Body], halos: &[Halo], g: f64, acc: &mut [DVec3]) {
    if halos.is_empty() {
        return;
    }
    for (b, a) in bodies.iter().zip(acc.iter_mut()) {
        for h in halos {
            *a += h.acceleration(b.pos, g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acceleration_points_inward_and_softens_at_center() {
        let h = Halo::new(DVec3::ZERO, 400_000.0, 45.0);
        // At the exact center the force vanishes (softened, finite).
        assert_eq!(h.acceleration(DVec3::ZERO, 1.0), DVec3::ZERO);
        // Off-center it points back toward the center.
        let p = DVec3::new(30.0, 0.0, 0.0);
        let a = h.acceleration(p, 1.0);
        assert!(a.x < 0.0 && a.y == 0.0 && a.z == 0.0, "should pull toward center: {a:?}");
    }

    #[test]
    fn enclosed_mass_grows_to_total() {
        let h = Halo::new(DVec3::ZERO, 400_000.0, 45.0);
        assert_eq!(h.enclosed_mass(0.0), 0.0);
        // Far outside the scale radius, nearly all the mass is enclosed.
        assert!(h.enclosed_mass(10_000.0) > 0.99 * 400_000.0);
        // Monotonically increasing.
        assert!(h.enclosed_mass(20.0) < h.enclosed_mass(60.0));
    }

    #[test]
    fn flattens_a_rotation_curve() {
        // Circular speed sqrt((M_central + M_halo(<r))/r) should fall off much
        // more slowly with a halo than the bare-Kepler sqrt(M_central/r).
        let central = 80_000.0;
        let h = Halo::new(DVec3::ZERO, 400_000.0, 45.0);
        let v = |r: f64| ((central + h.enclosed_mass(r)) / r).sqrt();
        let bare = |r: f64| (central / r).sqrt();
        // Between r=30 and r=85 the halo curve stays far flatter.
        let halo_ratio = v(85.0) / v(30.0);
        let bare_ratio = bare(85.0) / bare(30.0);
        assert!(halo_ratio > bare_ratio + 0.2, "halo should flatten: {halo_ratio} vs {bare_ratio}");
    }

    #[test]
    fn add_accelerations_is_additive_and_optional() {
        let bodies = vec![Body::new(DVec3::new(30.0, 0.0, 0.0), DVec3::ZERO, 1.0)];
        let mut acc = vec![DVec3::ZERO];
        add_halo_accelerations(&bodies, &[], 1.0, &mut acc);
        assert_eq!(acc[0], DVec3::ZERO); // empty halo list: no change
        let h = Halo::new(DVec3::ZERO, 400_000.0, 45.0);
        add_halo_accelerations(&bodies, &[h], 1.0, &mut acc);
        assert_eq!(acc[0], h.acceleration(bodies[0].pos, 1.0));
    }
}
