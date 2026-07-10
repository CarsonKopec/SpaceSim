use glam::DVec3;

/// A point mass in the simulation. Positions use f64 (via glam's `DVec3`)
/// rather than f32 because at solar-system-or-larger scales, f32 precision
/// runs out fast — you'd see visible jitter once positions get into the
/// millions of units. Render-layer code can still convert to f32 for the
/// GPU at the last moment (ideally camera-relative, so the precision loss
/// only affects what's already far from the viewer).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub pos: DVec3,
    pub vel: DVec3,
    pub mass: f64,
}

impl Body {
    pub fn new(pos: DVec3, vel: DVec3, mass: f64) -> Self {
        Self { pos, vel, mass }
    }

    pub fn kinetic_energy(&self) -> f64 {
        0.5 * self.mass * self.vel.length_squared()
    }
}
