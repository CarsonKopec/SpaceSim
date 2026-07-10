//! Interactive Bevy renderer for `barnes-hut-core`.
//!
//! Spawns a rotating "galaxy" (a heavy central mass with a disk of orbiting
//! bodies), steps the N-body simulation live each frame on the CPU core, and
//! draws every body as a small emissive sphere colored by its speed. Drag with
//! the left mouse button to orbit the camera; scroll to zoom.

use barnes_hut_core::{step_block, Body, DVec3};
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::prelude::*;

// --- Simulation constants (sim units, G = 1) -------------------------------
const N_BODIES: usize = 1500;
const CENTRAL_MASS: f64 = 20_000.0;
const G: f64 = 1.0;
const SOFTENING: f64 = 0.6;
const THETA: f64 = 0.6;
const DT: f64 = 0.02;
const DISK_INNER: f64 = 6.0;
const DISK_OUTER: f64 = 60.0;
const DISK_THICKNESS: f64 = 2.0;

/// Holds the whole simulation state, stepped once per frame.
#[derive(Resource)]
struct Simulation {
    bodies: Vec<Body>,
}

/// Maps a rendered entity back to its index in `Simulation::bodies`.
#[derive(Component)]
struct BodyIndex(usize);

/// Marks the central massive body (rendered larger / brighter).
#[derive(Component)]
struct CentralBody;

/// Orbit-camera state driven by the mouse.
#[derive(Resource)]
struct OrbitCamera {
    yaw: f32,
    pitch: f32,
    radius: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.6,
            pitch: 0.5,
            radius: 160.0,
        }
    }
}

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "SpaceSim — Barnes-Hut N-body".into(),
                ..default()
            }),
            ..default()
        }))
        .insert_resource(ClearColor(Color::srgb(0.01, 0.01, 0.03)))
        .init_resource::<OrbitCamera>()
        .add_systems(Startup, setup)
        .add_systems(Update, (step_simulation, sync_transforms, orbit_camera).chain())
        .add_systems(Update, maybe_exit)
        .run();
}

/// Builds the initial galaxy and spawns all render entities.
fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    orbit: Res<OrbitCamera>,
) {
    let bodies = make_galaxy();

    // Shared sphere mesh for the disk bodies (cheap, low-poly).
    let body_mesh = meshes.add(Sphere::new(0.5).mesh().ico(2).unwrap());
    let central_mesh = meshes.add(Sphere::new(3.0).mesh().ico(3).unwrap());

    // Central body: bright, emissive.
    let central_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.85, 0.4),
        emissive: LinearRgba::rgb(3.0, 2.4, 1.0),
        ..default()
    });
    commands.spawn((
        Mesh3d(central_mesh),
        MeshMaterial3d(central_mat),
        Transform::from_translation(dvec_to_vec3(bodies[0].pos)),
        BodyIndex(0),
        CentralBody,
    ));

    // Disk bodies: one entity each, colored by speed.
    for (i, b) in bodies.iter().enumerate().skip(1) {
        let mat = materials.add(StandardMaterial {
            base_color: speed_color(b.vel.length()),
            emissive: speed_color(b.vel.length()).to_linear() * 0.6,
            ..default()
        });
        commands.spawn((
            Mesh3d(body_mesh.clone()),
            MeshMaterial3d(mat),
            Transform::from_translation(dvec_to_vec3(b.pos)),
            BodyIndex(i),
        ));
    }

    commands.insert_resource(Simulation { bodies });

    // A soft point light at the center plus ambient, so bodies aren't pure
    // silhouettes (the emissive materials do most of the visual work).
    commands.spawn((
        PointLight {
            intensity: 5_000_000.0,
            range: 400.0,
            color: Color::srgb(1.0, 0.9, 0.7),
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));

    // Camera.
    commands.spawn((Camera3d::default(), orbit_transform(&orbit)));
}

/// Headless smoke-test hook: if `SPACESIM_MAX_FRAMES` is set, exit cleanly
/// after that many frames. Used to verify the app boots and runs without a
/// window hanging open; a normal run leaves it unset and runs until closed.
fn maybe_exit(mut frames: Local<u32>, mut exits: MessageWriter<AppExit>) {
    *frames += 1;
    if let Ok(max) = std::env::var("SPACESIM_MAX_FRAMES") {
        if let Ok(m) = max.parse::<u32>() {
            if *frames >= m {
                exits.write(AppExit::Success);
            }
        }
    }
}

/// Advances the simulation one step per frame using per-body block timesteps.
fn step_simulation(mut sim: ResMut<Simulation>) {
    // max_rung=4 lets bodies in the dense inner disk take finer steps than the
    // slow outer ones; eta trades accuracy for speed.
    step_block(&mut sim.bodies, DT, 4, 0.2, THETA, SOFTENING, G);
}

/// Copies simulation positions into entity transforms.
fn sync_transforms(sim: Res<Simulation>, mut q: Query<(&BodyIndex, &mut Transform)>) {
    for (idx, mut tf) in &mut q {
        if let Some(b) = sim.bodies.get(idx.0) {
            tf.translation = dvec_to_vec3(b.pos);
        }
    }
}

/// Mouse-driven orbit camera: left-drag rotates, scroll zooms.
fn orbit_camera(
    mut orbit: ResMut<OrbitCamera>,
    buttons: Res<ButtonInput<MouseButton>>,
    mouse_motion: Res<AccumulatedMouseMotion>,
    mouse_scroll: Res<AccumulatedMouseScroll>,
    mut cam: Query<&mut Transform, With<Camera3d>>,
) {
    if buttons.pressed(MouseButton::Left) {
        let d = mouse_motion.delta;
        orbit.yaw -= d.x * 0.005;
        orbit.pitch = (orbit.pitch - d.y * 0.005).clamp(-1.5, 1.5);
    }
    let scroll = mouse_scroll.delta.y;
    if scroll != 0.0 {
        orbit.radius = (orbit.radius * (1.0 - scroll * 0.1)).clamp(20.0, 600.0);
    }
    if let Ok(mut tf) = cam.single_mut() {
        *tf = orbit_transform(&orbit);
    }
}

fn orbit_transform(orbit: &OrbitCamera) -> Transform {
    let (sy, cy) = orbit.yaw.sin_cos();
    let (sp, cp) = orbit.pitch.sin_cos();
    let pos = Vec3::new(orbit.radius * cp * sy, orbit.radius * sp, orbit.radius * cp * cy);
    Transform::from_translation(pos).looking_at(Vec3::ZERO, Vec3::Y)
}

// --- Initial condition ------------------------------------------------------

/// A heavy central mass surrounded by a thin disk of bodies on near-circular
/// orbits (with a little scatter), so the whole thing rotates like a galaxy.
fn make_galaxy() -> Vec<Body> {
    let mut rng = Rng::new(0x5eed_1234);
    let mut bodies = Vec::with_capacity(N_BODIES);

    // Index 0 is the central body, held at rest at the origin.
    bodies.push(Body::new(DVec3::ZERO, DVec3::ZERO, CENTRAL_MASS));

    for _ in 1..N_BODIES {
        let r = DISK_INNER + (DISK_OUTER - DISK_INNER) * rng.f64().sqrt();
        let angle = rng.f64() * std::f64::consts::TAU;
        let (sa, ca) = angle.sin_cos();
        let z = (rng.f64() - 0.5) * DISK_THICKNESS;
        let pos = DVec3::new(r * ca, z, r * sa);

        // Circular speed for the central mass, with slight randomization.
        let v_circ = (G * CENTRAL_MASS / r).sqrt();
        let speed = v_circ * (0.9 + 0.1 * rng.f64());
        // Tangential direction in the disk plane (perpendicular to radius).
        let vel = DVec3::new(-sa * speed, 0.0, ca * speed);

        let mass = 0.2 + rng.f64() * 0.8;
        bodies.push(Body::new(pos, vel, mass));
    }
    bodies
}

// --- Small helpers ----------------------------------------------------------

fn dvec_to_vec3(p: DVec3) -> Vec3 {
    Vec3::new(p.x as f32, p.y as f32, p.z as f32)
}

/// Blue (slow) → cyan → white/yellow (fast), for a rough velocity field view.
fn speed_color(speed: f64) -> Color {
    let t = (speed / 70.0).clamp(0.0, 1.0) as f32;
    Color::srgb(0.3 + 0.7 * t, 0.5 + 0.4 * t, 1.0 - 0.4 * t)
}

/// Tiny xorshift RNG so the renderer needs no `rand` dependency.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    /// Uniform f64 in [0, 1).
    fn f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
}
