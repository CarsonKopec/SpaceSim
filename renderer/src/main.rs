//! Interactive Bevy renderer for `barnes-hut-core`.
//!
//! Steps an N-body simulation live on the CPU core each frame and draws every
//! body as a bloom-lit emissive sphere colored by speed, with motion trails, a
//! HUD, and keyboard controls. Two scenarios ship: a single rotating galaxy and
//! a two-galaxy collision.
//!
//! Controls: left-drag orbits, scroll zooms, `Space` pauses, `R` resets,
//! `M` toggles merging (bodies eat each other), `T` toggles trails, `1`/`2`
//! switch scenarios.

use barnes_hut_core::{merge_within, step_block, Body, DVec3};
use bevy::camera::Hdr;
use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::text::FontSize;
use std::collections::VecDeque;

// --- Simulation constants (sim units, G = 1) -------------------------------
const G: f64 = 1.0;
const SOFTENING: f64 = 0.6;
const THETA: f64 = 0.6;
const DT: f64 = 0.02;
const MERGE_DISTANCE: f64 = 1.0;
/// A body this heavy or heavier is drawn as a bright "core" rather than a disk
/// star. Comfortably below either scenario's central mass, above any disk body.
const CORE_MASS_THRESHOLD: f64 = 4_000.0;

// Rendering.
const TRAIL_LEN: usize = 14;
const SPEED_COLOR_MAX: f64 = 80.0;
const SPEED_BUCKETS: usize = 32;

/// The live simulation state, stepped once per frame.
#[derive(Resource)]
struct Simulation {
    bodies: Vec<Body>,
}

/// Runtime toggles driven by the keyboard.
#[derive(Resource)]
struct Controls {
    paused: bool,
    merging: bool,
    trails: bool,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            paused: false,
            merging: false,
            trails: true,
        }
    }
}

/// Which initial condition is active (1 = galaxy, 2 = collision).
#[derive(Resource)]
struct Scenario(u8);

/// Set to request a full rebuild of body entities (after a reset, a scenario
/// switch, or a merge that changed the body count).
#[derive(Resource, Default)]
struct NeedsRespawn(bool);

/// Shared meshes and a speed-bucketed material palette, so respawning bodies
/// (on reset/merge) reuses assets instead of churning thousands of new ones.
#[derive(Resource)]
struct Palette {
    star_mesh: Handle<Mesh>,
    core_mesh: Handle<Mesh>,
    speed_mats: Vec<Handle<StandardMaterial>>,
    core_mat: Handle<StandardMaterial>,
}

/// Links a rendered entity to its body index in [`Simulation`].
#[derive(Component)]
struct BodyEntity(usize);

/// Recent positions for this body's motion trail (newest at the back).
#[derive(Component)]
struct Trail(VecDeque<Vec3>);

/// Color used for this body's trail (its spawn-time speed color).
#[derive(Component)]
struct TrailColor(Color);

/// Marks the HUD text node.
#[derive(Component)]
struct HudText;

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
            radius: 190.0,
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
        .add_plugins(FrameTimeDiagnosticsPlugin::default())
        .insert_resource(ClearColor(Color::srgb(0.005, 0.005, 0.02)))
        .init_resource::<OrbitCamera>()
        .init_resource::<Controls>()
        .init_resource::<NeedsRespawn>()
        .insert_resource(Scenario(1))
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                handle_input,
                step_simulation,
                respawn_bodies,
                sync_transforms,
                draw_trails,
                orbit_camera,
                update_hud,
                maybe_exit,
            )
                .chain(),
        )
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    orbit: Res<OrbitCamera>,
    scenario: Res<Scenario>,
) {
    // Build the shared palette once.
    let star_mesh = meshes.add(Sphere::new(0.5).mesh().ico(2).unwrap());
    let core_mesh = meshes.add(Sphere::new(3.0).mesh().ico(3).unwrap());
    let speed_mats = (0..SPEED_BUCKETS)
        .map(|i| {
            let speed = SPEED_COLOR_MAX * i as f64 / (SPEED_BUCKETS - 1) as f64;
            let c = speed_color(speed);
            materials.add(StandardMaterial {
                base_color: c,
                // Emissive above 1.0 so the HDR camera + bloom makes it glow.
                emissive: c.to_linear() * 3.0,
                ..default()
            })
        })
        .collect();
    let core_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.85, 0.4),
        emissive: LinearRgba::rgb(6.0, 4.5, 2.0),
        ..default()
    });
    let palette = Palette {
        star_mesh,
        core_mesh,
        speed_mats,
        core_mat,
    };

    let bodies = make_scenario(scenario.0);
    spawn_bodies(&mut commands, &palette, &bodies);
    commands.insert_resource(Simulation { bodies });
    commands.insert_resource(palette);

    // A dim central light; the emissive materials do most of the work.
    commands.spawn((
        PointLight {
            intensity: 3_000_000.0,
            range: 500.0,
            color: Color::srgb(1.0, 0.9, 0.7),
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));

    // HDR camera (the `Hdr` marker enables the HDR pipeline) with bloom.
    commands.spawn((
        Camera3d::default(),
        Hdr,
        Bloom::NATURAL,
        orbit_transform(&orbit),
    ));

    // HUD.
    commands.spawn((
        Text::new(""),
        TextFont {
            font_size: FontSize::Px(15.0),
            ..default()
        },
        TextColor(Color::srgb(0.8, 0.85, 1.0)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(8.0),
            left: Val::Px(10.0),
            ..default()
        },
        HudText,
    ));
}

/// Spawns one render entity per body, choosing the core mesh/material for heavy
/// bodies and a speed-bucketed material for disk stars.
fn spawn_bodies(commands: &mut Commands, palette: &Palette, bodies: &[Body]) {
    for (i, b) in bodies.iter().enumerate() {
        let color = speed_color(b.vel.length());
        let (mesh, mat) = if b.mass >= CORE_MASS_THRESHOLD {
            (palette.core_mesh.clone(), palette.core_mat.clone())
        } else {
            (palette.star_mesh.clone(), palette.speed_mats[speed_bucket(b.vel.length())].clone())
        };
        commands.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(mat),
            Transform::from_translation(dvec_to_vec3(b.pos)),
            BodyEntity(i),
            Trail(VecDeque::with_capacity(TRAIL_LEN)),
            TrailColor(color),
        ));
    }
}

/// Keyboard: pause, reset, toggle merge/trails, switch scenarios.
fn handle_input(
    keys: Res<ButtonInput<KeyCode>>,
    mut controls: ResMut<Controls>,
    mut sim: ResMut<Simulation>,
    mut scenario: ResMut<Scenario>,
    mut needs: ResMut<NeedsRespawn>,
) {
    if keys.just_pressed(KeyCode::Space) {
        controls.paused = !controls.paused;
    }
    if keys.just_pressed(KeyCode::KeyM) {
        controls.merging = !controls.merging;
    }
    if keys.just_pressed(KeyCode::KeyT) {
        controls.trails = !controls.trails;
    }
    if keys.just_pressed(KeyCode::KeyR) {
        sim.bodies = make_scenario(scenario.0);
        needs.0 = true;
    }
    if keys.just_pressed(KeyCode::Digit1) && scenario.0 != 1 {
        scenario.0 = 1;
        sim.bodies = make_scenario(1);
        needs.0 = true;
    }
    if keys.just_pressed(KeyCode::Digit2) && scenario.0 != 2 {
        scenario.0 = 2;
        sim.bodies = make_scenario(2);
        needs.0 = true;
    }
}

/// Advances the simulation one step per frame (unless paused), optionally
/// merging colliding bodies.
fn step_simulation(
    mut sim: ResMut<Simulation>,
    controls: Res<Controls>,
    mut needs: ResMut<NeedsRespawn>,
) {
    if controls.paused {
        return;
    }
    step_block(&mut sim.bodies, DT, 4, 0.2, THETA, SOFTENING, G);
    if controls.merging {
        let removed = merge_within(&mut sim.bodies, MERGE_DISTANCE);
        if removed > 0 {
            // Body count (and thus index mapping) changed — rebuild entities.
            needs.0 = true;
        }
    }
}

/// Rebuilds all body entities when [`NeedsRespawn`] is set.
fn respawn_bodies(
    mut commands: Commands,
    mut needs: ResMut<NeedsRespawn>,
    sim: Res<Simulation>,
    palette: Res<Palette>,
    existing: Query<Entity, With<BodyEntity>>,
) {
    if !needs.0 {
        return;
    }
    for e in &existing {
        commands.entity(e).despawn();
    }
    spawn_bodies(&mut commands, &palette, &sim.bodies);
    needs.0 = false;
}

/// Copies simulation positions into entity transforms and updates trail history.
fn sync_transforms(
    sim: Res<Simulation>,
    controls: Res<Controls>,
    mut q: Query<(&BodyEntity, &mut Transform, &mut Trail)>,
) {
    for (be, mut tf, mut trail) in &mut q {
        let Some(b) = sim.bodies.get(be.0) else {
            continue;
        };
        let p = dvec_to_vec3(b.pos);
        tf.translation = p;
        if controls.trails {
            trail.0.push_back(p);
            while trail.0.len() > TRAIL_LEN {
                trail.0.pop_front();
            }
        } else if !trail.0.is_empty() {
            trail.0.clear();
        }
    }
}

/// Draws each body's trail as a fading gizmo linestrip.
fn draw_trails(controls: Res<Controls>, q: Query<(&Trail, &TrailColor)>, mut gizmos: Gizmos) {
    if !controls.trails {
        return;
    }
    for (trail, color) in &q {
        if trail.0.len() < 2 {
            continue;
        }
        // Fade from transparent (oldest) to the body color (newest).
        let n = trail.0.len();
        let base = color.0.to_linear();
        gizmos.linestrip_gradient(trail.0.iter().enumerate().map(|(i, &p)| {
            let a = (i as f32 / (n - 1) as f32) * 0.6;
            (p, base.with_alpha(a))
        }));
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
        orbit.radius = (orbit.radius * (1.0 - scroll * 0.1)).clamp(20.0, 800.0);
    }
    if let Ok(mut tf) = cam.single_mut() {
        *tf = orbit_transform(&orbit);
    }
}

/// Updates the HUD text with FPS, body count, and control hints.
fn update_hud(
    diagnostics: Res<DiagnosticsStore>,
    sim: Res<Simulation>,
    controls: Res<Controls>,
    scenario: Res<Scenario>,
    mut q: Query<&mut Text, With<HudText>>,
) {
    let fps = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0);
    let mut flags = String::new();
    if controls.paused {
        flags.push_str("PAUSED  ");
    }
    if controls.merging {
        flags.push_str("MERGE  ");
    }
    if controls.trails {
        flags.push_str("TRAILS");
    }
    if let Ok(mut text) = q.single_mut() {
        text.0 = format!(
            "FPS {fps:.0}   bodies {}   scenario {}\n{flags}\n\
             [drag] orbit  [scroll] zoom  [Space] pause  [R] reset\n\
             [M] merge  [T] trails  [1] galaxy  [2] collision",
            sim.bodies.len(),
            scenario.0,
        );
    }
}

fn orbit_transform(orbit: &OrbitCamera) -> Transform {
    let (sy, cy) = orbit.yaw.sin_cos();
    let (sp, cp) = orbit.pitch.sin_cos();
    let pos = Vec3::new(orbit.radius * cp * sy, orbit.radius * sp, orbit.radius * cp * cy);
    Transform::from_translation(pos).looking_at(Vec3::ZERO, Vec3::Y)
}

/// Headless smoke-test hook: if `SPACESIM_MAX_FRAMES` is set, exit cleanly
/// after that many frames.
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

// --- Initial conditions -----------------------------------------------------

fn make_scenario(id: u8) -> Vec<Body> {
    match id {
        2 => make_collision(),
        _ => make_galaxy(),
    }
}

/// Parameters for one galaxy: a heavy central mass plus a disk of orbiters.
struct GalaxySpec {
    center: DVec3,
    bulk: DVec3,
    n: usize,
    central_mass: f64,
    inner: f64,
    outer: f64,
}

/// A single galaxy centered at the origin, at rest.
fn make_galaxy() -> Vec<Body> {
    let mut rng = Rng::new(0x5eed_1234);
    let mut bodies = Vec::new();
    add_galaxy(
        &mut bodies,
        &mut rng,
        GalaxySpec {
            center: DVec3::ZERO,
            bulk: DVec3::ZERO,
            n: 1500,
            central_mass: 20_000.0,
            inner: 6.0,
            outer: 60.0,
        },
    );
    bodies
}

/// Two galaxies on a bound collision course, with a small impact parameter so
/// they swing past and tangle rather than colliding dead-on.
fn make_collision() -> Vec<Body> {
    let mut rng = Rng::new(0xc011_1de5);
    let mut bodies = Vec::new();
    add_galaxy(
        &mut bodies,
        &mut rng,
        GalaxySpec {
            center: DVec3::new(-55.0, 0.0, 6.0),
            bulk: DVec3::new(7.0, 0.0, 0.0),
            n: 800,
            central_mass: 12_000.0,
            inner: 5.0,
            outer: 38.0,
        },
    );
    add_galaxy(
        &mut bodies,
        &mut rng,
        GalaxySpec {
            center: DVec3::new(55.0, 0.0, -6.0),
            bulk: DVec3::new(-7.0, 0.0, 0.0),
            n: 800,
            central_mass: 12_000.0,
            inner: 5.0,
            outer: 38.0,
        },
    );
    bodies
}

/// Appends a heavy central mass plus a thin disk of near-circular orbiters,
/// all offset to `spec.center` and given the bulk velocity `spec.bulk`.
fn add_galaxy(bodies: &mut Vec<Body>, rng: &mut Rng, spec: GalaxySpec) {
    bodies.push(Body::new(spec.center, spec.bulk, spec.central_mass));
    for _ in 1..spec.n {
        let r = spec.inner + (spec.outer - spec.inner) * rng.f64().sqrt();
        let angle = rng.f64() * std::f64::consts::TAU;
        let (sa, ca) = angle.sin_cos();
        let z = (rng.f64() - 0.5) * 2.0;
        let pos = spec.center + DVec3::new(r * ca, z, r * sa);

        let v_circ = (G * spec.central_mass / r).sqrt() * (0.9 + 0.1 * rng.f64());
        let vel = spec.bulk + DVec3::new(-sa * v_circ, 0.0, ca * v_circ);

        let mass = 0.2 + rng.f64() * 0.8;
        bodies.push(Body::new(pos, vel, mass));
    }
}

// --- Small helpers ----------------------------------------------------------

fn dvec_to_vec3(p: DVec3) -> Vec3 {
    Vec3::new(p.x as f32, p.y as f32, p.z as f32)
}

fn speed_bucket(speed: f64) -> usize {
    let t = (speed / SPEED_COLOR_MAX).clamp(0.0, 1.0);
    ((t * (SPEED_BUCKETS - 1) as f64).round() as usize).min(SPEED_BUCKETS - 1)
}

/// Blue (slow) → cyan → white/warm (fast), a rough velocity-field view.
fn speed_color(speed: f64) -> Color {
    let t = (speed / SPEED_COLOR_MAX).clamp(0.0, 1.0) as f32;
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
