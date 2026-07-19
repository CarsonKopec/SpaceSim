//! Interactive Bevy renderer / sandbox for `barnes-hut-core`.
//!
//! Steps an N-body simulation live on the CPU core each frame and draws every
//! body as a bloom-lit emissive sphere colored by speed, with motion trails and
//! a HUD. Interactive: fly a thruster ship, spawn bodies, inspect and follow
//! individual bodies, control time, and switch between four scenarios.
//!
//! Controls:
//!   Left-drag orbit · scroll zoom · left-click select
//!   Right-drag on the disk plane: spawn a body (drag sets its velocity)
//!   WASD fly the ship (camera-relative)
//!   Space pause · `.` single-step · `[` `]` slower/faster
//!   F cycle camera focus (origin → ship → selected)
//!   M merge · T trails · R reset · 1/2/3/4 scenarios

// Bevy systems routinely take many parameters and use nested query filter
// types; both are idiomatic here, not smells.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use barnes_hut_core::scene::Scene;
use barnes_hut_core::{
    add_halo_accelerations, merge_within, step_block, step_block_with, total_energy, Body, DVec3,
    GpuBhTree, GpuContext, GpuResident, Halo, Octree,
};
use std::path::PathBuf;
use bevy::asset::RenderAssetUsages;
use bevy::camera::Hdr;
use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::mesh::{PrimitiveTopology, VertexAttributeValues};
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use bevy::text::FontSize;
use bevy::window::PrimaryWindow;
use rayon::prelude::*;
use std::collections::VecDeque;

// --- Simulation constants (sim units, G = 1) -------------------------------
const G: f64 = 1.0;
const SOFTENING: f64 = 0.6;
const THETA: f64 = 0.6;
// --- GPU stepping regimes. Each threshold below governs exactly one thing. ---
/// **Force accuracy.** Coarse opening angle used only past `GPU_FINE_THETA_MAX_N`,
/// where a tighter angle would visit too many nodes to stay real-time; at or
/// below it the GPU uses the fine `THETA`.
const GPU_THETA: f64 = 1.5;
/// See [`GPU_THETA`].
const GPU_FINE_THETA_MAX_N: usize = 100_000;

/// **Build amortization.** The GPU Barnes-Hut tree is rebuilt every this many
/// frames and traversed with the *current* positions in between (temporal
/// reuse). This is used at every N: positions are integrated every frame
/// regardless, so only the forces lag a little — visually seamless — while the
/// dominant per-frame cost (the CPU tree build + node upload) is amortized. The
/// build is cheap at small N too, so rebuilding more often there would buy no
/// smoothness for extra cost; a single uniform interval keeps FPS scaling with N
/// smooth (no regime cliff).
const GPU_TREE_REBUILD_INTERVAL: u32 = 16;

/// GPU opening angle by body count — see [`GPU_THETA`].
fn gpu_theta(n: usize) -> f64 {
    if n <= GPU_FINE_THETA_MAX_N {
        THETA
    } else {
        GPU_THETA
    }
}
const DT: f64 = 0.02;
const MERGE_DISTANCE: f64 = 1.0;
const CORE_MASS_THRESHOLD: f64 = 4_000.0;
const SHIP_THRUST: f64 = 40.0;
const SPAWN_MASS: f64 = 80.0;
const SPAWN_VEL_SCALE: f64 = 0.6;
const MAX_STEPS_PER_FRAME: u32 = 8;
/// Above this body count the ship stops sampling gravity (its per-step CPU tree
/// build would otherwise double the frame's build cost); it coasts on thrust.
const SHIP_GRAVITY_MAX_N: usize = 40_000;

// Rendering.
const TRAIL_LEN: usize = 14;
/// Above this body count the O(n^2) energy readout is skipped (momentum, O(n),
/// still shows) so the HUD never becomes the bottleneck at scale.
const CONSERVATION_MAX_N: usize = 6000;
/// Above this body count trails are auto-suppressed: thousands of gizmo
/// linestrips are both a big per-frame cost and visual mush at that density.
const TRAIL_MAX_N: usize = 4000;
/// **"Are individual bodies visible?"** — the line between the interactive and
/// the at-scale regimes, governing two things that share that one question:
/// 1. *Rendering*: at or below, each body is its own bloom-lit sphere (nicer,
///    with trails, individually clickable); above, a single point-cloud mesh
///    (one entity instead of N — the low ECS/memory footprint that lets 100k–1M
///    run at all; it doesn't raise FPS, physics is the limit).
/// 2. *GPU stepping*: above, positions/velocities stay resident in VRAM (the
///    fast path); below, the CPU-marshaled path keeps `sim.bodies` authoritative
///    for merges and per-body inspection. This is the *same* question — once
///    you're looking at a point cloud you aren't inspecting individual bodies,
///    so the resident path's f32 state and rebuild-stale velocities don't show.
const POINT_CLOUD_N: usize = 50_000;
const SPEED_COLOR_MAX: f64 = 80.0;
const SPEED_BUCKETS: usize = 32;
/// Per-point emissive brightness for the additively-blended point cloud. Kept
/// modest so a lone body in the sparse outskirts is dim, but the thousands of
/// overlapping points in the dense core *sum* (additive) into a hot glowing
/// center — density becomes brightness for free, then bloom spreads it.
const POINT_BRIGHTNESS: f32 = 0.55;

/// Gravitational softening, scaled up with body count. The galaxy disk is a
/// fixed size, so more bodies means a denser system — and the close-encounter
/// force spikes in a dense system are exactly what a *fixed-dt* integrator (the
/// GPU leapfrog) can't resolve, so it spuriously injects energy and the galaxy
/// heats up and disperses. Larger softening caps those spikes; it's the standard
/// collisionless-N-body remedy (matching softening to the resolution scale), and
/// it also reads as a smoother glow at scale. Measured: ~100k needs ~2.0 to stay
/// bound (0.6 drifts dE/E ~+2 in 12 sim-time; 2.0 ~+0.4). Below ~4k the default
/// 0.6 keeps small scenes crisp.
fn softening_for(n: usize) -> f64 {
    (SOFTENING * (n as f64 / 4_000.0).powf(0.37)).clamp(SOFTENING, 4.5)
}

/// The live simulation state, stepped once (or more) per frame.
#[derive(Resource)]
struct Simulation {
    bodies: Vec<Body>,
}

/// Player-controlled probe. Kept out of `Simulation::bodies` (so merges and
/// resets can't reshuffle its index): it feels the galaxy's gravity via an
/// on-the-fly tree query but is light enough not to perturb it back.
#[derive(Resource)]
struct Ship {
    body: Body,
    thrust: DVec3,
}

/// Runtime toggles and time control.
#[derive(Resource)]
struct Controls {
    paused: bool,
    merging: bool,
    trails: bool,
    gpu: bool,
    steps_per_frame: u32,
    single_step: bool,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            paused: false,
            merging: false,
            trails: true,
            gpu: false,
            steps_per_frame: 1,
            single_step: false,
        }
    }
}

/// GPU stepping state. `ctx` is `None` when no GPU adapter is available — the
/// app then falls back to CPU stepping. `acc` caches the last acceleration so
/// leapfrog reuses one force eval per step. `tree` is a GPU-resident Barnes-Hut
/// tree reused across several frames (temporal reuse) so the dominant CPU build
/// cost is amortized; it's rebuilt every `GPU_TREE_REBUILD_INTERVAL` frames or
/// whenever the body count changes.
#[derive(Resource, Default)]
struct GpuStepper {
    ctx: Option<GpuContext>,
    acc: Vec<DVec3>,
    tree: Option<GpuBhTree>,
    frames_since_build: u32,
    /// GPU-resident leapfrog state, used at large N (point-cloud regime, merging
    /// off). When `Some`, positions/velocities live in VRAM and stepping needs no
    /// per-frame upload or acceleration readback — only a position readback for
    /// rendering. `None` on the CPU-marshaled path (small N or merging on).
    resident: Option<GpuResident>,
}

/// Wall-clock time the last physics step took (the `step_simulation` system),
/// so the perf log can separate physics cost from the rest of the frame
/// (rendering, ECS, etc.). Milliseconds.
#[derive(Resource, Default)]
struct PhysicsPerf {
    step_ms: f64,
}

/// Currently selected body index (from left-click picking), if any.
#[derive(Resource, Default)]
struct Selection(Option<usize>);

/// What the camera orbits around.
#[derive(Resource, Default, Clone, Copy, PartialEq)]
enum Focus {
    #[default]
    Origin,
    Ship,
    Selected,
}

/// In-progress right-drag spawn: the disk-plane point where the drag started.
#[derive(Resource, Default)]
struct SpawnDrag(Option<Vec3>);

/// Which initial condition is active. `0` means a loaded scene file (see
/// [`SceneLibrary`]); 1–4 are the built-in scenarios.
#[derive(Resource)]
struct Scenario(u8);

/// Loadable `.ron` scene files (see `barnes_hut_core::scene`). Discovered at
/// startup from `./scenes` and the `SPACESIM_SCENES` dir; **L** cycles through
/// them. This is the "load a design" path — drop a `.ron` in the folder and it
/// shows up, no recompile.
#[derive(Resource, Default)]
struct SceneLibrary {
    paths: Vec<PathBuf>,
    /// Index of the currently loaded scene, if a scene (not a built-in) is live.
    current: Option<usize>,
    /// Display name of the loaded scene, for the HUD.
    name: String,
    /// Rigid dark-matter halos of the live scene, applied as background force
    /// fields by the stepper. Empty for built-in scenarios (which have none).
    halos: Vec<Halo>,
}

impl SceneLibrary {
    /// Load the next scene file (wrapping), returning its bodies and name.
    fn load_next(&mut self) -> Option<(Vec<Body>, String)> {
        if self.paths.is_empty() {
            return None;
        }
        let next = self.current.map_or(0, |i| (i + 1) % self.paths.len());
        let path = &self.paths[next];
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "scene".to_string());
        match Scene::load(path) {
            Ok(scene) => {
                self.current = Some(next);
                self.name = name.clone();
                self.halos = scene.halos();
                Some((scene.build(), name))
            }
            Err(e) => {
                warn!("scene '{}' failed to load: {e}", path.display());
                None
            }
        }
    }
}

/// Scan `./scenes` and `$SPACESIM_SCENES` for `.ron` files, sorted by name.
fn discover_scenes() -> Vec<PathBuf> {
    let mut dirs = vec![PathBuf::from("scenes")];
    if let Ok(extra) = std::env::var("SPACESIM_SCENES") {
        dirs.push(PathBuf::from(extra));
    }
    let mut paths = Vec::new();
    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "ron") {
                    paths.push(p);
                }
            }
        }
    }
    paths.sort();
    paths
}

/// Body count for the galaxy scenario (scenario 1), adjustable live with `-`/`=`.
/// Seeded from `SPACESIM_N` at startup (default 1500). Changing it rebuilds the
/// galaxy — this is how you dial the sim up toward 1M without restarting.
#[derive(Resource)]
struct GalaxyCount(usize);

/// Discrete scale steps the `-`/`=` keys walk through. Chosen to span the
/// interactive range (a couple thousand) up to the 1M stress test.
const GALAXY_PRESETS: [usize; 9] = [
    1_500, 5_000, 25_000, 50_000, 100_000, 250_000, 500_000, 750_000, 1_000_000,
];

/// Next preset above (or below) `current`. Works even when `current` isn't an
/// exact preset (e.g. a custom `SPACESIM_N`): jumps to the nearest step in the
/// requested direction, and stays put at the ends.
fn step_galaxy_count(current: usize, up: bool) -> usize {
    if up {
        GALAXY_PRESETS.iter().copied().find(|&p| p > current)
    } else {
        GALAXY_PRESETS.iter().copied().rev().find(|&p| p < current)
    }
    .unwrap_or(current)
}

/// Live conservation tracking: the total energy and momentum of the body
/// system at the last baseline (scenario load / reset), and the most recent
/// sampled values, so the HUD can show drift. Merges and spawns intentionally
/// count as drift — they really do change the system.
#[derive(Resource, Default)]
struct Conservation {
    e0: f64,
    p0: DVec3,
    e: f64,
    p: DVec3,
}

/// Request a full rebuild of body entities (after reset / scenario switch /
/// merge / spawn that changed the body list).
#[derive(Resource, Default)]
struct NeedsRespawn(bool);

/// Shared meshes and a speed-bucketed material palette, so respawning bodies
/// reuses assets instead of churning thousands of new ones.
#[derive(Resource)]
struct Palette {
    star_mesh: Handle<Mesh>,
    core_mesh: Handle<Mesh>,
    speed_mats: Vec<Handle<StandardMaterial>>,
    core_mat: Handle<StandardMaterial>,
    /// Unlit, vertex-colored material for the high-N point cloud.
    point_mat: Handle<StandardMaterial>,
}

#[derive(Component)]
struct BodyEntity(usize);
/// The single point-cloud entity used to render bodies at high N.
#[derive(Component)]
struct PointCloudEntity;
#[derive(Component)]
struct Trail(VecDeque<Vec3>);
#[derive(Component)]
struct TrailColor(Color);
#[derive(Component)]
struct ShipEntity;
#[derive(Component)]
struct HudText;

/// Orbit-camera state driven by the mouse, orbiting around `focus`.
#[derive(Resource)]
struct OrbitCamera {
    yaw: f32,
    pitch: f32,
    radius: f32,
    focus: Vec3,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.6,
            pitch: 0.5,
            radius: 190.0,
            focus: Vec3::ZERO,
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
        // `SPACESIM_GPU=1` starts in GPU stepping mode (for headless perf runs);
        // it still falls back to CPU if no adapter is found.
        .insert_resource(Controls {
            gpu: std::env::var("SPACESIM_GPU").is_ok(),
            ..default()
        })
        .init_resource::<Selection>()
        .init_resource::<Focus>()
        .init_resource::<SpawnDrag>()
        .init_resource::<NeedsRespawn>()
        .init_resource::<PhysicsPerf>()
        .insert_resource(SceneLibrary {
            paths: discover_scenes(),
            ..default()
        })
        .insert_resource(Scenario(1))
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                handle_input,
                control_ship,
                step_simulation,
                respawn_bodies,
                sync_transforms,
                update_point_cloud,
                pick_body,
                spawn_body,
                draw_overlays,
                update_camera,
                update_conservation,
                update_hud,
                capture_screenshot,
                maybe_exit,
                log_perf,
            )
                .chain(),
        )
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut scenario: ResMut<Scenario>,
    mut scenes: ResMut<SceneLibrary>,
    controls: Res<Controls>,
) {
    let star_mesh = meshes.add(Sphere::new(0.5).mesh().ico(2).unwrap());
    let core_mesh = meshes.add(Sphere::new(3.0).mesh().ico(3).unwrap());
    let speed_mats = (0..SPEED_BUCKETS)
        .map(|i| {
            let speed = SPEED_COLOR_MAX * i as f64 / (SPEED_BUCKETS - 1) as f64;
            let c = speed_color(speed);
            materials.add(StandardMaterial {
                base_color: c,
                emissive: c.to_linear() * 3.0,
                ..default()
            })
        })
        .collect();
    let core_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.85, 0.4),
        emissive: LinearRgba::rgb(11.0, 8.0, 3.6),
        ..default()
    });
    // Additive so overlapping points accumulate (the dense core glows), unlit so
    // the per-vertex HDR colors pass straight through to bloom.
    let point_mat = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        unlit: true,
        alpha_mode: AlphaMode::Add,
        ..default()
    });
    let palette = Palette {
        star_mesh,
        core_mesh,
        speed_mats,
        core_mat,
        point_mat,
    };

    // Galaxy body count: seeded from `SPACESIM_N` (default 1500), then
    // adjustable live with `-`/`=`.
    let galaxy_n = std::env::var("SPACESIM_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1500);
    // `SPACESIM_SCENE=<name>` boots directly into a loaded scene (match by file
    // stem, e.g. "atom"); otherwise the built-in galaxy scenario.
    let bodies = match std::env::var("SPACESIM_SCENE").ok().and_then(|want| {
        let idx = scenes
            .paths
            .iter()
            .position(|p| p.file_stem().is_some_and(|s| s == want.as_str()))?;
        let scene = Scene::load(&scenes.paths[idx]).ok()?;
        Some((idx, want, scene.halos(), scene.build()))
    }) {
        Some((idx, name, halos, b)) => {
            scenario.0 = 0;
            scenes.current = Some(idx);
            scenes.name = name.clone();
            scenes.halos = halos;
            info!("loaded scene '{name}' · {} bodies", b.len());
            b
        }
        None => {
            let b = make_scenario(scenario.0, galaxy_n);
            info!(
                "scenario {} · {} bodies · {} stepping requested",
                scenario.0,
                b.len(),
                if controls.gpu { "GPU" } else { "CPU" }
            );
            b
        }
    };
    spawn_representation(&mut commands, &mut meshes, &palette, &bodies);
    let (e0, p0) = baseline(&bodies);
    commands.insert_resource(Conservation {
        e0,
        p0,
        e: e0,
        p: p0,
    });
    commands.insert_resource(GalaxyCount(galaxy_n));
    commands.insert_resource(Simulation { bodies });
    commands.insert_resource(palette);
    commands.insert_resource(Ship {
        body: init_ship(),
        thrust: DVec3::ZERO,
    });

    // GPU stepping context (falls back to CPU if no adapter).
    let gpu = GpuContext::new();
    match &gpu {
        Ok(c) => info!("GPU stepping available: {}", c.adapter_name()),
        Err(e) => warn!("GPU stepping unavailable ({e}); CPU only"),
    }
    commands.insert_resource(GpuStepper {
        ctx: gpu.ok(),
        ..default()
    });

    spawn_starfield(&mut commands, &mut meshes, &mut materials);

    // Ship entity: a bright green sphere.
    let ship_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.5, 1.0, 0.6),
        emissive: LinearRgba::rgb(0.6, 4.0, 1.2),
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Sphere::new(1.4).mesh().ico(2).unwrap())),
        MeshMaterial3d(ship_mat),
        Transform::from_translation(dvec_to_vec3(init_ship().pos)),
        ShipEntity,
    ));

    commands.spawn((
        PointLight {
            intensity: 3_000_000.0,
            range: 500.0,
            color: Color::srgb(1.0, 0.9, 0.7),
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));

    commands.spawn((
        Camera3d::default(),
        Hdr,
        // A touch stronger than NATURAL so the nucleus blazes and the arms
        // shimmer, like a long-exposure astrophoto.
        Bloom {
            intensity: 0.28,
            ..Bloom::NATURAL
        },
        // Extend the far plane so the distant starfield isn't clipped.
        Projection::from(PerspectiveProjection {
            far: 8000.0,
            ..default()
        }),
        Transform::default(),
    ));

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

/// Scatters a static field of distant emissive "stars" as a backdrop. They
/// never move or update, and share one mesh + a few materials, so they batch
/// into almost nothing.
fn spawn_starfield(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let mesh = meshes.add(Sphere::new(2.0).mesh().ico(1).unwrap());
    let mats: Vec<Handle<StandardMaterial>> = [
        (1.0, 1.0, 1.1),
        (0.7, 0.8, 1.2),
        (1.2, 1.0, 0.7),
    ]
    .iter()
    .map(|&(r, g, b)| {
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.9, 0.9, 1.0),
            emissive: LinearRgba::rgb(r, g, b),
            unlit: true,
            ..default()
        })
    })
    .collect();

    let mut rng = Rng::new(0x00da_7a5e);
    for _ in 0..1500 {
        // Uniform direction on the sphere.
        let z = rng.f64() * 2.0 - 1.0;
        let a = rng.f64() * std::f64::consts::TAU;
        let rxy = (1.0 - z * z).sqrt();
        let dir = Vec3::new((rxy * a.cos()) as f32, z as f32, (rxy * a.sin()) as f32);
        let dist = 1400.0 + rng.f64() as f32 * 500.0;
        let mat = mats[(rng.f64() * mats.len() as f64) as usize % mats.len()].clone();
        commands.spawn((
            Mesh3d(mesh.clone()),
            MeshMaterial3d(mat),
            Transform::from_translation(dir * dist).with_scale(Vec3::splat(0.6 + rng.f64() as f32)),
        ));
    }
}

/// Spawns the render representation for the bodies: individual spheres at low
/// N, or a single point-cloud entity above `POINT_CLOUD_N`. The caller must
/// have despawned any previous representation first.
fn spawn_representation(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    palette: &Palette,
    bodies: &[Body],
) {
    if bodies.len() > POINT_CLOUD_N {
        let mesh = meshes.add(new_point_mesh(bodies));
        commands.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(palette.point_mat.clone()),
            Transform::default(),
            // The cloud's vertices move every frame (and can drift far — an
            // off-center or dispersing galaxy), but the mesh AABB is only
            // computed once, so Bevy would frustum-cull the whole thing once the
            // bodies leave that stale box. Never cull it.
            NoFrustumCulling,
            PointCloudEntity,
        ));
        return;
    }
    for (i, b) in bodies.iter().enumerate() {
        let color = speed_color(b.vel.length());
        let (mesh, mat, scale) = if b.mass >= CORE_MASS_THRESHOLD {
            (palette.core_mesh.clone(), palette.core_mat.clone(), 1.0)
        } else {
            (
                palette.star_mesh.clone(),
                palette.speed_mats[speed_bucket(b.vel.length())].clone(),
                body_scale(b.mass),
            )
        };
        commands.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(mat),
            Transform::from_translation(dvec_to_vec3(b.pos)).with_scale(Vec3::splat(scale)),
            BodyEntity(i),
            Trail(VecDeque::with_capacity(TRAIL_LEN)),
            TrailColor(color),
        ));
    }
}

/// Builds a `PointList` mesh with one vertex per body, colored like a real
/// galaxy: a warm golden bulge grading into a cooler blue-white disk, with a
/// scattering of hot-blue O/B associations and pink H-II knots that give the
/// spiral arms their character (see [`galaxy_star_color`]). Only positions are
/// rewritten each frame (see `update_point_cloud`); colors are set once here —
/// a star keeps its color as the disk evolves.
fn new_point_mesh(bodies: &[Body]) -> Mesh {
    let positions: Vec<[f32; 3]> = bodies.iter().map(|b| dvec_to_vec3(b.pos).to_array()).collect();
    // Galactic centers: the massive "core" bodies. Stars are colored by distance
    // to the nearest one, so a two-galaxy scene gets two warm cores. Falls back
    // to the origin if a cloud has no massive body.
    let cores: Vec<Vec3> = bodies
        .iter()
        .filter(|b| b.mass >= CORE_MASS_THRESHOLD)
        .map(|b| dvec_to_vec3(b.pos))
        .collect();
    let colors: Vec<[f32; 4]> = positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let p = Vec3::from_array(*p);
            if bodies[i].mass >= CORE_MASS_THRESHOLD {
                // The core itself: a brilliant warm-white point.
                let b = POINT_BRIGHTNESS * 4.0;
                return [1.7 * b, 1.35 * b, 0.85 * b, 1.0];
            }
            let r = cores
                .iter()
                .map(|c| p.distance(*c))
                .fold(f32::INFINITY, f32::min);
            let r = if r.is_finite() { r } else { p.length() };
            let [cr, cg, cb] = galaxy_star_color(r, hash_u64(i as u64));
            [cr * POINT_BRIGHTNESS, cg * POINT_BRIGHTNESS, cb * POINT_BRIGHTNESS, 1.0]
        })
        .collect();
    let mut mesh = Mesh::new(PrimitiveTopology::PointList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh
}

/// Linear-RGB HDR color of a galaxy star at galactocentric distance `r`, with
/// a per-star `hash` selecting its stellar population. Old, metal-rich stars
/// dominate the bulge (warm yellow-white); the disk is a cooler main-sequence
/// mix; and a minority of hot blue O/B stars, pink H-II regions, and orange
/// giants are sprinkled through the disk to light up the arms. Values can exceed
/// 1 (the point cloud is additive HDR → bloom), so the bright core blooms white.
fn galaxy_star_color(r: f32, hash: u64) -> [f32; 3] {
    let pop = (hash & 0xffff) as f32 / 65535.0; // population selector
    let jit = ((hash >> 16) & 0xffff) as f32 / 65535.0; // per-star brightness jitter
    let lerp = |a: [f32; 3], b: [f32; 3], t: f32| {
        let t = t.clamp(0.0, 1.0);
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
    };

    // Bulge weight: 1 at the center, gone by r≈20.
    let bulge = (1.0 - r / 20.0).clamp(0.0, 1.0);
    // The disk is a young, blue-white population — bluer toward the rim. The
    // bulge is an old, golden one. Blend smoothly so the center is gold and the
    // disk is blue, with no seam.
    let disk = lerp([0.6, 0.75, 1.0], [0.4, 0.6, 1.0], (r / 75.0).clamp(0.0, 1.0));
    let gold = [1.0, 0.75, 0.38];
    let normal = lerp(disk, gold, bulge);

    // Rare, bright populations sprinkled through the *disk* give the arms their
    // real color: hot blue O/B associations and pink H-II star-forming knots,
    // plus scattered orange giants. The bulge gets a few red giants.
    let in_disk = bulge < 0.5;
    let (mut col, mut boost) = if in_disk && pop < 0.13 {
        ([0.33, 0.55, 1.0], 2.7) // hot blue O/B association
    } else if in_disk && pop < 0.19 {
        ([1.0, 0.3, 0.62], 2.9) // pink H-II / emission nebula
    } else if in_disk && pop < 0.3 {
        ([1.0, 0.58, 0.3], 1.3) // orange giant
    } else if !in_disk && pop < 0.1 {
        ([1.0, 0.52, 0.28], 1.1) // red giant in the bulge
    } else {
        (normal, 1.0)
    };

    // Brightness: golden bulge brightest (but not blown to white), disk moderate
    // so dense arms read blue rather than saturating, dimming toward the rim.
    let bright = (0.4 + 0.62 * bulge - 0.15 * (r / 90.0).clamp(0.0, 1.0)) * (0.7 + 0.6 * jit);
    boost *= bright.max(0.12);
    col[0] *= boost;
    col[1] *= boost;
    col[2] *= boost;
    col
}

/// A cheap integer hash (splitmix64 finalizer) for per-star variety.
fn hash_u64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Rewrites the point cloud's vertex positions from the simulation each frame.
fn update_point_cloud(
    sim: Res<Simulation>,
    q: Query<&Mesh3d, With<PointCloudEntity>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let Ok(handle) = q.single() else {
        return;
    };
    let Some(mut mesh) = meshes.get_mut(&handle.0) else {
        return;
    };
    if let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        positions
            .par_iter_mut()
            .zip(sim.bodies.par_iter())
            .for_each(|(p, b)| *p = dvec_to_vec3(b.pos).to_array());
    }
}

/// Keyboard: pause/time, toggles, reset, scenarios, camera focus.
fn handle_input(
    keys: Res<ButtonInput<KeyCode>>,
    mut controls: ResMut<Controls>,
    mut sim: ResMut<Simulation>,
    mut ship: ResMut<Ship>,
    mut scenario: ResMut<Scenario>,
    mut focus: ResMut<Focus>,
    mut selection: ResMut<Selection>,
    mut needs: ResMut<NeedsRespawn>,
    mut cons: ResMut<Conservation>,
    mut stepper: ResMut<GpuStepper>,
    mut galaxy: ResMut<GalaxyCount>,
    mut scenes: ResMut<SceneLibrary>,
) {
    if keys.just_pressed(KeyCode::Space) {
        controls.paused = !controls.paused;
        info!("{}", if controls.paused { "paused" } else { "running" });
    }
    if keys.just_pressed(KeyCode::KeyG) && stepper.ctx.is_some() {
        controls.gpu = !controls.gpu;
        stepper.acc.clear();
        stepper.tree = None;
        stepper.resident = None;
        info!(
            "stepping → {}",
            if controls.gpu { "GPU Barnes-Hut" } else { "CPU block" }
        );
    }
    if keys.just_pressed(KeyCode::Period) {
        controls.single_step = true;
    }
    if keys.just_pressed(KeyCode::BracketLeft) {
        controls.steps_per_frame = controls.steps_per_frame.saturating_sub(1).max(1);
        info!("steps/frame → {}", controls.steps_per_frame);
    }
    if keys.just_pressed(KeyCode::BracketRight) {
        controls.steps_per_frame = (controls.steps_per_frame + 1).min(MAX_STEPS_PER_FRAME);
        info!("steps/frame → {}", controls.steps_per_frame);
    }
    if keys.just_pressed(KeyCode::KeyM) {
        controls.merging = !controls.merging;
        info!("merging → {}", if controls.merging { "on" } else { "off" });
    }
    if keys.just_pressed(KeyCode::KeyT) {
        controls.trails = !controls.trails;
        info!("trails → {}", if controls.trails { "on" } else { "off" });
    }
    if keys.just_pressed(KeyCode::KeyF) {
        *focus = match *focus {
            Focus::Origin => Focus::Ship,
            Focus::Ship => Focus::Selected,
            Focus::Selected => Focus::Origin,
        };
    }
    let reset = keys.just_pressed(KeyCode::KeyR);
    let switch = [
        (KeyCode::Digit1, 1u8),
        (KeyCode::Digit2, 2),
        (KeyCode::Digit3, 3),
        (KeyCode::Digit4, 4),
    ]
    .iter()
    .find(|(k, _)| keys.just_pressed(*k))
    .map(|(_, id)| *id);

    // `-` / `=` (and numpad -/+) step the galaxy body count through the scale
    // presets. This forces the galaxy scenario, since that's the only one whose
    // size is parameterized.
    let down = keys.just_pressed(KeyCode::Minus) || keys.just_pressed(KeyCode::NumpadSubtract);
    let up = keys.just_pressed(KeyCode::Equal) || keys.just_pressed(KeyCode::NumpadAdd);
    let mut resized = false;
    if down || up {
        let next = step_galaxy_count(galaxy.0, up);
        if next != galaxy.0 {
            galaxy.0 = next;
            resized = true;
        }
    }

    // L: load the next scene file (an atom, a ringed planet, …). Scenario 0 is
    // the "a scene is loaded" marker.
    let mut scene_loaded = false;
    if keys.just_pressed(KeyCode::KeyL) {
        if let Some((bodies, name)) = scenes.load_next() {
            sim.bodies = bodies;
            scenario.0 = 0;
            scene_loaded = true;
            info!("loaded scene '{name}' · {} bodies", sim.bodies.len());
        } else if scenes.paths.is_empty() {
            info!("no scenes found (drop .ron files in ./scenes)");
        }
    }

    if let Some(id) = switch {
        scenario.0 = id;
        scenes.current = None;
        scenes.halos.clear();
    }
    if resized {
        scenario.0 = 1;
        scenes.current = None;
        scenes.halos.clear();
    }

    // R reloads the current scene if one is live, else rebuilds the built-in.
    let reload_scene = reset && scenes.current.is_some();
    let rebuild_builtin = switch.is_some() || resized || (reset && !reload_scene);
    if rebuild_builtin {
        sim.bodies = make_scenario(scenario.0, galaxy.0);
    } else if reload_scene {
        if let Some(scene) = scenes.current.and_then(|i| Scene::load(&scenes.paths[i]).ok()) {
            sim.bodies = scene.build();
            scenes.halos = scene.halos();
        }
    }

    if rebuild_builtin || reload_scene || scene_loaded {
        ship.body = init_ship();
        ship.thrust = DVec3::ZERO;
        selection.0 = None;
        needs.0 = true;
        stepper.acc.clear();
        stepper.tree = None;
        stepper.resident = None;
        // New baseline for the conservation readout (skips O(n²) energy at
        // large N so reset stays instant).
        let (e0, p0) = baseline(&sim.bodies);
        *cons = Conservation {
            e0,
            p0,
            e: e0,
            p: p0,
        };
        if rebuild_builtin {
            let how = if resized { "resized" } else { "reset" };
            info!("{how} scenario {} · {} bodies", scenario.0, sim.bodies.len());
        }
    }
}

/// Samples total energy and momentum periodically (it's O(n^2), so not every
/// frame) for the conservation HUD.
fn update_conservation(sim: Res<Simulation>, mut cons: ResMut<Conservation>, mut frame: Local<u32>) {
    *frame = frame.wrapping_add(1);
    // Energy is O(n^2); skip it above a threshold so the readout never becomes
    // the bottleneck (momentum is O(n) and stays cheap).
    if !(*frame).is_multiple_of(15) || sim.bodies.len() > CONSERVATION_MAX_N {
        return;
    }
    let (e, p) = energy_momentum(&sim.bodies);
    cons.e = e;
    cons.p = p;
}

/// Reads WASD and turns it into a camera-relative thrust vector in the disk
/// plane, stored for `step_simulation` to apply.
fn control_ship(
    keys: Res<ButtonInput<KeyCode>>,
    mut ship: ResMut<Ship>,
    cam: Query<&Transform, With<Camera3d>>,
) {
    let Ok(cam_tf) = cam.single() else {
        return;
    };
    // Camera forward / right, flattened into the xz (disk) plane.
    let flat = |v: Vec3| {
        let f = Vec3::new(v.x, 0.0, v.z);
        if f.length_squared() > 1e-6 {
            f.normalize()
        } else {
            Vec3::ZERO
        }
    };
    let fwd = flat(*cam_tf.forward());
    let right = flat(*cam_tf.right());
    let mut dir = Vec3::ZERO;
    if keys.pressed(KeyCode::KeyW) {
        dir += fwd;
    }
    if keys.pressed(KeyCode::KeyS) {
        dir -= fwd;
    }
    if keys.pressed(KeyCode::KeyD) {
        dir += right;
    }
    if keys.pressed(KeyCode::KeyA) {
        dir -= right;
    }
    ship.thrust = if dir.length_squared() > 1e-6 {
        let d = dir.normalize();
        DVec3::new(d.x as f64, 0.0, d.z as f64) * SHIP_THRUST
    } else {
        DVec3::ZERO
    };
}

/// Advances the simulation (unless paused), applies ship thrust + gravity, and
/// optionally merges colliding bodies. CPU mode runs the block-timestep
/// integrator; GPU mode runs a symplectic leapfrog with GPU Barnes-Hut forces
/// (`gpu_step`). Both conserve energy comparably; forces match closely (the GPU
/// tree is monopole, the CPU tree adds quadrupoles), so the modes look alike.
fn step_simulation(
    mut sim: ResMut<Simulation>,
    mut ship: ResMut<Ship>,
    mut controls: ResMut<Controls>,
    mut needs: ResMut<NeedsRespawn>,
    mut stepper: ResMut<GpuStepper>,
    mut perf: ResMut<PhysicsPerf>,
    scenes: Res<SceneLibrary>,
) {
    let n = if controls.paused {
        u32::from(controls.single_step)
    } else {
        controls.steps_per_frame
    };
    controls.single_step = false;
    let use_gpu = controls.gpu && stepper.ctx.is_some();
    let halos = &scenes.halos;

    let t0 = std::time::Instant::now();
    for _ in 0..n {
        if use_gpu {
            gpu_step(&mut sim.bodies, &mut stepper, controls.merging, halos);
        } else {
            let soft = softening_for(sim.bodies.len());
            cpu_step(&mut sim.bodies, soft, halos);
        }
        if controls.merging {
            let removed = merge_within(&mut sim.bodies, MERGE_DISTANCE);
            if removed > 0 {
                needs.0 = true;
                stepper.acc.clear();
                stepper.tree = None;
                stepper.resident = None;
                info!("merged {removed} bodies → {} remain", sim.bodies.len());
            }
        }
        // Integrate the ship (semi-implicit Euler) with gravity + player
        // thrust. The gravity query needs a CPU tree; above SHIP_GRAVITY_MAX_N
        // that per-step O(n) build would dominate, so the ship coasts on thrust
        // alone there (it's a probe, not a science object).
        let thrust = ship.thrust;
        let mut b = ship.body;
        let grav = if sim.bodies.len() <= SHIP_GRAVITY_MAX_N {
            Octree::build(&sim.bodies, THETA, softening_for(sim.bodies.len()), G)
                .acceleration_at(b.pos, None)
        } else {
            DVec3::ZERO
        };
        b.vel += (grav + thrust) * DT;
        b.pos += b.vel * DT;
        ship.body = b;
    }
    if n > 0 {
        perf.step_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }
}

/// One GPU-forced leapfrog step. Dispatches between two paths:
/// - **Resident** (large N, merging off): positions/velocities live in VRAM and
///   are stepped by a GPU integrate kernel — no per-frame position upload or
///   acceleration readback, only a position readback for rendering. This is the
///   fast path; at 1M the per-frame cost was dominated by CPU↔GPU marshaling.
/// - **Marshaled** (small N, or merging on): the classic path — read
///   accelerations back and kick/drift on the CPU (f64) — so `sim.bodies` stays
///   authoritative for merges, the ship, and inspection.
/// CPU block-timestep step. With no halos this is the plain [`step_block`]; with
/// halos it drives the same block scheme via [`step_block_with`], adding each
/// rigid halo's analytic acceleration on top of the Barnes-Hut force so the disk
/// feels the flat-rotation-curve field it was sized for.
fn cpu_step(bodies: &mut [Body], soft: f64, halos: &[Halo]) {
    if halos.is_empty() {
        step_block(bodies, DT, 4, 0.2, THETA, soft, G);
        return;
    }
    step_block_with(bodies, DT, 4, 0.2, soft, |b, active| {
        let tree = Octree::build(b, THETA, soft, G);
        active
            .iter()
            .map(|&i| {
                let mut a = tree.acceleration_at(b[i].pos, Some(i));
                for h in halos {
                    a += h.acceleration(b[i].pos, G);
                }
                a
            })
            .collect()
    });
}

fn gpu_step(bodies: &mut [Body], stepper: &mut GpuStepper, merging: bool, halos: &[Halo]) {
    // Resident state lives in the current tree's Morton order; merges (which
    // change the body list) and small-N interactivity want CPU-authoritative
    // bodies, so use it only in the point-cloud regime with merging off. Halo
    // scenes also stay off the resident path: the halo field is applied during
    // the CPU integrate step, which the resident (GPU-integrated) path skips.
    if bodies.len() > POINT_CLOUD_N && !merging && halos.is_empty() {
        gpu_step_resident(bodies, stepper);
    } else {
        // Leaving the resident path: pull full state (pos+vel) back to `bodies`
        // before dropping it, so the marshaled path (and merges) see truth.
        if stepper.resident.is_some() {
            resident_sync_to_bodies(bodies, stepper);
            stepper.resident = None;
            stepper.acc.clear();
        }
        gpu_step_marshaled(bodies, stepper, halos);
    }
}

/// Copy the resident GPU state (positions and velocities) back into `bodies`
/// (body order). Used on tree rebuilds (the Morton order changes) and when
/// leaving the resident path.
fn resident_sync_to_bodies(bodies: &mut [Body], stepper: &GpuStepper) {
    if let (Some(ctx), Some(tree), Some(res)) =
        (&stepper.ctx, &stepper.tree, &stepper.resident)
    {
        let p = ctx.resident_positions(tree, res);
        let v = ctx.resident_velocities(tree, res);
        for (b, (np, nv)) in bodies.iter_mut().zip(p.iter().zip(v.iter())) {
            b.pos = *np;
            b.vel = *nv;
        }
    }
}

/// GPU-resident leapfrog step. Rebuilds the tree on the reuse cadence (syncing
/// state back to `bodies` first, since the new tree's Morton order differs, then
/// re-uploading), advances one KDK step on the GPU, and reads positions back for
/// rendering. Velocities stay in VRAM between rebuilds (nothing on this path
/// reads `bodies.vel`: merging is off and the ship coasts at this N).
fn gpu_step_resident(bodies: &mut [Body], stepper: &mut GpuStepper) {
    let n = bodies.len();
    let ctx = stepper.ctx.as_ref().expect("gpu_step without a context");
    let n_changed = stepper
        .tree
        .as_ref()
        .is_none_or(|t| t.body_count() != n)
        || stepper.resident.is_none();
    let stale = stepper.frames_since_build >= GPU_TREE_REBUILD_INTERVAL;

    if stale || n_changed {
        // On a periodic rebuild the resident state is authoritative, so pull it
        // back into `bodies` before rebuilding the tree from it.
        if !n_changed {
            resident_sync_to_bodies(bodies, stepper);
        } else if let (Some(tree), Some(res)) = (&stepper.tree, &stepper.resident) {
            // Body count changed under us (e.g. a spawned body) while velocities
            // were resident-only. Positions are synced every frame, but recover
            // velocities for the bodies the old resident still covers; any new
            // body keeps the velocity already in `bodies`.
            let v = ctx.resident_velocities(tree, res);
            for (b, nv) in bodies.iter_mut().zip(v.iter()) {
                b.vel = *nv;
            }
        }
        let tree = ctx.build_bh_tree(bodies, gpu_theta(n), softening_for(n), G);
        if n_changed {
            stepper.resident = Some(ctx.resident_new(&tree, bodies, DT));
        } else {
            ctx.resident_resync(&tree, stepper.resident.as_ref().unwrap(), bodies);
        }
        stepper.tree = Some(tree);
        stepper.frames_since_build = 0;
    }
    stepper.frames_since_build += 1;

    let tree = stepper.tree.as_ref().unwrap();
    let res = stepper.resident.as_ref().unwrap();
    ctx.resident_step(tree, res);
    // Positions back to `bodies` for rendering (velocities stay resident).
    let p = ctx.resident_positions(tree, res);
    for (b, np) in bodies.iter_mut().zip(p.iter()) {
        b.pos = *np;
    }
}

/// CPU-marshaled KDK leapfrog using GPU **Barnes-Hut** forces: read
/// accelerations back and kick/drift on the CPU (f64), keeping `bodies`
/// authoritative for merges and inspection. Symplectic and, with correct
/// forces, conserves energy as well as the CPU block integrator. The tree is
/// reused across frames (`GPU_TREE_REBUILD_INTERVAL`).
fn gpu_step_marshaled(bodies: &mut [Body], stepper: &mut GpuStepper, halos: &[Halo]) {
    // Rebuild the tree if stale, missing, or built for a different body count.
    let stale = stepper.frames_since_build >= GPU_TREE_REBUILD_INTERVAL;
    let mismatch = stepper
        .tree
        .as_ref()
        .is_none_or(|t| t.body_count() != bodies.len());
    if stale || mismatch {
        stepper.tree = Some(
            stepper
                .ctx
                .as_ref()
                .expect("gpu_step without a context")
                .build_bh_tree(bodies, gpu_theta(bodies.len()), softening_for(bodies.len()), G),
        );
        stepper.frames_since_build = 0;
        stepper.acc.clear();
    }
    stepper.frames_since_build += 1;

    // GPU Barnes-Hut force from the luminous bodies, plus the rigid halo field
    // (a no-op when `halos` is empty).
    let force = |stepper: &GpuStepper, bodies: &[Body]| {
        let mut acc = stepper
            .ctx
            .as_ref()
            .unwrap()
            .accelerations_cached(stepper.tree.as_ref().unwrap(), bodies);
        add_halo_accelerations(bodies, halos, G, &mut acc);
        acc
    };

    if stepper.acc.len() != bodies.len() {
        stepper.acc = force(stepper, bodies);
    }
    // Kick (half), using the force from the end of the previous step.
    half_kick(bodies, &stepper.acc);
    // Drift (parallel over 1M bodies).
    bodies.par_iter_mut().for_each(|b| b.pos += b.vel * DT);
    // New forces (against the reused tree), then the closing half-kick.
    stepper.acc = force(stepper, bodies);
    half_kick(bodies, &stepper.acc);
}

/// Parallel half-kick: `v += a * dt/2` for every body.
fn half_kick(bodies: &mut [Body], acc: &[DVec3]) {
    bodies
        .par_iter_mut()
        .zip(acc.par_iter())
        .for_each(|(b, a)| b.vel += *a * (0.5 * DT));
}

fn respawn_bodies(
    mut commands: Commands,
    mut needs: ResMut<NeedsRespawn>,
    sim: Res<Simulation>,
    palette: Res<Palette>,
    mut meshes: ResMut<Assets<Mesh>>,
    existing: Query<Entity, Or<(With<BodyEntity>, With<PointCloudEntity>)>>,
) {
    if !needs.0 {
        return;
    }
    for e in &existing {
        commands.entity(e).despawn();
    }
    spawn_representation(&mut commands, &mut meshes, &palette, &sim.bodies);
    needs.0 = false;
}

/// Copies simulation + ship positions into transforms and updates trails.
fn sync_transforms(
    sim: Res<Simulation>,
    ship: Res<Ship>,
    controls: Res<Controls>,
    mut bodies: Query<(&BodyEntity, &mut Transform, &mut Trail), Without<ShipEntity>>,
    mut ship_q: Query<&mut Transform, With<ShipEntity>>,
) {
    for (be, mut tf, mut trail) in &mut bodies {
        let Some(b) = sim.bodies.get(be.0) else {
            continue;
        };
        let p = dvec_to_vec3(b.pos);
        tf.translation = p;
        if controls.trails && sim.bodies.len() <= TRAIL_MAX_N {
            trail.0.push_back(p);
            while trail.0.len() > TRAIL_LEN {
                trail.0.pop_front();
            }
        } else if !trail.0.is_empty() {
            trail.0.clear();
        }
    }
    if let Ok(mut tf) = ship_q.single_mut() {
        tf.translation = dvec_to_vec3(ship.body.pos);
    }
}

/// Left-click picks the body closest to the cursor ray.
fn pick_body(
    buttons: Res<ButtonInput<MouseButton>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    cam: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    sim: Res<Simulation>,
    mut selection: ResMut<Selection>,
) {
    if !buttons.just_pressed(MouseButton::Left) {
        return;
    }
    let Some(ray) = cursor_ray(&windows, &cam) else {
        return;
    };
    let dir = ray.direction.as_vec3();

    let mut best: Option<(usize, f32)> = None;
    for (i, b) in sim.bodies.iter().enumerate() {
        let p = dvec_to_vec3(b.pos);
        let v = p - ray.origin;
        let t = v.dot(dir);
        if t <= 0.0 {
            continue;
        }
        let perp = (v - dir * t).length();
        // Accept within a distance-scaled tube (~a few world units, growing
        // with range so distant bodies are still clickable).
        if perp < 2.0 + 0.02 * t && best.is_none_or(|(_, bt)| t < bt) {
            best = Some((i, t));
        }
    }
    selection.0 = best.map(|(i, _)| i);
}

/// Right-drag on the disk plane spawns a body; the drag vector sets velocity.
fn spawn_body(
    buttons: Res<ButtonInput<MouseButton>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    cam: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    mut drag: ResMut<SpawnDrag>,
    mut sim: ResMut<Simulation>,
    mut needs: ResMut<NeedsRespawn>,
) {
    let plane_point = cursor_ray(&windows, &cam).and_then(plane_hit);
    if buttons.just_pressed(MouseButton::Right) {
        drag.0 = plane_point;
    }
    if buttons.just_released(MouseButton::Right) {
        if let (Some(start), Some(end)) = (drag.0, plane_point) {
            let vel = (end - start) * SPAWN_VEL_SCALE as f32;
            sim.bodies.push(Body::new(
                DVec3::new(start.x as f64, 0.0, start.z as f64),
                DVec3::new(vel.x as f64, 0.0, vel.z as f64),
                SPAWN_MASS,
            ));
            needs.0 = true;
        }
        drag.0 = None;
    }
}

/// Draws selection highlight, spawn-aim line, and trails.
fn draw_overlays(
    controls: Res<Controls>,
    selection: Res<Selection>,
    drag: Res<SpawnDrag>,
    windows: Query<&Window, With<PrimaryWindow>>,
    cam: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    sim: Res<Simulation>,
    trails: Query<(&Trail, &TrailColor)>,
    mut gizmos: Gizmos,
) {
    if controls.trails && sim.bodies.len() <= TRAIL_MAX_N {
        for (trail, color) in &trails {
            if trail.0.len() < 2 {
                continue;
            }
            let n = trail.0.len();
            let base = color.0.to_linear();
            gizmos.linestrip_gradient(trail.0.iter().enumerate().map(|(i, &p)| {
                (p, base.with_alpha((i as f32 / (n - 1) as f32) * 0.6))
            }));
        }
    }

    if let Some(i) = selection.0 {
        if let Some(b) = sim.bodies.get(i) {
            gizmos.sphere(
                Isometry3d::from_translation(dvec_to_vec3(b.pos)),
                2.5,
                Color::srgb(1.0, 1.0, 0.3),
            );
        }
    }

    if let (Some(start), Some(end)) = (drag.0, cursor_ray(&windows, &cam).and_then(plane_hit)) {
        gizmos.line(start, end, Color::srgb(0.4, 1.0, 0.5));
        gizmos.sphere(Isometry3d::from_translation(start), 1.5, Color::srgb(0.4, 1.0, 0.5));
    }
}

/// Moves the orbit focus toward the active target and updates the camera.
fn update_camera(
    mut orbit: ResMut<OrbitCamera>,
    focus: Res<Focus>,
    ship: Res<Ship>,
    selection: Res<Selection>,
    sim: Res<Simulation>,
    buttons: Res<ButtonInput<MouseButton>>,
    mouse_motion: Res<AccumulatedMouseMotion>,
    mouse_scroll: Res<AccumulatedMouseScroll>,
    mut cam: Query<&mut Transform, With<Camera3d>>,
) {
    // Right-drag is spawn, so only orbit on left-drag.
    if buttons.pressed(MouseButton::Left) {
        let d = mouse_motion.delta;
        orbit.yaw -= d.x * 0.005;
        orbit.pitch = (orbit.pitch - d.y * 0.005).clamp(-1.5, 1.5);
    }
    let scroll = mouse_scroll.delta.y;
    if scroll != 0.0 {
        orbit.radius = (orbit.radius * (1.0 - scroll * 0.1)).clamp(8.0, 800.0);
    }

    let target = match *focus {
        Focus::Origin => Vec3::ZERO,
        Focus::Ship => dvec_to_vec3(ship.body.pos),
        Focus::Selected => selection
            .0
            .and_then(|i| sim.bodies.get(i))
            .map(|b| dvec_to_vec3(b.pos))
            .unwrap_or(orbit.focus),
    };
    orbit.focus = orbit.focus.lerp(target, 0.15);

    if let Ok(mut tf) = cam.single_mut() {
        let (sy, cy) = orbit.yaw.sin_cos();
        let (sp, cp) = orbit.pitch.sin_cos();
        let offset = Vec3::new(orbit.radius * cp * sy, orbit.radius * sp, orbit.radius * cp * cy);
        *tf = Transform::from_translation(orbit.focus + offset).looking_at(orbit.focus, Vec3::Y);
    }
}

fn update_hud(
    diagnostics: Res<DiagnosticsStore>,
    sim: Res<Simulation>,
    ship: Res<Ship>,
    controls: Res<Controls>,
    scenario: Res<Scenario>,
    focus: Res<Focus>,
    selection: Res<Selection>,
    cons: Res<Conservation>,
    galaxy: Res<GalaxyCount>,
    scenes: Res<SceneLibrary>,
    mut q: Query<&mut Text, With<HudText>>,
) {
    let fps = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0);
    let p_drift = (cons.p - cons.p0).length();
    let energy_str = if sim.bodies.len() > CONSERVATION_MAX_N {
        "energy drift n/a (N large)".to_string()
    } else {
        let e_drift = if cons.e0.abs() > 1e-9 {
            (cons.e - cons.e0) / cons.e0.abs() * 100.0
        } else {
            0.0
        };
        format!("energy drift {e_drift:+.2}%")
    };
    let focus_name = match *focus {
        Focus::Origin => "origin",
        Focus::Ship => "ship",
        Focus::Selected => "selected",
    };
    let sel = match selection.0.and_then(|i| sim.bodies.get(i).map(|b| (i, b))) {
        Some((i, b)) => format!(
            "selected #{i}: mass {:.1}  speed {:.1}  r {:.0}",
            b.mass,
            b.vel.length(),
            b.pos.length()
        ),
        None => "selected: none".to_string(),
    };
    let mut flags = String::new();
    if controls.paused {
        flags.push_str("PAUSED  ");
    }
    if controls.merging {
        flags.push_str("MERGE  ");
    }
    if controls.trails {
        flags.push_str("TRAILS  ");
    }
    flags.push_str(if controls.gpu { "GPU  " } else { "CPU  " });
    flags.push_str(if sim.bodies.len() > POINT_CLOUD_N {
        "points  "
    } else {
        "spheres  "
    });
    flags.push_str(&format!("x{}", controls.steps_per_frame));

    let scene_name = if scenario.0 == 0 {
        format!("scene '{}'", scenes.name)
    } else {
        format!("scenario {}", scenario.0)
    };
    if let Ok(mut text) = q.single_mut() {
        text.0 = format!(
            "FPS {fps:.0}   bodies {}   {scene_name}   focus {focus_name}\n\
             ship speed {:.1}   {flags}\n\
             galaxy size {}   {energy_str}   |momentum| drift {p_drift:.2}\n{sel}\n\
             [drag] orbit  [scroll] zoom  [click] select  [R-drag] spawn\n\
             [WASD] fly  [Space] pause  [.] step  [ [ / ] ] speed  [F] focus\n\
             [M] merge  [T] trails  [G] gpu/cpu  [R] reset  [-/=] galaxy size\n\
             [1] galaxy [2] collide [3] solar [4] 3-body  [L] load scene",
            sim.bodies.len(),
            ship.body.vel.length(),
            fmt_count(galaxy.0),
        );
    }
}

/// Capture a PNG screenshot once, at frame `SPACESIM_SCREENSHOT_FRAME` (default
/// 90), when `SPACESIM_SCREENSHOT=<path>` is set. Useful for capturing a moment
/// — and for verifying visual changes headlessly.
fn capture_screenshot(mut frames: Local<u32>, mut done: Local<bool>, mut commands: Commands) {
    if *done {
        return;
    }
    let Ok(path) = std::env::var("SPACESIM_SCREENSHOT") else {
        return;
    };
    *frames += 1;
    let target: u32 = std::env::var("SPACESIM_SCREENSHOT_FRAME")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(90);
    if *frames >= target {
        *done = true;
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(path.clone()));
        info!("screenshot → {path}");
    }
}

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

/// Periodic status line: FPS, frame time, body count, stepping mode, and speed.
/// Prints every ~3 s by default; `SPACESIM_LOG_PERF=1` bumps it to every 60
/// frames for finer perf measurement.
fn log_perf(
    diagnostics: Res<DiagnosticsStore>,
    sim: Res<Simulation>,
    controls: Res<Controls>,
    perf: Res<PhysicsPerf>,
    mut frames: Local<u32>,
) {
    *frames += 1;
    let interval = if std::env::var("SPACESIM_LOG_PERF").is_ok() { 60 } else { 180 };
    if !(*frames).is_multiple_of(interval) {
        return;
    }
    let fps = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0);
    let frame_ms = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0);
    // Split the frame into physics (step_simulation) vs the rest (render/ECS).
    let rest_ms = (frame_ms - perf.step_ms).max(0.0);
    info!(
        "{fps:.0} fps · {frame_ms:.1} ms/frame (physics {:.1} · rest {:.1}) · {} bodies · {} · x{} steps{}",
        perf.step_ms,
        rest_ms,
        sim.bodies.len(),
        if controls.gpu { "GPU" } else { "CPU" },
        controls.steps_per_frame,
        if controls.paused { " · paused" } else { "" },
    );
}

// --- Cursor / ray helpers ---------------------------------------------------

fn cursor_ray(
    windows: &Query<&Window, With<PrimaryWindow>>,
    cam: &Query<(&Camera, &GlobalTransform), With<Camera3d>>,
) -> Option<Ray3d> {
    let window = windows.single().ok()?;
    let cursor = window.cursor_position()?;
    let (camera, cam_tf) = cam.single().ok()?;
    camera.viewport_to_world(cam_tf, cursor).ok()
}

/// Intersects a ray with the y = 0 (disk) plane.
fn plane_hit(ray: Ray3d) -> Option<Vec3> {
    let dir = ray.direction.as_vec3();
    if dir.y.abs() < 1e-6 {
        return None;
    }
    let t = -ray.origin.y / dir.y;
    (t > 0.0).then(|| ray.origin + dir * t)
}

// --- Initial conditions -----------------------------------------------------

fn init_ship() -> Body {
    // A wide circular orbit around a 20k central mass, so it drifts sensibly
    // before the player takes over with WASD.
    let r = 90.0;
    let v = (G * 20_000.0 / r).sqrt();
    Body::new(DVec3::new(r, 0.0, 0.0), DVec3::new(0.0, 0.0, v), 1.0)
}

fn make_scenario(id: u8, galaxy_n: usize) -> Vec<Body> {
    match id {
        2 => make_collision(),
        3 => make_solar(),
        4 => make_three_body(),
        _ => make_galaxy(galaxy_n),
    }
}

struct GalaxySpec {
    center: DVec3,
    bulk: DVec3,
    n: usize,
    central_mass: f64,
    inner: f64,
    outer: f64,
}

fn make_galaxy(n: usize) -> Vec<Body> {
    let mut rng = Rng::new(0x5eed_1234);
    let mut bodies = Vec::new();
    add_galaxy(
        &mut bodies,
        &mut rng,
        GalaxySpec {
            center: DVec3::ZERO,
            bulk: DVec3::ZERO,
            n,
            central_mass: 20_000.0,
            inner: 6.0,
            outer: 60.0,
        },
    );
    bodies
}

fn make_collision() -> Vec<Body> {
    let mut rng = Rng::new(0xc011_1de5);
    let mut bodies = Vec::new();
    for (cx, cz, vx) in [(-55.0, 6.0, 7.0), (55.0, -6.0, -7.0)] {
        add_galaxy(
            &mut bodies,
            &mut rng,
            GalaxySpec {
                center: DVec3::new(cx, 0.0, cz),
                bulk: DVec3::new(vx, 0.0, 0.0),
                n: 800,
                central_mass: 12_000.0,
                inner: 5.0,
                outer: 38.0,
            },
        );
    }
    bodies
}

/// A clean solar system: one star and a handful of planets on circular orbits.
fn make_solar() -> Vec<Body> {
    let star = 40_000.0;
    let mut bodies = vec![Body::new(DVec3::ZERO, DVec3::ZERO, star)];
    let mut rng = Rng::new(0x501a_5001);
    for k in 0..7 {
        let r = 14.0 + k as f64 * 12.0;
        let angle = rng.f64() * std::f64::consts::TAU;
        let (sa, ca) = angle.sin_cos();
        let v = (G * star / r).sqrt();
        bodies.push(Body::new(
            DVec3::new(r * ca, 0.0, r * sa),
            DVec3::new(-sa * v, 0.0, ca * v),
            20.0 + rng.f64() * 60.0,
        ));
    }
    bodies
}

/// Three heavy bodies in a triangle with a light tracer cloud — chaotic.
fn make_three_body() -> Vec<Body> {
    let m = 6_000.0;
    let r = 26.0;
    let mut bodies = Vec::new();
    let mut rng = Rng::new(0x3b0d_1e50);
    for k in 0..3 {
        let a = k as f64 * std::f64::consts::TAU / 3.0;
        let (sa, ca) = a.sin_cos();
        // Small tangential kick so it starts rotating, then goes chaotic.
        let v = 0.35 * (G * m / r).sqrt();
        bodies.push(Body::new(
            DVec3::new(r * ca, 0.0, r * sa),
            DVec3::new(-sa * v, 0.0, ca * v),
            m,
        ));
    }
    for _ in 0..300 {
        let rr = 40.0 + rng.f64() * 40.0;
        let a = rng.f64() * std::f64::consts::TAU;
        let (sa, ca) = a.sin_cos();
        let v = (G * 3.0 * m / rr).sqrt() * (0.8 + 0.2 * rng.f64());
        bodies.push(Body::new(
            DVec3::new(rr * ca, (rng.f64() - 0.5) * 6.0, rr * sa),
            DVec3::new(-sa * v, 0.0, ca * v),
            0.3,
        ));
    }
    bodies
}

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
        bodies.push(Body::new(pos, vel, 0.2 + rng.f64() * 0.8));
    }
}

// --- Small helpers ----------------------------------------------------------

fn dvec_to_vec3(p: DVec3) -> Vec3 {
    Vec3::new(p.x as f32, p.y as f32, p.z as f32)
}

/// Compact body-count label for the HUD: `1.5k`, `100k`, `1.0M`.
fn fmt_count(n: usize) -> String {
    match n {
        0..=9_999 => format!("{:.1}k", n as f64 / 1_000.0),
        10_000..=999_999 => format!("{}k", n / 1_000),
        _ => format!("{:.1}M", n as f64 / 1_000_000.0),
    }
}

/// Visual radius multiplier from mass (roughly volume ∝ mass), clamped so the
/// tiny disk motes stay visible and the big spawned bodies don't dominate.
fn body_scale(mass: f64) -> f32 {
    ((mass.max(0.2)).cbrt() as f32 * 0.9).clamp(0.5, 6.0)
}

/// Total energy and momentum of the body system, for the conservation HUD.
fn energy_momentum(bodies: &[Body]) -> (f64, DVec3) {
    let e = total_energy(bodies, softening_for(bodies.len()), G);
    let p = momentum(bodies);
    (e, p)
}

/// Total momentum — O(n), always cheap.
fn momentum(bodies: &[Body]) -> DVec3 {
    bodies
        .iter()
        .map(|b| b.vel * b.mass)
        .fold(DVec3::ZERO, |a, x| a + x)
}

/// Conservation baseline. Crucially skips the O(n²) `total_energy` above
/// `CONSERVATION_MAX_N` — otherwise loading a large scenario would hang for
/// minutes computing energy for a readout that isn't even shown at that N.
fn baseline(bodies: &[Body]) -> (f64, DVec3) {
    if bodies.len() > CONSERVATION_MAX_N {
        (0.0, momentum(bodies))
    } else {
        energy_momentum(bodies)
    }
}

fn speed_bucket(speed: f64) -> usize {
    let t = (speed / SPEED_COLOR_MAX).clamp(0.0, 1.0);
    ((t * (SPEED_BUCKETS - 1) as f64).round() as usize).min(SPEED_BUCKETS - 1)
}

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
    fn f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every scenario should build a non-empty body list and integrate for a
    /// while without any position or velocity going non-finite (a NaN would
    /// silently corrupt the render and any downstream use).
    #[test]
    fn all_scenarios_step_without_nan() {
        for id in 1..=4u8 {
            let mut bodies = make_scenario(id, 1500);
            assert!(!bodies.is_empty(), "scenario {id} is empty");
            for _ in 0..100 {
                step_block(&mut bodies, DT, 4, 0.2, THETA, SOFTENING, G);
            }
            for b in &bodies {
                assert!(
                    b.pos.is_finite() && b.vel.is_finite(),
                    "scenario {id} produced a non-finite body"
                );
            }
        }
    }

    /// The ship starts as a valid, moving body, and the drag→velocity mapping
    /// is finite.
    #[test]
    fn ship_starts_orbiting() {
        let s = init_ship();
        assert!(s.pos.is_finite() && s.vel.is_finite());
        assert!(s.vel.length() > 0.0, "ship should start with orbital motion");
    }

    #[test]
    fn body_scale_is_clamped_and_monotonic() {
        assert!((0.5..=6.0).contains(&body_scale(0.01)));
        assert!((0.5..=6.0).contains(&body_scale(1e9)));
        assert!(body_scale(100.0) > body_scale(1.0));
    }

    #[test]
    fn conservation_baseline_is_finite() {
        let (e, p) = energy_momentum(&make_scenario(1, 1500));
        assert!(e.is_finite() && p.is_finite());
    }
}
