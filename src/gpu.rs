//! GPU direct-summation force evaluation (roadmap item #5), behind the `gpu`
//! feature.
//!
//! This computes the O(n^2) all-pairs gravitational acceleration on the GPU
//! with a small WGSL compute shader. Direct summation — not Barnes-Hut — is
//! deliberately what runs here: it's branch-free and embarrassingly parallel,
//! which is exactly what a GPU wants, whereas a pointer-chasing tree traversal
//! is not. As the roadmap notes, past a large enough N the simple GPU all-pairs
//! kernel becomes competitive again despite being asymptotically worse.
//!
//! Precision: the kernel works in **f32** (portable GPU compute has no
//! reliable f64), so results carry single-precision error. That's fine for the
//! direct-sum use case; when you need f64, use the CPU path. Positions are
//! uploaded in absolute f32 here — a renderer pushing very large coordinates
//! would want camera-relative coordinates first.

use crate::body::Body;
use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBody {
    pos: [f32; 3],
    mass: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n: u32,
    _pad0: u32,
    soft2: f32,
    g: f32,
}

const SHADER: &str = r#"
struct GpuBody { pos: vec3<f32>, mass: f32 };
struct Params { n: u32, _pad0: u32, soft2: f32, g: f32 };

@group(0) @binding(0) var<storage, read> bodies: array<GpuBody>;
@group(0) @binding(1) var<storage, read_write> acc: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) { return; }
    let pi = bodies[i].pos;
    var a = vec3<f32>(0.0, 0.0, 0.0);
    for (var j: u32 = 0u; j < params.n; j = j + 1u) {
        if (j == i) { continue; }
        let r = bodies[j].pos - pi;
        let d2 = dot(r, r) + params.soft2;
        let inv = inverseSqrt(d2);
        let inv3 = inv * inv * inv;
        a = a + r * (params.g * bodies[j].mass * inv3);
    }
    acc[i] = vec4<f32>(a, 0.0);
}
"#;

/// A flattened octree node for the GPU Barnes-Hut traversal. Scalar layout
/// (no `vec3`) so the `#[repr(C)]` and WGSL struct layouts match exactly:
/// 64 bytes, 4-byte aligned. Built by `Octree::gpu_nodes`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuNode {
    pub com: [f32; 3],
    pub mass: f32,
    pub half_width: f32,
    pub is_leaf: u32,
    /// For a (bucket) leaf: the range `[body_start, body_start+body_count)` of
    /// bodies it covers in the Morton-ordered position array. Unused for
    /// internal nodes.
    pub body_start: u32,
    pub body_count: u32,
    pub children: [u32; 8],
}

/// Bodies per GPU bucket leaf. Small enough that the leaf direct-sum is cheap,
/// large enough to shrink the tree and make leaf reads coalesced.
const BUCKET_SIZE: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BhParams {
    n: u32,
    theta2: f32,
    soft2: f32,
    g: f32,
}

/// Stackless (explicit per-thread stack) Barnes-Hut traversal. Each invocation
/// walks the flattened tree for one body, accepting a node as a single point
/// mass when it is a leaf or far enough (`(s/d)^2 < theta^2`), else pushing its
/// children. Monopole only — the softened `r=0` self term is naturally zero, so
/// no explicit self-exclusion is needed.
const BH_SHADER: &str = r#"
struct GpuNode {
    com_x: f32, com_y: f32, com_z: f32,
    mass: f32,
    half_width: f32,
    is_leaf: u32,
    body_start: u32, body_count: u32,
    children: array<u32, 8>,
};
struct Params { n: u32, theta2: f32, soft2: f32, g: f32 };

// positions[k] = (x, y, z, mass) in Morton order.
@group(0) @binding(0) var<storage, read> nodes: array<GpuNode>;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> acc: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: Params;

const NONE: u32 = 0xffffffffu;
const STACK_SIZE: u32 = 128u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) { return; }
    let pos = positions[i].xyz;
    var a = vec3<f32>(0.0, 0.0, 0.0);

    var stack: array<u32, 128>;
    stack[0] = 0u;
    var sp: u32 = 1u;
    loop {
        if (sp == 0u) { break; }
        sp = sp - 1u;
        let ni = stack[sp];
        let mass = nodes[ni].mass;
        if (mass == 0.0) { continue; }
        let r = vec3<f32>(nodes[ni].com_x, nodes[ni].com_y, nodes[ni].com_z) - pos;
        let d2 = dot(r, r);
        let s = nodes[ni].half_width * 2.0;
        // Far enough to approximate as one point mass? The theta test implies
        // the body is well outside the node (d > ~3.3*half_width for theta=0.6),
        // and the Morton-consistent tree build guarantees a body only ever sits
        // inside its own cell's ancestors — so a "far" node provably does not
        // contain the querying body, and monopole-approximating it (even a leaf)
        // can't produce a self-force. (The old build could mis-place a body onto
        // a cell-center plane into a cell that didn't contain it, so a far leaf
        // holding the massive core gave a catastrophic self-force; the build fix
        // is what makes this safe. See gpu_bh_massive_central_body_has_no_self_force.)
        if (s * s < params.theta2 * d2) {
            let dist2 = d2 + params.soft2;
            let inv = inverseSqrt(dist2);
            a = a + r * (params.g * mass * inv * inv * inv);
        } else if (nodes[ni].is_leaf == 1u) {
            // Near leaf: direct-sum its bodies (the querying body's own leaf lands
            // here — its self term has rr == 0, contributing nothing).
            let start = nodes[ni].body_start;
            let end = start + nodes[ni].body_count;
            for (var b: u32 = start; b < end; b = b + 1u) {
                let bp = positions[b];
                let rr = bp.xyz - pos;
                let dist2 = dot(rr, rr) + params.soft2;
                let inv = inverseSqrt(dist2);
                a = a + rr * (params.g * bp.w * inv * inv * inv);
            }
        } else {
            for (var c: u32 = 0u; c < 8u; c = c + 1u) {
                let child = nodes[ni].children[c];
                if (child != NONE && sp < STACK_SIZE) {
                    stack[sp] = child;
                    sp = sp + 1u;
                }
            }
        }
    }
    acc[i] = vec4<f32>(a, 0.0);
}
"#;

/// A reusable GPU context (adapter + device + queue + compiled pipelines).
/// Construction negotiates an adapter and compiles the shaders, so build one
/// and reuse it across many calls.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    bh_pipeline: wgpu::ComputePipeline,
    bh_layout: wgpu::BindGroupLayout,
    adapter_name: String,
    /// Per-frame scratch reused across `accelerations_cached` calls so the hot
    /// path doesn't allocate three GPU buffers (positions/acc/readback) and a
    /// CPU staging vec every frame — at 1M that was ~48 MB of buffer churn per
    /// frame. Reallocated only when the body count changes.
    bh_scratch: std::sync::Mutex<BhScratch>,
}

/// Reusable buffers for the Barnes-Hut traversal, sized to the current body
/// count. See [`GpuContext::bh_scratch`].
#[derive(Default)]
struct BhScratch {
    n: usize,
    positions: Vec<[f32; 4]>,
    pos_buf: Option<wgpu::Buffer>,
    acc_buf: Option<wgpu::Buffer>,
    readback: Option<wgpu::Buffer>,
}

impl GpuContext {
    /// Initializes a GPU context, or returns `Err` if no adapter is available
    /// (headless machine, no drivers, sandbox without GPU access) so callers
    /// can fall back to the CPU path instead of panicking.
    pub fn new() -> Result<Self, String> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "no suitable GPU adapter found".to_string())?;
        let adapter_name = adapter.get_info().name;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("barnes-hut-core-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("request_device failed: {e}"))?;

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("direct-sum"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("direct-sum-layout"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, false),
                uniform_entry(2),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("direct-sum"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        // Barnes-Hut traversal pipeline: nodes + positions (read), acc (write),
        // params (uniform).
        let bh_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("barnes-hut"),
            source: wgpu::ShaderSource::Wgsl(BH_SHADER.into()),
        });
        let bh_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("barnes-hut-layout"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
            ],
        });
        let bh_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bh_layout],
            push_constant_ranges: &[],
        });
        let bh_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("barnes-hut"),
            layout: Some(&bh_pipeline_layout),
            module: &bh_module,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            layout,
            bh_pipeline,
            bh_layout,
            adapter_name,
            bh_scratch: std::sync::Mutex::new(BhScratch::default()),
        })
    }

    /// Name of the GPU adapter that was selected (e.g. "NVIDIA GeForce ...").
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// All-pairs direct-summation acceleration on the GPU (f32). Softened the
    /// same way as the CPU path: `1 / (r^2 + softening^2)^{3/2}`.
    pub fn accelerations(&self, bodies: &[Body], softening: f64, g: f64) -> Vec<DVec3> {
        let n = bodies.len();
        if n == 0 {
            return Vec::new();
        }
        let gpu_bodies: Vec<GpuBody> = bodies
            .iter()
            .map(|b| GpuBody {
                pos: [b.pos.x as f32, b.pos.y as f32, b.pos.z as f32],
                mass: b.mass as f32,
            })
            .collect();
        let params = Params {
            n: n as u32,
            _pad0: 0,
            soft2: (softening * softening) as f32,
            g: g as f32,
        };

        let body_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bodies"),
            contents: bytemuck::cast_slice(&gpu_bodies),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_size = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let acc_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("acc"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: out_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: body_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: acc_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = (n as u32).div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&acc_buf, 0, &readback, 0, out_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().map_err(|e| e.to_string()).unwrap();

        let data = slice.get_mapped_range();
        let raw: &[[f32; 4]] = bytemuck::cast_slice(&data);
        let result: Vec<DVec3> = raw
            .iter()
            .map(|v| DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64))
            .collect();
        drop(data);
        readback.unmap();
        result
    }

    /// Barnes-Hut acceleration on the GPU (O(n log n)). Builds the octree on
    /// the CPU, uploads its flattened nodes plus body positions, and runs a
    /// stackless traversal per body. Monopole-only and f32 — slightly less
    /// accurate than the CPU quadrupole path, but the right tool at large N.
    /// At `theta = 0` it degrades to full traversal (exact direct summation).
    pub fn accelerations_bh(&self, bodies: &[Body], theta: f64, softening: f64, g: f64) -> Vec<DVec3> {
        if bodies.is_empty() {
            return Vec::new();
        }
        let tree = self.build_bh_tree(bodies, theta, softening, g);
        self.accelerations_cached(&tree, bodies)
    }

    /// Builds the octree on the CPU and uploads its flattened nodes to the GPU,
    /// returning a reusable handle. Splitting this from the traversal lets a
    /// caller amortize the (dominant) build cost by reusing one tree across
    /// several frames while bodies drift only slightly — see
    /// [`GpuContext::accelerations_cached`].
    pub fn build_bh_tree(&self, bodies: &[Body], theta: f64, softening: f64, g: f64) -> GpuBhTree {
        // Build the bucketed GPU tree directly (top-down, ~BUCKET_SIZE x fewer
        // nodes than a full octree — the build is the dominant cost at 1M).
        let (nodes, order) = crate::octree::build_gpu_tree(bodies, BUCKET_SIZE as usize);
        let node_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bh-nodes"),
            contents: bytemuck::cast_slice(&nodes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let params = BhParams {
            n: bodies.len() as u32,
            theta2: (theta * theta) as f32,
            soft2: (softening * softening) as f32,
            g: g as f32,
        };
        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bh-params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut inv_order = vec![0u32; order.len()];
        for (k, &i) in order.iter().enumerate() {
            inv_order[i] = k as u32;
        }
        GpuBhTree {
            node_buf,
            params_buf,
            order,
            inv_order,
            n: bodies.len(),
        }
    }

    /// Traverses an already-uploaded [`GpuBhTree`] with the *current* body
    /// positions. Reusing a slightly-stale tree (nodes/centers-of-mass from a
    /// few frames ago) is an acceptable approximation for visualization and
    /// avoids the per-frame rebuild. `bodies` must have the same length as when
    /// the tree was built; otherwise the (safe) fallback returns zeros.
    pub fn accelerations_cached(&self, tree: &GpuBhTree, bodies: &[Body]) -> Vec<DVec3> {
        let n = bodies.len();
        if n == 0 || n != tree.n {
            return vec![DVec3::ZERO; n];
        }
        // Reuse per-frame buffers/staging from the scratch pool; only (re)allocate
        // when the body count changes. This keeps the hot path allocation-free.
        let out_size = (n * std::mem::size_of::<[f32; 4]>()) as u64;
        let mut scratch = self.bh_scratch.lock().unwrap();
        if scratch.n != n {
            scratch.positions = vec![[0.0f32; 4]; n];
            scratch.pos_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bh-positions"),
                size: out_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            scratch.acc_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bh-acc"),
                size: out_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            scratch.readback = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bh-readback"),
                size: out_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            scratch.n = n;
        }

        // Query in Morton order so neighboring GPU threads (same warp) traverse
        // spatially-overlapping parts of the tree — far less warp divergence and
        // far better memory coalescing than querying in arbitrary body order.
        // (x, y, z, mass) in Morton order — bucket leaves direct-sum from this.
        // Gather positions into Morton order. This is a random-access gather over
        // `bodies` (cache-bound) and, at 1M, one of the biggest per-frame costs —
        // so run it in parallel.
        let fill = |slot: &mut [f32; 4], &i: &usize| {
            let b = bodies[i];
            *slot = [b.pos.x as f32, b.pos.y as f32, b.pos.z as f32, b.mass as f32];
        };
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            scratch
                .positions
                .par_iter_mut()
                .zip(tree.order.par_iter())
                .for_each(|(slot, i)| fill(slot, i));
        }
        #[cfg(not(feature = "parallel"))]
        scratch
            .positions
            .iter_mut()
            .zip(tree.order.iter())
            .for_each(|(slot, i)| fill(slot, i));
        let pos_buf = scratch.pos_buf.as_ref().unwrap();
        let acc_buf = scratch.acc_buf.as_ref().unwrap();
        let readback = scratch.readback.as_ref().unwrap();
        self.queue
            .write_buffer(pos_buf, 0, bytemuck::cast_slice(&scratch.positions));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bh_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tree.node_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: acc_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tree.params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bh_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(acc_buf, 0, readback, 0, out_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().map_err(|e| e.to_string()).unwrap();

        let data = slice.get_mapped_range();
        let raw: &[[f32; 4]] = bytemuck::cast_slice(&data);
        // Results come back in Morton (query) order; put them back in body order.
        // Using the precomputed inverse permutation makes this a parallel gather
        // (`result[i] = raw[inv_order[i]]`) — disjoint writes, no serial scatter.
        let mut result = vec![DVec3::ZERO; n];
        let take = |r: &mut DVec3, &k: &u32| {
            let v = raw[k as usize];
            *r = DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
        };
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            result
                .par_iter_mut()
                .zip(tree.inv_order.par_iter())
                .for_each(|(r, k)| take(r, k));
        }
        #[cfg(not(feature = "parallel"))]
        result
            .iter_mut()
            .zip(tree.inv_order.iter())
            .for_each(|(r, k)| take(r, k));
        drop(data);
        readback.unmap();
        result
    }
}

/// A GPU-resident Barnes-Hut tree (uploaded node buffer + params + the Morton
/// query order), returned by [`GpuContext::build_bh_tree`] and reused across
/// frames via [`GpuContext::accelerations_cached`].
pub struct GpuBhTree {
    node_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    order: Vec<usize>,
    /// Inverse of `order`: `inv_order[body_index] = morton_position`. Lets the
    /// per-frame scatter of results back to body order run as a *parallel
    /// gather* (`result[i] = raw[inv_order[i]]`) instead of a serial scatter.
    inv_order: Vec<u32>,
    n: usize,
}

impl GpuBhTree {
    /// Number of bodies this tree was built for. A caller reusing the tree
    /// should rebuild when the body count changes.
    pub fn body_count(&self) -> usize {
        self.n
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
