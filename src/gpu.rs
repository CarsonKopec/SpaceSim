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

/// A reusable GPU context (adapter + device + queue + compiled pipeline).
/// Construction negotiates an adapter and compiles the shader, so build one
/// and reuse it across many [`GpuContext::accelerations`] calls.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    adapter_name: String,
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

        Ok(Self {
            device,
            queue,
            pipeline,
            layout,
            adapter_name,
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
