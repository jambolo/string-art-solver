use super::{Evaluator, Flip};
use crate::problem::Problem;
use std::fmt;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{BufferUsages, DeviceType};

const WORKGROUP_SIZE: u32 = 64;
/// Flips per dispatch. Keeps each one well under the operating system's GPU timeout.
const CHUNK: usize = 1 << 18;

#[derive(Debug)]
pub enum GpuError {
    /// No adapter supports compute shaders.
    NoAdapter,
    /// A buffer of this many bytes is larger than the adapter supports.
    TooLarge(u64),
    Device(wgpu::RequestDeviceError),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no GPU adapter supports compute shaders"),
            Self::TooLarge(size) => write!(f, "the GPU does not support a {size} byte buffer"),
            Self::Device(e) => write!(f, "cannot open the GPU: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Evaluates flips on a GPU.
pub struct GpuEvaluator {
    adapter: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    evaluate: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
    evaluate_bindings: wgpu::BindGroup,
    apply_bindings: wgpu::BindGroup,
    residual: wgpu::Buffer,
    flips: wgpu::Buffer,
    applied_flip: wgpu::Buffer,
    deltas: wgpu::Buffer,
    deltas_readback: wgpu::Buffer,
    apply_workgroups: u32,
}

impl GpuEvaluator {
    /// Uses the most capable adapter, which is a software one if there is no GPU. See [`Self::adapter`].
    pub fn new(problem: &Problem) -> Result<Self, GpuError> {
        let adapter = best_adapter().ok_or(GpuError::NoAdapter)?;
        let limits = adapter.limits();
        let sizes = [
            size_of_val(problem.segments()),
            size_of_val(problem.target()),
            CHUNK * size_of::<f32>(),
        ];
        let largest = sizes.into_iter().max().unwrap_or(0) as u64;
        if largest
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
        {
            return Err(GpuError::TooLarge(largest));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(GpuError::Device)?;

        let canvas = problem.canvas();
        let params = [
            canvas.width(),
            canvas.height(),
            problem.alpha().to_bits(),
            0,
        ];
        let params = init_buffer(&device, "params", &params, BufferUsages::UNIFORM);
        let segments = if problem.segments().is_empty() {
            // Bindings cannot be empty.
            buffer(&device, "segments", 12, BufferUsages::STORAGE)
        } else {
            init_buffer(
                &device,
                "segments",
                problem.segments(),
                BufferUsages::STORAGE,
            )
        };
        let residual: Vec<f32> = problem.target().iter().map(|y| -y).collect();
        let residual = init_buffer(
            &device,
            "residual",
            &residual,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let input = BufferUsages::STORAGE | BufferUsages::COPY_DST;
        let chunk_bytes = (CHUNK * size_of::<f32>()) as u64;
        let flips = buffer(&device, "flips", chunk_bytes, input);
        let applied_flip = buffer(&device, "applied flip", 4, input);
        let deltas = buffer(
            &device,
            "deltas",
            chunk_bytes,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let deltas_readback = buffer(
            &device,
            "deltas readback",
            chunk_bytes,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        );

        let layout = bind_group_layout(&device);
        let bindings = |flips: &wgpu::Buffer| {
            let buffers = [&params, &segments, &residual, flips, &deltas];
            let entries: Vec<_> = (0..)
                .zip(buffers)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &entries,
            })
        };
        let evaluate_bindings = bindings(&flips);
        let apply_bindings = bindings(&applied_flip);

        let module = device.create_shader_module(wgpu::include_wgsl!("gpu.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let evaluate = pipeline("evaluate");
        let apply = pipeline("apply_flip");

        Ok(Self {
            adapter: adapter.get_info(),
            device,
            queue,
            evaluate,
            apply,
            evaluate_bindings,
            apply_bindings,
            residual,
            flips,
            applied_flip,
            deltas,
            deltas_readback,
            apply_workgroups: canvas.width().max(canvas.height()).div_ceil(WORKGROUP_SIZE),
        })
    }

    /// Returns a description of the adapter in use.
    pub fn adapter(&self) -> &wgpu::AdapterInfo {
        &self.adapter
    }

    fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bindings: &wgpu::BindGroup,
        workgroups: u32,
    ) -> wgpu::CommandEncoder {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bindings, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
        drop(pass);
        encoder
    }

    /// Copies `count` values to `readback`, submits the commands, and appends the values to `out`.
    fn read(
        &self,
        mut encoder: wgpu::CommandEncoder,
        from: &wgpu::Buffer,
        readback: &wgpu::Buffer,
        count: usize,
        out: &mut Vec<f32>,
    ) {
        let bytes = (count * size_of::<f32>()) as u64;
        encoder.copy_buffer_to_buffer(from, 0, readback, 0, bytes);
        self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("the GPU stopped responding");
        {
            let data = slice
                .get_mapped_range()
                .expect("the GPU buffer is not mapped");
            out.extend_from_slice(bytemuck::cast_slice(&data));
        }
        readback.unmap();
    }
}

impl Evaluator for GpuEvaluator {
    fn evaluate(&mut self, flips: &[Flip], deltas: &mut Vec<f32>) {
        deltas.clear();
        deltas.reserve(flips.len());
        for chunk in flips.chunks(CHUNK) {
            self.queue
                .write_buffer(&self.flips, 0, bytemuck::cast_slice(chunk));
            // The last workgroup can evaluate leftover flips from earlier calls. Their results are not read.
            let workgroups = (chunk.len() as u32).div_ceil(WORKGROUP_SIZE);
            let encoder = self.dispatch(&self.evaluate, &self.evaluate_bindings, workgroups);
            self.read(
                encoder,
                &self.deltas,
                &self.deltas_readback,
                chunk.len(),
                deltas,
            );
        }
    }

    fn apply(&mut self, flip: Flip) {
        self.queue
            .write_buffer(&self.applied_flip, 0, bytemuck::bytes_of(&flip));
        let encoder = self.dispatch(&self.apply, &self.apply_bindings, self.apply_workgroups);
        self.queue.submit([encoder.finish()]);
    }

    fn residual(&mut self) -> Vec<f32> {
        let readback = buffer(
            &self.device,
            "residual readback",
            self.residual.size(),
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        );
        let count = self.residual.size() as usize / size_of::<f32>();
        let mut residual = Vec::with_capacity(count);
        let encoder = self.device.create_command_encoder(&Default::default());
        self.read(encoder, &self.residual, &readback, count, &mut residual);
        residual
    }
}

fn best_adapter() -> Option<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
        .into_iter()
        .filter(|a| {
            a.get_downlevel_capabilities()
                .flags
                .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        })
        .min_by_key(|a| match a.get_info().device_type {
            DeviceType::DiscreteGpu => 0,
            DeviceType::VirtualGpu | DeviceType::Other => 1,
            DeviceType::IntegratedGpu => 2,
            DeviceType::Cpu => 3,
        })
}

fn bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    use wgpu::BufferBindingType::{Storage, Uniform};
    let types = [
        Uniform,
        Storage { read_only: true },
        Storage { read_only: false },
        Storage { read_only: true },
        Storage { read_only: false },
    ];
    let entries: Vec<_> = (0..)
        .zip(types)
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn init_buffer<T: bytemuck::NoUninit>(
    device: &wgpu::Device,
    label: &str,
    contents: &[T],
    usage: BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(contents),
        usage,
    })
}
