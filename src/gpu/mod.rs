//! GPU batch metrics through [wgpu](https://wgpu.rs) (WebGPU), enabled by
//! the `gpu` feature.
//!
//! wgpu picks a native backend at runtime (Metal on macOS, Vulkan on Linux
//! and Android, DX12 or Vulkan on Windows, OpenGL as a fallback), so the
//! same code runs on Apple, AMD, NVIDIA and Intel GPUs. Only `f32` is
//! supported: WGSL has no `f64`.
//!
//! Create one [`Gpu`] and reuse it (setting up a device and compiling
//! shaders takes tens of milliseconds). Matrices are uploaded once with
//! [`Gpu::upload`] and stay on the GPU, so a library can be queried many
//! times without copying it again:
//!
//! ```no_run
//! use similarity::batch::Metric;
//! use similarity::gpu::Gpu;
//!
//! let gpu = Gpu::new()?;
//! let library = gpu.upload(&[vec![1.0_f32, 0.0], vec![0.0, 1.0]])?;
//! let queries = gpu.upload(&[vec![1.0_f32, 1.0]])?;
//! let sims = gpu.cdist(&queries, &library, Metric::Cosine)?;
//! assert!((sims.get(0, 0) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
//! # Ok::<(), similarity::gpu::GpuError>(())
//! ```
//!
//! [`Gpu::top_k_many`] keeps the scores on the GPU and copies back only the
//! `k` best hits per query, which is the fast path for library search.
//!
//! Supported metrics: [`Metric::Dot`], [`Metric::Cosine`],
//! [`Metric::CosineDistance`], [`Metric::SquaredEuclidean`] and
//! [`Metric::Euclidean`]. Results match the CPU functions in
//! [`crate::batch`] up to floating-point rounding; squared Euclidean
//! distances are summed as Σ(a−b)² like on the CPU, and cosine with a zero
//! row is `NaN`.
//!
//! Large outputs are computed in chunks of about 64 MiB, with the next
//! chunk computed while the previous one is copied to the host. Copying
//! results back is often the bottleneck for short vectors on discrete GPUs;
//! a full `n × n` matrix is `4n²` bytes.
//!
//! Dot products and cosine use cooperative matrices (Apple
//! `simdgroup_matrix`) where wgpu supports them, an experimental wgpu
//! feature (`SIMILARITY_GPU_COOP=0` turns it off). Everything else runs a
//! register-blocked kernel whose tile shape [`Gpu::autotune`] picks per GPU
//! and caches on disk (`SIMILARITY_GPU_AUTOTUNE=1` tunes on first use).
//! `SIMILARITY_GPU_TILES=bm,bn,bk,tm,tn` forces a tile shape and
//! `SIMILARITY_GPU_DUMP=<dir>` writes the generated WGSL there.

mod shader;

use crate::batch::{BatchError, DistanceMatrix, Metric, Neighbor};
use shader::{Epilogue, Layout, Op, Tiles};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Error returned by GPU functions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuError {
    /// No GPU adapter is available.
    NoAdapter(String),
    /// The adapter refused to create a device.
    Device(String),
    /// The metric has no GPU kernel.
    UnsupportedMetric(Metric),
    /// Invalid input (shape mismatch, wrong output length, …).
    Batch(BatchError),
    /// The matrices belong to different [`Gpu`] instances.
    DifferentDevice,
    /// The problem does not fit the GPU's buffer limits.
    TooLarge(&'static str),
    /// Reading results back failed.
    Readback(String),
}

impl core::fmt::Display for GpuError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            GpuError::NoAdapter(e) => write!(f, "no GPU adapter available: {e}"),
            GpuError::Device(e) => write!(f, "could not create GPU device: {e}"),
            GpuError::UnsupportedMetric(m) => write!(f, "metric {m:?} is not supported on the GPU"),
            GpuError::Batch(e) => write!(f, "{e}"),
            GpuError::DifferentDevice => {
                write!(f, "matrices were uploaded to different GPU instances")
            }
            GpuError::TooLarge(what) => write!(f, "problem too large for the GPU: {what}"),
            GpuError::Readback(e) => write!(f, "reading GPU results failed: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

impl From<BatchError> for GpuError {
    fn from(e: BatchError) -> Self {
        GpuError::Batch(e)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Kernel {
    op: Op,
    epi: Epilogue,
    layout: Layout,
    /// Cooperative-matrix variant (dot products on supporting hardware).
    coop: bool,
    /// Tile shape of the plain kernel.
    tiles: Tiles,
}

struct Inner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    /// Tile shape of the plain kernel (changed by [`Gpu::autotune`]).
    tiles: std::sync::RwLock<Tiles>,
    /// Cooperative matrices are enabled (dot products use them).
    coop: bool,
    bind_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: Mutex<HashMap<Kernel, wgpu::ComputePipeline>>,
    slots: Mutex<Option<[Slot; 2]>>,
    select_layout: wgpu::BindGroupLayout,
    select_pipeline_layout: wgpu::PipelineLayout,
    /// Top-k selection, keyed by "larger is better".
    select_pipelines: Mutex<HashMap<bool, wgpu::ComputePipeline>>,
}

/// A GPU device with compiled kernels. Cheap to clone (shared handle).
#[derive(Clone)]
pub struct Gpu {
    inner: Arc<Inner>,
}

impl core::fmt::Debug for Gpu {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Gpu")
            .field("adapter", &self.inner.info.name)
            .field("backend", &self.inner.info.backend)
            .finish()
    }
}

/// A row-major `f32` matrix stored on the GPU, created by [`Gpu::upload`].
pub struct GpuMatrix {
    owner: Arc<Inner>,
    data: wgpu::Buffer,
    inv_norms: wgpu::Buffer,
    rows: usize,
    dim: usize,
    /// Padded depth / 4.
    kv4: u32,
}

impl core::fmt::Debug for GpuMatrix {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpuMatrix")
            .field("rows", &self.rows)
            .field("dim", &self.dim)
            .finish()
    }
}

impl GpuMatrix {
    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Length of each row.
    pub fn dim(&self) -> usize {
        self.dim
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    m: u32,
    n: u32,
    kv4: u32,
    row0: u32,
    rows: u32,
    _pad: [u32; 3],
}

fn kernel_for(metric: Metric) -> Result<(Op, Epilogue), GpuError> {
    Ok(match metric {
        Metric::Dot => (Op::Dot, Epilogue::Identity),
        Metric::Cosine => (Op::Dot, Epilogue::Cosine),
        Metric::CosineDistance => (Op::Dot, Epilogue::CosineDistance),
        Metric::SquaredEuclidean => (Op::SqDiff, Epilogue::Identity),
        Metric::Euclidean => (Op::SqDiff, Epilogue::Sqrt),
        m => return Err(GpuError::UnsupportedMetric(m)),
    })
}

/// Offset of row `i`'s first entry in the condensed layout.
fn condensed_offset(i: usize, n: usize) -> usize {
    i * n - i * (i + 1) / 2
}

impl Gpu {
    /// Opens the highest-performance GPU adapter available.
    ///
    /// The backend can be forced with the `WGPU_BACKEND` environment
    /// variable (`metal`, `vulkan`, `dx12`, `gl`).
    pub fn new() -> Result<Gpu, GpuError> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Gpu, GpuError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
        let limits = adapter.limits();
        // Cooperative matrices (Apple simdgroup_matrix) are an experimental
        // wgpu feature; SIMILARITY_GPU_COOP=0 turns them off.
        let coop_feature = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        let coop = adapter.features().contains(coop_feature)
            && std::env::var("SIMILARITY_GPU_COOP").map_or(true, |v| v != "0");
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("similarity"),
                required_limits: limits.clone(),
                required_features: if coop {
                    coop_feature
                } else {
                    wgpu::Features::empty()
                },
                // SAFETY: only requested for the cooperative-matrix kernel,
                // whose results are checked against the CPU in the tests.
                experimental_features: if coop {
                    unsafe { wgpu::ExperimentalFeatures::enabled() }
                } else {
                    wgpu::ExperimentalFeatures::disabled()
                },
                ..Default::default()
            })
            .await
            .map_err(|e| GpuError::Device(e.to_string()))?;
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("all_pairs"),
            entries: &[
                storage(0, true),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("all_pairs"),
            bind_group_layouts: &[Some(&bind_layout)],
            ..Default::default()
        });
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let select_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("select"),
            entries: &[
                storage(0, true),
                storage(1, false),
                storage(2, false),
                storage(3, false),
                uniform(4),
            ],
        });
        let select_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("select"),
                bind_group_layouts: &[Some(&select_layout)],
                ..Default::default()
            });
        let gpu = Gpu {
            inner: Arc::new(Inner {
                device,
                queue,
                info: adapter.get_info(),
                limits,
                tiles: std::sync::RwLock::new(Tiles::DEFAULT),
                coop,
                bind_layout,
                pipeline_layout,
                pipelines: Mutex::new(HashMap::new()),
                slots: Mutex::new(None),
                select_layout,
                select_pipeline_layout,
                select_pipelines: Mutex::new(HashMap::new()),
            }),
        };
        // Tile shape: SIMILARITY_GPU_TILES, else the tuning cache, else the
        // default; SIMILARITY_GPU_AUTOTUNE=1 tunes now.
        let chosen = Tiles::from_env().or_else(|| tuning_cache::load(&gpu.tuning_key()));
        if let Some(t) = chosen.filter(|&t| gpu.fits(t)) {
            *gpu.inner.tiles.write().unwrap_or_else(|e| e.into_inner()) = t;
        } else if std::env::var_os("SIMILARITY_GPU_AUTOTUNE").is_some_and(|v| v != "0") {
            gpu.autotune()?;
        }
        Ok(gpu)
    }

    /// Adapter name and backend, e.g. `"Apple M1 Max (Metal)"`.
    pub fn name(&self) -> String {
        format!("{} ({:?})", self.inner.info.name, self.inner.info.backend)
    }

    /// Copies `rows` (all of the same length) to the GPU.
    pub fn upload<R: AsRef<[f32]>>(&self, rows: &[R]) -> Result<GpuMatrix, GpuError> {
        let n = rows.len();
        let d = rows.first().map_or(0, |r| r.as_ref().len());
        for (i, r) in rows.iter().enumerate() {
            if r.as_ref().len() != d {
                return Err(BatchError::DimensionMismatch {
                    row: i,
                    expected: d,
                    found: r.as_ref().len(),
                }
                .into());
            }
        }
        // Padding that suits every valid tile shape, so matrices stay
        // usable when the tiles change (see `Tiles::is_valid`).
        let kpad = shader::DEPTH_PAD as usize;
        let kp = d.div_ceil(kpad).max(1) * kpad;
        let rpad = shader::ROW_PAD as usize;
        let np = n.div_ceil(rpad).max(1) * rpad;
        let bytes = (np * kp * 4) as u64;
        if bytes > self.max_binding() || u32::try_from(np * kp / 4).is_err() {
            return Err(GpuError::TooLarge(
                "matrix exceeds the maximum storage buffer size",
            ));
        }
        let mut data = vec![0f32; np * kp];
        let mut inv = vec![0f32; np];
        for (i, r) in rows.iter().enumerate() {
            let r = r.as_ref();
            data[i * kp..i * kp + d].copy_from_slice(r);
            let norm = crate::simd::l2_norm_simd(r);
            inv[i] = if norm == 0.0 { f32::NAN } else { 1.0 / norm };
        }
        use wgpu::util::DeviceExt;
        let device = &self.inner.device;
        let data = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("matrix"),
            contents: bytemuck::cast_slice(&data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let inv_norms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("inv_norms"),
            contents: bytemuck::cast_slice(&inv),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Ok(GpuMatrix {
            owner: self.inner.clone(),
            data,
            inv_norms,
            rows: n,
            dim: d,
            kv4: (kp / 4) as u32,
        })
    }

    fn max_binding(&self) -> u64 {
        self.inner
            .limits
            .max_storage_buffer_binding_size
            .min(self.inner.limits.max_buffer_size)
    }

    fn tiles(&self) -> Tiles {
        *self.inner.tiles.read().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether this device can run a tile shape (workgroup size and memory).
    fn fits(&self, t: Tiles) -> bool {
        let l = &self.inner.limits;
        t.is_valid()
            && t.threads() <= l.max_compute_invocations_per_workgroup
            && t.bn / t.tn <= l.max_compute_workgroup_size_x
            && t.bm / t.tm <= l.max_compute_workgroup_size_y
            && t.shared_bytes() <= l.max_compute_workgroup_storage_size
    }

    /// Key of this adapter and driver in the tuning cache.
    fn tuning_key(&self) -> String {
        let i = &self.inner.info;
        format!(
            "{}|{:?}|{}|{}|{}",
            i.name,
            i.backend,
            i.driver,
            i.driver_info,
            env!("CARGO_PKG_VERSION")
        )
    }

    /// Times candidate tile shapes of the plain kernel on this GPU, keeps
    /// the fastest and stores it in the tuning cache, so later
    /// [`Gpu::new`] calls on this machine use it. Takes a few seconds.
    ///
    /// The plain kernel computes Euclidean distances everywhere and dot
    /// products on GPUs without cooperative matrices. Returns a
    /// description of the chosen shape.
    pub fn autotune(&self) -> Result<String, GpuError> {
        let d = 512;
        let gen = |rows: usize, seed: usize| -> Vec<Vec<f32>> {
            (0..rows)
                .map(|r| {
                    (0..d)
                        .map(|k| (((r * d + k + seed) * 2654435761) % 1000) as f32 / 1000.0 - 0.5)
                        .collect()
                })
                .collect()
        };
        let (a, b) = (self.upload(&gen(1024, 1))?, self.upload(&gen(4096, 2))?);
        let ops: &[(Op, Epilogue)] = if self.inner.coop {
            &[(Op::SqDiff, Epilogue::Identity)]
        } else {
            &[
                (Op::Dot, Epilogue::Identity),
                (Op::SqDiff, Epilogue::Identity),
            ]
        };
        let mut best: Option<(f64, Tiles)> = None;
        for t in TUNING_CANDIDATES.iter().copied().filter(|&t| self.fits(t)) {
            // Geometric mean over the operations the plain kernel serves.
            let mut score = 1.0;
            for &(op, epi) in ops {
                let k = Kernel {
                    op,
                    epi,
                    layout: Layout::Full,
                    coop: false,
                    tiles: t,
                };
                score *= self.measure(k, &a, &b, 1)?;
            }
            let score = score.powf(1.0 / ops.len() as f64);
            if best.is_none_or(|(s, _)| score > s) {
                best = Some((score, t));
            }
        }
        let (score, t) = best.ok_or(GpuError::TooLarge("no tile shape fits this GPU"))?;
        *self.inner.tiles.write().unwrap_or_else(|e| e.into_inner()) = t;
        tuning_cache::store(&self.tuning_key(), t);
        Ok(format!(
            "{}x{} tiles, depth {}, {}x{} per thread: {score:.0} GFLOP/s",
            t.bm, t.bn, t.bk, t.tm, t.tn
        ))
    }

    fn kernel(&self, op: Op, epi: Epilogue, layout: Layout) -> Kernel {
        Kernel {
            op,
            epi,
            layout,
            coop: self.inner.coop && op == Op::Dot,
            tiles: self.tiles(),
        }
    }

    /// Workgroups for `rows × n` outputs.
    fn grid(&self, k: Kernel, n: usize, rows: usize) -> (u32, u32) {
        let (bm, bn) = if k.coop {
            (shader::COOP_TILE as usize, shader::COOP_TILE as usize)
        } else {
            (k.tiles.bm as usize, k.tiles.bn as usize)
        };
        (n.div_ceil(bn) as u32, rows.div_ceil(bm) as u32)
    }

    /// Chunks start at multiples of this many rows (a multiple of every
    /// kernel's tile height).
    fn granule(&self) -> usize {
        shader::ROW_PAD as usize
    }

    /// Whether dot products use cooperative matrices (Apple
    /// `simdgroup_matrix`), wgpu's experimental feature.
    #[doc(hidden)]
    pub fn uses_cooperative_matrices(&self) -> bool {
        self.inner.coop
    }

    fn pipeline(&self, k: Kernel) -> wgpu::ComputePipeline {
        let mut cache = self
            .inner
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cache
            .entry(k)
            .or_insert_with(|| {
                let device = &self.inner.device;
                let src = if k.coop {
                    shader::all_pairs_coop(k.epi, k.layout)
                } else {
                    shader::all_pairs(k.tiles, k.op, k.epi, k.layout)
                };
                if let Ok(dir) = std::env::var("SIMILARITY_GPU_DUMP") {
                    let _ = std::fs::write(
                        format!("{dir}/{:?}_{:?}_{:?}.wgsl", k.op, k.epi, k.layout),
                        &src,
                    );
                }
                let desc = wgpu::ShaderModuleDescriptor {
                    label: Some("all_pairs"),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                };
                // SAFETY: the generated kernel only indexes inside its
                // buffers: operands are padded to whole tiles (rows to a
                // multiple of BM and BN, depth to BK), chunks start at
                // multiples of BM, and every output and norm access is
                // guarded by `row < row_end` / `col < n`, with the output
                // buffer sized for the largest chunk. Its loops have
                // uniform, finite trip counts. Without the checks, naga
                // would add a bounds check to every load and an iteration
                // counter to every loop.
                let module = unsafe {
                    device
                        .create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked())
                };
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("all_pairs"),
                    layout: Some(&self.inner.pipeline_layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        zero_initialize_workgroup_memory: false,
                        ..Default::default()
                    },
                    cache: None,
                })
            })
            .clone()
    }

    fn check_pair(&self, a: &GpuMatrix, b: &GpuMatrix) -> Result<(), GpuError> {
        if !Arc::ptr_eq(&a.owner, &self.inner) || !Arc::ptr_eq(&b.owner, &self.inner) {
            return Err(GpuError::DifferentDevice);
        }
        if a.dim != b.dim {
            return Err(BatchError::DimensionMismatch {
                row: 0,
                expected: a.dim,
                found: b.dim,
            }
            .into());
        }
        Ok(())
    }

    /// All pairs `metric(a[i], b[j])` as an `a.rows() × b.rows()` matrix.
    pub fn cdist(
        &self,
        a: &GpuMatrix,
        b: &GpuMatrix,
        metric: Metric,
    ) -> Result<DistanceMatrix<f32>, GpuError> {
        let mut data = vec![0f32; a.rows * b.rows];
        self.cdist_into(a, b, metric, &mut data)?;
        Ok(DistanceMatrix {
            rows: a.rows,
            cols: b.rows,
            data,
        })
    }

    /// [`Gpu::cdist`] into a caller-provided buffer of length
    /// `a.rows() * b.rows()` (row-major). Every entry is overwritten.
    pub fn cdist_into(
        &self,
        a: &GpuMatrix,
        b: &GpuMatrix,
        metric: Metric,
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        self.check_pair(a, b)?;
        if out.len() != a.rows * b.rows {
            return Err(
                BatchError::InvalidArgument("output length must be a.rows() * b.rows()").into(),
            );
        }
        let (op, epi) = kernel_for(metric)?;
        self.run(a, b, self.kernel(op, epi, Layout::Full), out)
    }

    /// Condensed pairwise matrix of the rows of `a` (strict upper triangle,
    /// row by row, length `n(n−1)/2`), like [`crate::batch::pdist`].
    pub fn pdist(&self, a: &GpuMatrix, metric: Metric) -> Result<Vec<f32>, GpuError> {
        let n = a.rows;
        let mut out = vec![0f32; n * n.saturating_sub(1) / 2];
        self.pdist_into(a, metric, &mut out)?;
        Ok(out)
    }

    /// [`Gpu::pdist`] into a caller-provided buffer of length `n(n−1)/2`.
    pub fn pdist_into(
        &self,
        a: &GpuMatrix,
        metric: Metric,
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        self.check_pair(a, a)?;
        let n = a.rows;
        if out.len() != n * n.saturating_sub(1) / 2 {
            return Err(BatchError::InvalidArgument("output length must be n(n-1)/2").into());
        }
        let (op, epi) = kernel_for(metric)?;
        self.run(a, a, self.kernel(op, epi, Layout::Condensed), out)
    }

    /// The `k` rows of `library` closest to each row of `queries`, best
    /// first, like [`crate::batch::top_k_many`] ("closest" is largest for
    /// similarities, smallest for distances; NaN scores are skipped; ties
    /// go to the lower index).
    ///
    /// Scores never leave the GPU: each chunk of queries is scored and
    /// reduced to its top `k` there, so only `k` hits per query are copied
    /// back. This is much faster than [`Gpu::cdist`] followed by a CPU
    /// selection when the library is large.
    pub fn top_k_many(
        &self,
        queries: &GpuMatrix,
        library: &GpuMatrix,
        k: usize,
        metric: Metric,
    ) -> Result<Vec<Vec<Neighbor<f32>>>, GpuError> {
        self.check_pair(queries, library)?;
        if k == 0 {
            return Err(BatchError::InvalidArgument("k must be > 0").into());
        }
        let (op, epi) = kernel_for(metric)?;
        let (m, n) = (queries.rows, library.rows);
        if m == 0 {
            return Ok(Vec::new());
        }
        if n == 0 {
            return Ok(vec![Vec::new(); m]);
        }
        let k = k.min(n);
        if u32::try_from(n).is_err() || u32::try_from(m).is_err() || u32::try_from(m * k).is_err() {
            return Err(GpuError::TooLarge("more than 2^32 rows or hits"));
        }
        let inner = &*self.inner;
        let device = &inner.device;
        let bm = self.granule();
        let max_elems = (self.max_binding().min(CHUNK_BYTES) / 4) as usize;
        // Whole tiles, about CHUNK_BYTES of scores, and at most 65535 rows
        // (one selection workgroup per row).
        let rows = ((max_elems / n).min(65535) / bm * bm)
            .max(bm)
            .min(m.div_ceil(bm) * bm);
        if (rows * n * 4) as u64 > self.max_binding() {
            return Err(GpuError::TooLarge(
                "one tile row of scores exceeds the buffer limit",
            ));
        }
        let kernel = self.kernel(op, epi, Layout::Full);
        let scores_pipeline = self.pipeline(kernel);
        let select_pipeline = self.select_pipeline(metric.is_similarity());
        let slots = self.take_slots((rows * n * 4) as u64);
        let slot = &slots[0];
        use wgpu::BufferUsages as U;
        let buffer = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let hits_bytes = rows * k * 4;
        let idx = buffer("top_k_idx", hits_bytes, U::STORAGE | U::COPY_SRC);
        let val = buffer("top_k_val", hits_bytes, U::STORAGE | U::COPY_SRC);
        let cnt = buffer("top_k_cnt", rows * 4, U::STORAGE | U::COPY_SRC);
        let staging = buffer(
            "top_k_staging",
            2 * hits_bytes + rows * 4,
            U::MAP_READ | U::COPY_DST,
        );
        let select_params = buffer("select_params", 16, U::UNIFORM | U::COPY_DST);
        let scores_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("all_pairs"),
            layout: &inner.bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: queries.data.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: library.data.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: queries.inv_norms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: library.inv_norms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: slot.out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: slot.params.as_entire_binding(),
                },
            ],
        });
        let select_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("select"),
            layout: &inner.select_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slot.out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: idx.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: val.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cnt.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: select_params.as_entire_binding(),
                },
            ],
        });
        let similarity = metric.is_similarity();
        let mut result = Vec::with_capacity(m);
        let mut status = Ok(());
        for r0 in (0..m).step_by(rows) {
            let r1 = (r0 + rows).min(m);
            let nr = r1 - r0;
            let params = Params {
                m: m as u32,
                n: n as u32,
                kv4: queries.kv4,
                row0: r0 as u32,
                rows: nr as u32,
                _pad: [0; 3],
            };
            inner
                .queue
                .write_buffer(&slot.params, 0, bytemuck::bytes_of(&params));
            inner.queue.write_buffer(
                &select_params,
                0,
                bytemuck::cast_slice(&[n as u32, k as u32, nr as u32, 0]),
            );
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("top_k"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&scores_pipeline);
                pass.set_bind_group(0, &scores_bind, &[]);
                let (gx, gy) = self.grid(kernel, n, nr);
                pass.dispatch_workgroups(gx, gy, 1);
                pass.set_pipeline(&select_pipeline);
                pass.set_bind_group(0, &select_bind, &[]);
                pass.dispatch_workgroups(nr as u32, 1, 1);
            }
            let hb = (nr * k * 4) as u64;
            enc.copy_buffer_to_buffer(&idx, 0, &staging, 0, hb);
            enc.copy_buffer_to_buffer(&val, 0, &staging, hb, hb);
            enc.copy_buffer_to_buffer(&cnt, 0, &staging, 2 * hb, (nr * 4) as u64);
            let index = inner.queue.submit(Some(enc.finish()));
            let mut words = vec![0u32; 2 * nr * k + nr];
            if let Err(e) = self.read_u32(&staging, index, &mut words) {
                status = Err(e);
                break;
            }
            let (ids, rest) = words.split_at(nr * k);
            let (vals, counts) = rest.split_at(nr * k);
            for r in 0..nr {
                let c = (counts[r] as usize).min(k);
                let mut hits: Vec<Neighbor<f32>> = (0..c)
                    .map(|j| Neighbor {
                        index: ids[r * k + j] as usize,
                        score: f32::from_bits(vals[r * k + j]),
                    })
                    .collect();
                hits.sort_by(|a, b| rank(similarity, a, b));
                result.push(hits);
            }
        }
        if status.is_err() {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        *inner.slots.lock().unwrap_or_else(|e| e.into_inner()) = Some(slots);
        status.map(|()| result)
    }

    /// [`Gpu::top_k_many`] for a single query.
    pub fn top_k(
        &self,
        query: &[f32],
        library: &GpuMatrix,
        k: usize,
        metric: Metric,
    ) -> Result<Vec<Neighbor<f32>>, GpuError> {
        let q = self.upload(&[query])?;
        Ok(self
            .top_k_many(&q, library, k, metric)?
            .pop()
            .unwrap_or_default())
    }

    fn select_pipeline(&self, similarity: bool) -> wgpu::ComputePipeline {
        let mut cache = self
            .inner
            .select_pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cache
            .entry(similarity)
            .or_insert_with(|| {
                let device = &self.inner.device;
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("select"),
                    source: wgpu::ShaderSource::Wgsl(shader::select(similarity).into()),
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("select"),
                    layout: Some(&self.inner.select_pipeline_layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .clone()
    }

    /// Throughput of the all-pairs kernel alone in GFLOP/s (2·rows·n·d per
    /// dispatch), without copying results back: one chunk of up to 2048
    /// rows of `a` against all of `b`, dispatched `reps` times in one
    /// submission. For benchmarking and tuning.
    #[doc(hidden)]
    pub fn kernel_gflops(
        &self,
        a: &GpuMatrix,
        b: &GpuMatrix,
        metric: Metric,
        reps: u32,
    ) -> Result<f64, GpuError> {
        self.check_pair(a, b)?;
        let (op, epi) = kernel_for(metric)?;
        self.measure(self.kernel(op, epi, Layout::Full), a, b, reps)
    }

    fn measure(
        &self,
        kernel: Kernel,
        a: &GpuMatrix,
        b: &GpuMatrix,
        reps: u32,
    ) -> Result<f64, GpuError> {
        let inner = &*self.inner;
        let device = &inner.device;
        let n = b.rows;
        let rows = a.rows.clamp(1, 2048);
        let pipeline = self.pipeline(kernel);
        let slots = self.take_slots((rows * n * 4) as u64);
        let slot = &slots[0];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("all_pairs"),
            layout: &inner.bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a.data.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b.data.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: a.inv_norms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b.inv_norms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: slot.out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: slot.params.as_entire_binding(),
                },
            ],
        });
        let params = Params {
            m: a.rows as u32,
            n: n as u32,
            kv4: a.kv4,
            row0: 0,
            rows: rows as u32,
            _pad: [0; 3],
        };
        inner
            .queue
            .write_buffer(&slot.params, 0, bytemuck::bytes_of(&params));
        let run = |reps: u32| -> Result<f64, GpuError> {
            let start = std::time::Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind, &[]);
                let (gx, gy) = self.grid(kernel, n, rows);
                for _ in 0..reps {
                    pass.dispatch_workgroups(gx, gy, 1);
                }
            }
            let index = inner.queue.submit(Some(enc.finish()));
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(index),
                    timeout: None,
                })
                .map_err(|e| GpuError::Readback(e.to_string()))?;
            Ok(start.elapsed().as_secs_f64())
        };
        // Short bursts of about 30 ms, best of 7: long sustained runs on
        // Apple GPUs measured up to 2x below what real calls achieve.
        let mut reps = reps.max(1);
        let result = (|| -> Result<(f64, u32), GpuError> {
            run(reps)?;
            let secs = run(reps)?;
            reps = ((reps as f64) * 0.03 / secs.max(1e-5))
                .ceil()
                .clamp(1.0, (1 << 16) as f64) as u32;
            let mut best = f64::INFINITY;
            for _ in 0..7 {
                best = best.min(run(reps)?);
            }
            Ok((best, reps))
        })();
        *inner.slots.lock().unwrap_or_else(|e| e.into_inner()) = Some(slots);
        let (secs, reps) = result?;
        Ok(2.0 * (rows * n * a.dim) as f64 * reps as f64 / secs / 1e9)
    }

    /// Output buffers for one chunk in flight, reused across calls (new
    /// buffers would be zero-filled by wgpu before their first use).
    fn take_slots(&self, bytes: u64) -> [Slot; 2] {
        let cached = self
            .inner
            .slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        match cached {
            Some(s) if s[0].bytes >= bytes => s,
            _ => [
                Slot::new(&self.inner.device, bytes),
                Slot::new(&self.inner.device, bytes),
            ],
        }
    }

    /// Computes the output in chunks of rows of `a` and copies each chunk
    /// into `out`. Two chunks are in flight, so the GPU computes the next
    /// chunk while the CPU copies the previous one out.
    fn run(
        &self,
        a: &GpuMatrix,
        b: &GpuMatrix,
        k: Kernel,
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let (m, n) = (a.rows, b.rows);
        if out.is_empty() {
            return Ok(());
        }
        if u32::try_from(n).is_err() || u32::try_from(m).is_err() {
            return Err(GpuError::TooLarge("more than 2^32 rows"));
        }
        let bm = self.granule();
        // Rows per chunk: whole tiles, about CHUNK_BYTES of output (within
        // one binding), and `rows · 2n` within u32 for the condensed index
        // arithmetic in the shader.
        let max_elems = (self.max_binding().min(CHUNK_BYTES) / 4) as usize;
        let rows = ((max_elems / n).min((u32::MAX as usize) / (2 * n)) / bm * bm).max(bm);
        if (rows * n * 4) as u64 > self.max_binding() || rows * 2 * n > u32::MAX as usize {
            return Err(GpuError::TooLarge(
                "one tile row of the output exceeds the buffer limit",
            ));
        }
        let rows = rows.min(m.div_ceil(bm) * bm);
        let chunk_elems = |r0: usize, r1: usize| match k.layout {
            Layout::Full => (r1 - r0) * n,
            Layout::Condensed => condensed_offset(r1.min(n), n) - condensed_offset(r0.min(n), n),
        };
        let chunks: Vec<(usize, usize, usize)> = (0..m)
            .step_by(rows)
            .map(|r0| {
                let r1 = (r0 + rows).min(m);
                (r0, r1, chunk_elems(r0, r1))
            })
            .filter(|c| c.2 > 0)
            .collect();
        let cap = chunks.iter().map(|c| c.2).max().unwrap_or(1) as u64 * 4;
        let inner = &*self.inner;
        let device = &inner.device;
        let pipeline = self.pipeline(k);
        let slots = self.take_slots(cap);
        let binds: Vec<wgpu::BindGroup> = slots
            .iter()
            .map(|slot| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("all_pairs"),
                    layout: &inner.bind_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: a.data.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: b.data.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: a.inv_norms.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: b.inv_norms.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: slot.out.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: slot.params.as_entire_binding(),
                        },
                    ],
                })
            })
            .collect();
        let submit = |c: usize| {
            let (r0, r1, len) = chunks[c];
            let slot = &slots[c % 2];
            let params = Params {
                m: m as u32,
                n: n as u32,
                kv4: a.kv4,
                row0: r0 as u32,
                rows: (r1 - r0) as u32,
                _pad: [0; 3],
            };
            inner
                .queue
                .write_buffer(&slot.params, 0, bytemuck::bytes_of(&params));
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("all_pairs"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &binds[c % 2], &[]);
                let (gx, gy) = self.grid(k, n, r1 - r0);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            enc.copy_buffer_to_buffer(&slot.out, 0, &slot.staging, 0, (len * 4) as u64);
            inner.queue.submit(Some(enc.finish()))
        };
        let mut pending = Some(submit(0));
        let mut dst = &mut out[..];
        let mut result = Ok(());
        for c in 0..chunks.len() {
            let index = pending.take().expect("chunk submitted");
            if c + 1 < chunks.len() {
                pending = Some(submit(c + 1));
            }
            let (head, tail) = core::mem::take(&mut dst).split_at_mut(chunks[c].2);
            if let Err(e) = self.read(&slots[c % 2].staging, index, head) {
                result = Err(e);
                break;
            }
            dst = tail;
        }
        if result.is_err() {
            // Let outstanding work finish before the buffers are reused.
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        *inner.slots.lock().unwrap_or_else(|e| e.into_inner()) = Some(slots);
        result
    }

    /// Waits for submission `index`, then maps the first `dst.len()` values
    /// of `staging`, copies them into `dst` and unmaps.
    fn read(
        &self,
        staging: &wgpu::Buffer,
        index: wgpu::SubmissionIndex,
        dst: &mut [f32],
    ) -> Result<(), GpuError> {
        let slice = staging.slice(..(dst.len() * 4) as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.inner
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        rx.recv()
            .map_err(|e| GpuError::Readback(e.to_string()))?
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        {
            let view = slice
                .get_mapped_range()
                .map_err(|e| GpuError::Readback(e.to_string()))?;
            copy(bytemuck::cast_slice(&view), dst);
        }
        staging.unmap();
        Ok(())
    }

    /// [`Gpu::read`] for `u32` data (copied bit for bit).
    fn read_u32(
        &self,
        staging: &wgpu::Buffer,
        index: wgpu::SubmissionIndex,
        dst: &mut [u32],
    ) -> Result<(), GpuError> {
        self.read(staging, index, bytemuck::cast_slice_mut(dst))
    }
}

/// Tile shapes [`Gpu::autotune`] tries.
const TUNING_CANDIDATES: [Tiles; 9] = [
    Tiles {
        bm: 128,
        bn: 64,
        bk: 8,
        tm: 8,
        tn: 4,
    },
    Tiles {
        bm: 128,
        bn: 32,
        bk: 8,
        tm: 8,
        tn: 4,
    },
    Tiles {
        bm: 128,
        bn: 128,
        bk: 8,
        tm: 8,
        tn: 4,
    },
    Tiles {
        bm: 64,
        bn: 64,
        bk: 8,
        tm: 4,
        tn: 4,
    },
    Tiles {
        bm: 64,
        bn: 32,
        bk: 8,
        tm: 4,
        tn: 4,
    },
    Tiles {
        bm: 128,
        bn: 64,
        bk: 16,
        tm: 8,
        tn: 4,
    },
    Tiles {
        bm: 256,
        bn: 64,
        bk: 8,
        tm: 8,
        tn: 4,
    },
    Tiles {
        bm: 128,
        bn: 128,
        bk: 8,
        tm: 8,
        tn: 8,
    },
    Tiles {
        bm: 64,
        bn: 128,
        bk: 8,
        tm: 4,
        tn: 8,
    },
];

/// Tile shapes chosen by [`Gpu::autotune`], one `key<TAB>bm,bn,bk,tm,tn`
/// line per adapter, in `$SIMILARITY_GPU_CACHE` or the user's cache
/// directory.
mod tuning_cache {
    use super::Tiles;
    use std::path::PathBuf;

    fn path() -> Option<PathBuf> {
        if let Some(p) = std::env::var_os("SIMILARITY_GPU_CACHE") {
            return Some(PathBuf::from(p));
        }
        let dir = if cfg!(target_os = "macos") {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches"))
        } else if cfg!(windows) {
            std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
        } else {
            std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        }?;
        Some(dir.join("similarity").join("gpu_tiles.tsv"))
    }

    pub(super) fn load(key: &str) -> Option<Tiles> {
        let text = std::fs::read_to_string(path()?).ok()?;
        text.lines()
            .filter_map(|l| l.split_once('\t'))
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| Tiles::parse(v))
    }

    /// Best effort: a cache that cannot be written only costs re-tuning.
    pub(super) fn store(key: &str, t: Tiles) {
        let Some(path) = path() else { return };
        let old = std::fs::read_to_string(&path).unwrap_or_default();
        let mut text: String = old
            .lines()
            .filter(|l| l.split_once('\t').is_none_or(|(k, _)| k != key))
            .map(|l| format!("{l}\n"))
            .collect();
        text += &format!("{key}\t{},{},{},{},{}\n", t.bm, t.bn, t.bk, t.tm, t.tn);
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(&path, text);
    }
}

/// Best-first order of hits: by score, then by index (like the CPU).
fn rank(similarity: bool, a: &Neighbor<f32>, b: &Neighbor<f32>) -> core::cmp::Ordering {
    let by_score = if similarity {
        b.score.total_cmp(&a.score)
    } else {
        a.score.total_cmp(&b.score)
    };
    by_score.then(a.index.cmp(&b.index))
}

/// Output bytes computed per chunk (tiny in tests, so they cover several
/// chunks and the double buffering).
const CHUNK_BYTES: u64 = if cfg!(test) { 64 << 10 } else { 64 << 20 };

/// Copies `src` into `dst`, on several threads for large buffers (one
/// thread copies only ~10 GB/s).
fn copy(src: &[f32], dst: &mut [f32]) {
    #[cfg(feature = "parallel")]
    if src.len() >= 1 << 20 {
        use rayon::prelude::*;
        dst.par_chunks_mut(1 << 18)
            .zip(src.par_chunks(1 << 18))
            .for_each(|(d, s)| d.copy_from_slice(s));
        return;
    }
    dst.copy_from_slice(src);
}

/// Output and staging buffers for one chunk.
struct Slot {
    out: wgpu::Buffer,
    staging: wgpu::Buffer,
    params: wgpu::Buffer,
    bytes: u64,
}

impl Slot {
    fn new(device: &wgpu::Device, bytes: u64) -> Slot {
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        Slot {
            out: buffer("out", bytes, U::STORAGE | U::COPY_SRC),
            staging: buffer("staging", bytes, U::MAP_READ | U::COPY_DST),
            params: buffer(
                "params",
                core::mem::size_of::<Params>() as u64,
                U::UNIFORM | U::COPY_DST,
            ),
            bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch;

    fn gpu() -> Option<Gpu> {
        match Gpu::new() {
            Ok(g) => Some(g),
            // CI sets SIMILARITY_GPU_REQUIRED so a missing adapter fails
            // instead of silently skipping.
            Err(e) if std::env::var_os("SIMILARITY_GPU_REQUIRED").is_some() => {
                panic!("no GPU: {e}")
            }
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                None
            }
        }
    }

    fn data(n: usize, d: usize, seed: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                (0..d)
                    .map(|k| (((i * 7 + k * 13 + seed) % 29) as f32 - 14.0) / 7.0)
                    .collect()
            })
            .collect()
    }

    fn close(x: f32, y: f32, tol: f32) -> bool {
        (x.is_nan() && y.is_nan()) || (x - y).abs() <= tol * (1.0 + y.abs())
    }

    const METRICS: [Metric; 5] = [
        Metric::Dot,
        Metric::Cosine,
        Metric::CosineDistance,
        Metric::SquaredEuclidean,
        Metric::Euclidean,
    ];

    #[test]
    fn cdist_matches_cpu() {
        let Some(g) = gpu() else { return };
        // Shapes that are not multiples of the tiles, plus a zero row.
        for (m, n, d) in [(1, 1, 1), (5, 3, 7), (130, 257, 33), (300, 129, 100)] {
            let mut a = data(m, d, 1);
            let b = data(n, d, 2);
            a[0] = vec![0.0; d];
            let (ga, gb) = (g.upload(&a).unwrap(), g.upload(&b).unwrap());
            for metric in METRICS {
                let want = batch::cdist(&a, &b, metric).unwrap();
                let got = g.cdist(&ga, &gb, metric).unwrap();
                for (i, (x, y)) in got.data.iter().zip(&want.data).enumerate() {
                    assert!(
                        close(*x, *y, 1e-4),
                        "{metric:?} {m}x{n}x{d} at {i}: gpu {x} cpu {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn pdist_matches_cpu() {
        let Some(g) = gpu() else { return };
        for (n, d) in [(2, 3), (129, 17), (300, 64)] {
            let mut a = data(n, d, 3);
            a[n / 2] = vec![0.0; d];
            let ga = g.upload(&a).unwrap();
            for metric in METRICS {
                let want = batch::pdist(&a, metric).unwrap();
                let got = g.pdist(&ga, metric).unwrap();
                assert_eq!(got.len(), want.len());
                for (i, (x, y)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        close(*x, *y, 1e-4),
                        "{metric:?} n={n} d={d} at {i}: gpu {x} cpu {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn top_k_matches_cpu() {
        let Some(g) = gpu() else { return };
        for (m, n, d, k) in [
            (1, 1, 3, 1),
            (7, 300, 17, 5),
            (130, 1000, 33, 10),
            (3, 50, 8, 80),
        ] {
            let mut q = data(m, d, 5);
            let mut lib = data(n, d, 6);
            q[0] = vec![0.0; d]; // NaN scores for cosine: no hits
            if n > 2 {
                lib[1] = lib[2].clone(); // ties
                lib[n - 1] = vec![0.0; d];
            }
            let (gq, gl) = (g.upload(&q).unwrap(), g.upload(&lib).unwrap());
            for metric in METRICS {
                let want = batch::top_k_many(&q, &lib, k, metric).unwrap();
                let got = g.top_k_many(&gq, &gl, k, metric).unwrap();
                assert_eq!(got.len(), want.len());
                for (r, (x, y)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(x.len(), y.len(), "{metric:?} {m}x{n}x{d} k={k} row {r}");
                    for (a, b) in x.iter().zip(y) {
                        // Scores agree up to rounding; near-ties may swap.
                        assert!(
                            close(a.score, b.score, 1e-4),
                            "{metric:?} row {r}: {a:?} vs {b:?}"
                        );
                    }
                    // Each hit's index really has the reported score. Which
                    // of several (nearly) tied rows is chosen can differ from
                    // the CPU by one rounding step, so the index sets are
                    // not compared directly.
                    for h in x {
                        let cpu = metric.eval(&q[r], &lib[h.index]).unwrap();
                        assert!(
                            close(h.score, cpu, 1e-4),
                            "{metric:?} row {r}: hit {h:?}, CPU score {cpu}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn top_k_breaks_ties_by_index() {
        let Some(g) = gpu() else { return };
        // 600 identical rows (> one 256-entry block) and a better one.
        let mut lib = vec![vec![1.0_f32, 0.0]; 600];
        lib[450] = vec![2.0, 0.0];
        let gl = g.upload(&lib).unwrap();
        let hits = g.top_k(&[1.0, 0.0], &gl, 4, Metric::Dot).unwrap();
        let idx: Vec<_> = hits.iter().map(|h| h.index).collect();
        assert_eq!(idx, [450, 0, 1, 2]);
        let hits = g.top_k(&[1.0, 0.0], &gl, 3, Metric::Euclidean).unwrap();
        assert_eq!(hits.iter().map(|h| h.index).collect::<Vec<_>>(), [0, 1, 2]);
    }

    #[test]
    fn every_tuning_candidate_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (a, b) = (data(300, 37, 1), data(260, 37, 2));
        let (ga, gb) = (g.upload(&a).unwrap(), g.upload(&b).unwrap());
        for t in TUNING_CANDIDATES.iter().copied().filter(|&t| g.fits(t)) {
            *g.inner.tiles.write().unwrap() = t;
            for metric in [Metric::Dot, Metric::SquaredEuclidean] {
                let want = batch::cdist(&a, &b, metric).unwrap();
                let got = g.cdist(&ga, &gb, metric).unwrap();
                for (x, y) in got.data.iter().zip(&want.data) {
                    assert!(close(*x, *y, 1e-4), "{t:?} {metric:?}: gpu {x} cpu {y}");
                }
                let want = batch::pdist(&a, metric).unwrap();
                let got = g.pdist(&ga, metric).unwrap();
                for (x, y) in got.iter().zip(&want) {
                    assert!(
                        close(*x, *y, 1e-4),
                        "{t:?} {metric:?} pdist: gpu {x} cpu {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_bad_input() {
        let Some(g) = gpu() else { return };
        let a = g.upload(&data(3, 4, 0)).unwrap();
        let b = g.upload(&data(3, 5, 0)).unwrap();
        assert!(matches!(
            g.cdist(&a, &b, Metric::Dot),
            Err(GpuError::Batch(_))
        ));
        assert_eq!(
            g.cdist(&a, &a, Metric::Manhattan).unwrap_err(),
            GpuError::UnsupportedMetric(Metric::Manhattan)
        );
        assert!(g.cdist_into(&a, &a, Metric::Dot, &mut [0.0; 8]).is_err());
        let other = Gpu::new().unwrap();
        assert_eq!(
            other.cdist(&a, &a, Metric::Dot).unwrap_err(),
            GpuError::DifferentDevice
        );
    }
}
