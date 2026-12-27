//! Qwen3 layers on `rust_adaptive_compute_engine` (ACE): prompts on the GPU,
//! single tokens on the CPU, with one set of keys and values.
//!
//! ACE tests a GPU in a child process before opening it here, because some
//! drivers take the whole process down. A model uses this path only when a GPU
//! passed that test and is faster than the CPU for prompts; otherwise its
//! layers run on the candle kernels.
//!
//! The device is a fixed function of the number of rows, decided while the
//! model loads. Choosing by the timings of the moment would let the same
//! request give differently rounded logits from one call to the next.

use std::{
    ffi::OsString,
    io,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use candle_core::{Device, quantized::GgmlDType};
use rust_adaptive_compute_engine as ace;
pub use rust_adaptive_compute_engine::probe_hook;
use rust_ai_serving_engine_core::{RuntimeDevice, RuntimeDeviceKind};

use crate::{
    gguf::GgufFile,
    kv::{KV_CHUNK, KvDtype, KvStore},
    profiling,
    qwen3_model::KvShape,
};

/// Row counts the GPU is considered for.
const ROW_STEPS: [usize; 6] = [16, 32, 64, 128, 256, 512];

/// Rows from which `RASE_GPU=1` uses a GPU that did not measure faster.
const FORCED_ROWS: usize = 32;

static PROBE_COMMAND: OnceLock<fn() -> Vec<OsString>> = OnceLock::new();

/// Sets how to start the program that tests the GPU, for hosts whose
/// executable cannot call [`probe_hook`] itself, such as a Python
/// interpreter. The program must call [`probe_hook`]. `command` returns the
/// program and its arguments, or nothing for the default, and is called when
/// the first model load opens the GPU. Only the first call has an effect.
pub fn set_probe_command(command: fn() -> Vec<OsString>) {
    let _ = PROBE_COMMAND.set(command);
}

/// The opened GPU, shared by every model of the process.
#[derive(Debug)]
pub struct Accelerator {
    engine: ace::Engine,
    /// Use the GPU without comparing it with the CPU.
    forced: bool,
    /// The device was lost; everything runs on the CPU from then on.
    lost: AtomicBool,
    /// The layer at which a test loses the device.
    #[cfg(test)]
    pub lose_at: OnceLock<usize>,
}

impl Accelerator {
    fn open() -> Result<Self, String> {
        let setting = std::env::var("RASE_GPU").unwrap_or_default();
        if setting == "0" {
            return Err("RASE_GPU=0".to_owned());
        }
        let forced = setting == "1";
        if !forced && !cfg!(target_arch = "x86_64") {
            // Single tokens run on the CPU kernels of ACE, which are only
            // vectorized for x86-64. RASE_GPU=1 accepts that.
            return Err("not enabled by default on this processor type".to_owned());
        }
        let command = PROBE_COMMAND.get().map(|command| command());
        let mut builder = ace::Engine::builder().probe_command(command.unwrap_or_default());
        // One setting sizes both thread pools (see `threading`).
        let threads = std::env::var("CANDLE_NUM_THREADS").ok();
        if let Some(threads) = threads.and_then(|value| value.trim().parse().ok()) {
            builder = builder.threads(threads);
        }
        let engine = builder.build();
        if engine.gpu_name().is_some() {
            return Ok(Self::new(engine, forced));
        }
        let reasons: Vec<String> = engine
            .probe_reports()
            .iter()
            .filter_map(|report| {
                Some(format!(
                    "{:?}: {}",
                    report.backend,
                    report.failure.as_ref()?
                ))
            })
            .collect();
        Err(format!("no usable GPU ({})", reasons.join("; ")))
    }

    pub(crate) fn new(engine: ace::Engine, forced: bool) -> Self {
        Self {
            engine,
            forced,
            lost: AtomicBool::new(false),
            #[cfg(test)]
            lose_at: OnceLock::new(),
        }
    }

    /// The accelerator of this process. The first call opens the GPU, which
    /// takes seconds on a machine that was not tested before.
    pub fn shared() -> Result<Arc<Self>, String> {
        static SHARED: OnceLock<Result<Arc<Accelerator>, String>> = OnceLock::new();
        SHARED.get_or_init(|| Self::open().map(Arc::new)).clone()
    }

    /// The accelerator for a model on `runtime`, or why there is none.
    pub(crate) fn for_runtime(runtime: &RuntimeDevice) -> Result<Arc<Self>, String> {
        if runtime.is_cpu_only() {
            return Err("the CPU was requested".to_owned());
        }
        if runtime.kind() != RuntimeDeviceKind::Cpu {
            return Err(format!("the model runs on {:?}", runtime.kind()));
        }
        Self::shared()
    }

    fn lost(&self) -> bool {
        self.lost.load(Ordering::Relaxed)
    }

    fn status(&self) -> String {
        let name = self.engine.gpu_name().unwrap_or("none");
        if self.lost() {
            format!("fallback(runtime-failure): {name}")
        } else {
            format!("active: {name}")
        }
    }
}

/// `active: <adapter>`, `fallback(runtime-failure): <adapter>` after the
/// device was lost, or `inactive: <reason>`. Opens the GPU if necessary.
pub fn status() -> String {
    match Accelerator::shared() {
        Ok(accelerator) => accelerator.status(),
        Err(reason) => format!("inactive: {reason}"),
    }
}

#[derive(Debug)]
struct Layer {
    kernel: ace::Kernel,
    /// Calls with at least this many rows go to the GPU.
    gpu_from: usize,
}

/// All transformer layers of one model.
#[derive(Debug)]
pub(crate) struct GpuLayers {
    accelerator: Arc<Accelerator>,
    layers: Vec<Layer>,
    kv_heads: usize,
    head_dim: usize,
}

impl GpuLayers {
    /// Compiles the layers, or says why this model does not run here.
    pub fn load(
        accelerator: Arc<Accelerator>,
        gguf: &mut GgufFile,
        shape: &KvShape,
        eps: f32,
        theta: f32,
    ) -> Result<Self, String> {
        if shape.dtype != KvDtype::F16 {
            return Err("RASE_KV_DTYPE=f32 is only supported on the CPU".to_owned());
        }
        let engine = &accelerator.engine;
        let mut layers = Vec::with_capacity(shape.layers);
        for index in 0..shape.layers {
            let program = program(gguf, index, shape, eps, theta)?;
            let kernel = engine.compile(&program).map_err(|e| e.to_string())?;
            let faster = |rows: &usize| kernel.planned_gpu_rows(*rows) > 0;
            let gpu_from = match ROW_STEPS.into_iter().find(faster) {
                Some(rows) => rows,
                None if accelerator.forced && kernel.gpu_error().is_none() => FORCED_ROWS,
                None => usize::MAX,
            };
            // All layers have the same shape, so the first one decides
            // whether compiling the others is worth the time and memory.
            if index == 0 && gpu_from == usize::MAX && !accelerator.forced {
                return Err(match kernel.gpu_error() {
                    Some(error) => error.to_string(),
                    None => "the GPU is not faster than the CPU".to_owned(),
                });
            }
            layers.push(Layer { kernel, gpu_from });
        }
        Ok(Self {
            accelerator,
            layers,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
        })
    }

    pub fn status(&self) -> String {
        let on_gpu = |layer: &&Layer| layer.gpu_from != usize::MAX;
        let from = self.layers.iter().map(|layer| layer.gpu_from).min();
        format!(
            "{}, {} of {} layers, from {} prompt tokens",
            self.accelerator.status(),
            self.layers.iter().filter(on_gpu).count(),
            self.layers.len(),
            from.unwrap_or(usize::MAX),
        )
    }

    /// An empty sequence for every layer.
    pub fn sequences(&self) -> impl Iterator<Item = ace::Sequence> {
        self.layers.iter().map(|layer| layer.kernel.sequence())
    }

    /// Replaces the rows of `hidden` by the output of layer `index`.
    pub fn forward(
        &self,
        index: usize,
        sequence: &mut ace::Sequence,
        hidden: &mut Vec<f32>,
        output: &mut Vec<f32>,
    ) -> ace::Result<()> {
        let Layer { kernel, gpu_from } = &self.layers[index];
        output.resize(hidden.len(), 0.0);
        let rows = hidden.len() / kernel.input_width();
        let mut done = false;
        if rows >= *gpu_from && !self.accelerator.lost() {
            let probe = profiling::probe();
            // An error leaves the sequence as it was, so the CPU can take over.
            let result = kernel.extend_with(ace::Policy::Gpu, sequence, hidden, output);
            #[cfg(test)]
            let result = match self.accelerator.lose_at.get() {
                Some(at) if *at == index => {
                    if result.is_ok() {
                        sequence.truncate(sequence.len() - rows);
                    }
                    Err(ace::Error::DeviceLost("injected".to_owned()))
                }
                _ => result,
            };
            match result {
                Ok(_) => done = true,
                Err(ace::Error::DeviceLost(_)) => {
                    self.accelerator.lost.store(true, Ordering::Relaxed);
                }
                Err(_) => {}
            }
            if done {
                let phases = profiling::phases();
                profiling::commit(&phases.gemm_gpu_ns, probe);
                profiling::count(&phases.gemm_gpu_calls, 1);
            }
        }
        if !done {
            kernel.extend_with(ace::Policy::Cpu, sequence, hidden, output)?;
        }
        std::mem::swap(hidden, output);
        Ok(())
    }

    /// Converts stored keys and values of layer `index`.
    pub fn import(&self, index: usize, store: &KvStore) -> ace::Result<ace::Sequence> {
        let mut sequence = self.layers[index].kernel.sequence();
        let (heads, dim) = (self.kv_heads, self.head_dim);
        // `write_to` passes, per chunk and head, the keys and then the values.
        let mut parts = [Vec::<u16>::new(), Vec::new()];
        let mut at = 0;
        store.write_to(|bytes| {
            let (head, part) = (at / 2 % heads, at % 2);
            let rows = bytes.len() / 2 / dim;
            let target = &mut parts[part];
            target.resize(rows * heads * dim, 0);
            for (row, bits) in bytes.chunks_exact(dim * 2).enumerate() {
                let to = &mut target[(row * heads + head) * dim..][..dim];
                bytemuck::cast_slice_mut(to).copy_from_slice(bits);
            }
            at += 1;
            if at % (2 * heads) == 0 {
                let [keys, values] = &parts;
                sequence.import(&[(keys, values)])?;
            }
            Ok(())
        })?;
        Ok(sequence)
    }
}

/// Passes the keys and values of `sequence` to `sink` in the order of
/// [`KvStore::write_to`].
pub(crate) fn write_to(
    sequence: &ace::Sequence,
    (heads, dim): (usize, usize),
    mut sink: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<()> {
    for first in (0..sequence.len()).step_by(KV_CHUNK) {
        let rows = (sequence.len() - first).min(KV_CHUNK);
        let mut keys = vec![0u16; rows * heads * dim];
        let mut values = keys.clone();
        sequence
            .export(0, first..first + rows, &mut keys, &mut values)
            .map_err(io::Error::other)?;
        let mut part = Vec::with_capacity(rows * dim);
        for head in 0..heads {
            for source in [&keys, &values] {
                part.clear();
                for row in source.chunks_exact(heads * dim) {
                    part.extend_from_slice(&row[head * dim..][..dim]);
                }
                sink(bytemuck::cast_slice(&part))?;
            }
        }
    }
    Ok(())
}

/// One layer: attention and gated feed-forward, each after a norm and added
/// to its input.
fn program(
    gguf: &mut GgufFile,
    layer: usize,
    shape: &KvShape,
    eps: f32,
    theta: f32,
) -> Result<ace::Program, String> {
    let (heads, kv_heads) = (shape.query_heads, shape.kv_heads);
    let mut tensor = |name: &str| {
        let name = format!("blk.{layer}.{name}.weight");
        gguf.tensor(&name, &Device::Cpu).map_err(|e| e.to_string())
    };
    let mut weight = |name: &str| -> Result<ace::Weight, String> {
        let tensor = tensor(name)?;
        let format = match tensor.dtype() {
            GgmlDType::Q4K => ace::Format::Q4K,
            GgmlDType::Q6K => ace::Format::Q6K,
            GgmlDType::F32 => ace::Format::F32,
            other => return Err(format!("{other:?} weights are only supported on the CPU")),
        };
        let &[outputs, inputs] = tensor.shape().dims() else {
            return Err(format!("{name} is not a matrix"));
        };
        let data = tensor.data().map_err(|e| e.to_string())?;
        ace::Weight::new(format, inputs, outputs, &data[..]).map_err(|e| e.to_string())
    };
    let q = weight("attn_q")?;
    let k = weight("attn_k")?;
    let v = weight("attn_v")?;
    let o = weight("attn_output")?;
    let gate = weight("ffn_gate")?;
    let up = weight("ffn_up")?;
    let down = weight("ffn_down")?;
    let stored = kv_heads * shape.head_dim;
    if q.outputs() != heads * shape.head_dim || k.outputs() != stored || v.outputs() != stored {
        return Err("the attention matrices do not match the metadata".to_owned());
    }
    let mut gains = |name: &str| -> Result<Vec<f32>, String> {
        tensor(name)?
            .dequantize(&Device::Cpu)
            .and_then(|gains| gains.to_vec1())
            .map_err(|e| e.to_string())
    };
    let gains = [
        gains("attn_norm")?,
        gains("attn_q_norm")?.repeat(heads),
        gains("attn_k_norm")?.repeat(kv_heads),
        gains("ffn_norm")?,
    ];

    let build = || -> ace::Result<ace::Program> {
        let [attn_norm, q_norm, k_norm, ffn_norm] = gains;
        let mut b = ace::ProgramBuilder::new(q.inputs());
        let norm = |b: &mut ace::ProgramBuilder, x, groups, gains: Vec<f32>| {
            let x = b.grouped_rms_norm(x, groups, eps)?;
            let gains = b.constant(gains);
            b.binary(ace::Binary::Mul, x, gains)
        };
        let input = b.input();
        let x = norm(&mut b, input, 1, attn_norm)?;
        let queries = b.matmul(x, &q)?;
        let keys = b.matmul(x, &k)?;
        let values = b.matmul(x, &v)?;
        let queries = norm(&mut b, queries, heads, q_norm)?;
        let keys = norm(&mut b, keys, kv_heads, k_norm)?;
        let attention = ace::Attention {
            heads,
            kv_heads,
            rotary_base: Some(theta),
        };
        let x = b.attention(queries, keys, values, attention)?;
        let x = b.matmul(x, &o)?;
        let hidden = b.binary(ace::Binary::Add, input, x)?;

        let x = norm(&mut b, hidden, 1, ffn_norm)?;
        let gated = b.matmul(x, &gate)?;
        let gated = b.unary(ace::Unary::Silu, gated)?;
        let x = b.matmul(x, &up)?;
        let x = b.binary(ace::Binary::Mul, gated, x)?;
        let x = b.matmul(x, &down)?;
        let output = b.binary(ace::Binary::Add, hidden, x)?;
        b.finish(output)
    };
    build().map_err(|e| e.to_string())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Runs the layers of ACE on the CPU, so that its path is tested on
    /// machines without a GPU.
    pub fn without_gpu() -> Arc<Accelerator> {
        cpu(ace::Precision::Fast)
    }

    pub fn cpu(precision: ace::Precision) -> Arc<Accelerator> {
        let builder = ace::Engine::builder().precision(precision);
        let engine = builder.cpu_only().cache_dir(None).build();
        Arc::new(Accelerator::new(engine, true))
    }

    /// Opens the real GPU. This test program is its own probe.
    ///
    /// Which prompt lengths use the GPU is measured at every load, so results
    /// from both devices are compared. With integer activations these differ
    /// by about 1%, with exact ones by 1e-5.
    pub fn with_gpu() -> Arc<Accelerator> {
        static OPENED: OnceLock<Arc<Accelerator>> = OnceLock::new();
        OPENED.get_or_init(open_gpu).clone()
    }

    /// The same, not shared with other tests.
    pub fn open_gpu() -> Arc<Accelerator> {
        let program = std::env::current_exe().unwrap().into_os_string();
        let test = ["gpu::tests::probe_child", "--exact", "--nocapture"];
        let mut command = vec![program];
        command.extend(test.map(OsString::from));
        let engine = ace::Engine::builder()
            .probe_command(command)
            .precision(ace::Precision::Exact)
            .cache_dir(None)
            .build();
        assert!(engine.gpu_name().is_some(), "{:?}", engine.probe_reports());
        Arc::new(Accelerator::new(engine, true))
    }

    #[test]
    fn probe_child() {
        // The test harness may have left its own text on this line.
        println!();
        probe_hook();
    }

    #[test]
    fn stored_values_survive_both_conversions() {
        let folder = tempfile::tempdir().unwrap();
        crate::session::tests::write_model(folder.path());
        let mut gguf = GgufFile::open(folder.path().join("tiny.gguf")).unwrap();
        let shape = KvShape {
            layers: 1,
            query_heads: 4,
            kv_heads: 2,
            head_dim: 64,
            dtype: KvDtype::F16,
        };
        let layers = GpuLayers::load(without_gpu(), &mut gguf, &shape, 1e-6, 1e6).unwrap();
        for rows in [0, 1, KV_CHUNK, 2 * KV_CHUNK + 5] {
            let wave = |phase: f32| -> Vec<f32> {
                let elements = 0..rows * 2 * 64;
                elements.map(|i| (i as f32 * 0.37 + phase).sin()).collect()
            };
            let mut store = KvStore::new(KvDtype::F16, 2, 64);
            store.append(&wave(0.0), &wave(1.0), rows);
            let bytes = |write: &dyn Fn(&mut Vec<u8>)| {
                let mut out = Vec::new();
                write(&mut out);
                out
            };
            let sequence = layers.import(0, &store).unwrap();
            assert_eq!(sequence.len(), rows);
            let got = bytes(&|out| {
                write_to(&sequence, (2, 64), |part| {
                    out.extend_from_slice(part);
                    Ok(())
                })
                .unwrap()
            });
            let want = bytes(&|out| {
                store
                    .write_to(|part| {
                        out.extend_from_slice(part);
                        Ok::<_, ()>(())
                    })
                    .unwrap()
            });
            assert!(got == want, "{rows} rows");
        }
    }
}
