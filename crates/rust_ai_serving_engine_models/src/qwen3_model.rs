//! Qwen3 GGUF model: immutable weights shared by any number of sequences.
//!
//! Started as a fork of candle-transformers `quantized_qwen3`. The weights
//! ([`Qwen3Model`]) take `&self` and everything a conversation adds lives in a
//! [`SequenceState`]. The layers run either on candle's kernels with the
//! attention and KV storage of [`crate::kv`], or on [`crate::gpu`].

use std::{
    collections::HashSet,
    io,
    sync::{Arc, PoisonError, RwLock},
};

use candle_core::{
    D, Device, Module, Result, Storage, Tensor,
    quantized::{GgmlDType, QMatMul, QTensor},
};
use candle_transformers::{quantized_nn::RmsNorm, utils::repeat_kv};
use rust_adaptive_compute_engine as ace;

use crate::{
    cpu_ops::silu_mul,
    gguf::GgufFile,
    gpu::{self, Accelerator, GpuLayers},
    kv::{KvDtype, KvStore},
    profiling,
};

/// Rows from which matrices without a packed kernel are dequantized once and
/// multiplied as f32. Measured crossover for Q3_K and Q5_K on AVX512: the
/// quantized kernel is 2x faster at 64 rows and 0.7x at 512.
const DEQUANT_MIN_SEQ: usize = 256;

/// Whether candle multiplies this type with a packed multi-row kernel. Those
/// beat the dequantize + f32 GEMM path at every length measured (1.4x to 6x).
fn has_packed_kernel(dtype: GgmlDType) -> bool {
    use GgmlDType as D;
    if cfg!(target_arch = "x86_64") {
        matches!(dtype, D::Q4K | D::Q6K | D::Q8_0)
    } else if cfg!(target_arch = "aarch64") {
        matches!(dtype, D::Q4_0 | D::Q4K | D::Q5K | D::Q6K | D::Q8_0)
    } else {
        false
    }
}

/// Quantized linear that picks its kernel by weight type and row count.
#[derive(Debug, Clone)]
struct HybridQMatMul {
    quantized: QMatMul,
    weight: Arc<QTensor>,
}

impl HybridQMatMul {
    fn new(weight: Arc<QTensor>) -> Result<Self> {
        Ok(Self {
            quantized: QMatMul::from_arc(weight.clone())?,
            weight,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let phases = profiling::phases();
        let seq = x.dim(D::Minus2)?;
        if seq == 1 {
            let probe = profiling::probe();
            let out = self.quantized.forward(x);
            profiling::commit(&phases.decode_matvec_ns, probe);
            return out;
        }
        if x.device().is_cpu() && seq >= DEQUANT_MIN_SEQ && !has_packed_kernel(self.weight.dtype())
        {
            let probe = profiling::probe();
            let w = self.weight.dequantize(x.device())?; // [out, in] f32
            profiling::commit(&phases.gemm_dequant_ns, probe);
            let probe = profiling::probe();
            let (b, l, hidden) = x.dims3()?;
            let out = x
                .reshape((b * l, hidden))?
                .matmul(&w.t()?)?
                .reshape((b, l, ()));
            profiling::commit(&phases.gemm_matmul_ns, probe);
            return out;
        }
        let probe = profiling::probe();
        let out = self.quantized.forward(x);
        profiling::commit(&phases.gemm_matmul_ns, probe);
        out
    }
}

#[derive(Debug)]
struct MlpWeights {
    gate_proj: HybridQMatMul,
    up_proj: HybridQMatMul,
    down_proj: HybridQMatMul,
}

impl MlpWeights {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        let gated = if x.device().is_cpu() {
            let gated = with_f32(&gate, |gate| with_f32(&up, |up| silu_mul(gate, up)))??;
            Tensor::from_vec(gated, gate.shape(), x.device())?
        } else {
            (gate.silu()? * up)?
        };
        self.down_proj.forward(&gated)
    }
}

/// Rows of the sin/cos table built up front. Longer prompts grow the table
/// on demand, so a 262,144-token context does not cost table memory at load.
const ROPE_INITIAL_POSITIONS: usize = 4096;

#[derive(Debug)]
struct RopeTable {
    len: usize,
    cos: Tensor,
    sin: Tensor,
}

/// Rotary position embedding with angles computed in f64.
///
/// The upstream implementation casts positions and inverse frequencies to
/// the checkpoint dtype (F16 when `general.dtype` is absent, which is the
/// case for common Qwen3 GGUF files) before multiplying. Half precision
/// cannot hold the angle: phase errors reach 0.18 rad by position 1,024 and
/// above 1 rad past 2,048, and positions from 65,520 on overflow to infinity
/// and turn the whole row into NaN. Angles are therefore computed in f64 and
/// only the final sin/cos values are stored as f32, matching the reference
/// implementation, which never drops below f32 for this step.
#[derive(Debug)]
struct RotaryEmbedding {
    inv_freq: Vec<f64>,
    max_seq_len: usize,
    device: Device,
    table: RwLock<RopeTable>,
}

impl RotaryEmbedding {
    fn new(
        head_dim: usize,
        max_position_embeddings: usize,
        rope_theta: f64,
        dev: &Device,
    ) -> Result<Self> {
        let inv_freq: Vec<f64> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f64 / rope_theta.powf(i as f64 / head_dim as f64))
            .collect();
        let initial = ROPE_INITIAL_POSITIONS.min(max_position_embeddings).max(1);
        let table = Self::build_table(&inv_freq, initial, dev)?;
        Ok(Self {
            inv_freq,
            max_seq_len: max_position_embeddings,
            device: dev.clone(),
            table: RwLock::new(table),
        })
    }

    fn build_table(inv_freq: &[f64], len: usize, dev: &Device) -> Result<RopeTable> {
        let half_d = inv_freq.len();
        let mut cos = Vec::with_capacity(len * half_d);
        let mut sin = Vec::with_capacity(len * half_d);
        for position in 0..len {
            for freq in inv_freq {
                let angle = position as f64 * freq;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        Ok(RopeTable {
            len,
            cos: Tensor::from_vec(cos, (len, half_d), dev)?,
            sin: Tensor::from_vec(sin, (len, half_d), dev)?,
        })
    }

    /// Returns the f32 `(cos, sin)` rows for `seq_len` positions starting at
    /// `offset`, growing the table when the request reaches past it.
    fn rows(&self, offset: usize, seq_len: usize) -> Result<(Tensor, Tensor)> {
        let needed = offset + seq_len;
        if needed > self.max_seq_len {
            candle_core::bail!(
                "position {needed} is past the model context of {} tokens",
                self.max_seq_len
            );
        }
        {
            let table = self.table.read().unwrap_or_else(PoisonError::into_inner);
            if needed <= table.len {
                return Ok((
                    table.cos.narrow(0, offset, seq_len)?,
                    table.sin.narrow(0, offset, seq_len)?,
                ));
            }
        }
        let mut table = self.table.write().unwrap_or_else(PoisonError::into_inner);
        if needed > table.len {
            let len = needed.next_power_of_two().min(self.max_seq_len);
            *table = Self::build_table(&self.inv_freq, len, &self.device)?;
        }
        Ok((
            table.cos.narrow(0, offset, seq_len)?,
            table.sin.narrow(0, offset, seq_len)?,
        ))
    }

    fn apply(&self, q: &Tensor, k: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        let (_, _, seq_len, _) = q.dims4()?;
        let (cos, sin) = self.rows(offset, seq_len)?;
        let cos = cos.to_dtype(q.dtype())?;
        let sin = sin.to_dtype(q.dtype())?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }
}

/// Keys and values of one layer.
#[derive(Clone, Debug)]
enum LayerKv {
    /// CPU: chunked host storage read by the attention kernel.
    Host(KvStore),
    /// Host storage of [`crate::gpu`], which keeps a copy on the GPU.
    Mirrored(ace::Sequence),
    /// Other devices: `(keys, values)` shaped `(1, heads, len, dim)`.
    Device(Option<(Tensor, Tensor)>),
}

impl LayerKv {
    fn truncate(&mut self, len: usize) -> Result<()> {
        match self {
            Self::Host(store) => store.truncate(len),
            Self::Mirrored(sequence) => sequence.truncate(len),
            Self::Device(kv) => {
                *kv = match kv.take() {
                    Some((k, v)) if len > 0 => Some((k.narrow(2, 0, len)?, v.narrow(2, 0, len)?)),
                    _ => None,
                };
            }
        }
        Ok(())
    }
}

/// Everything one conversation adds to the shared weights: the tokens
/// evaluated so far and their keys and values.
///
/// Cloning is cheap (storage is shared until written), which is how a second
/// conversation continues from a common prefix.
#[derive(Clone, Debug)]
pub struct SequenceState {
    tokens: Vec<u32>,
    layers: Vec<LayerKv>,
}

impl SequenceState {
    /// Tokens whose keys and values are stored, in order.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Length of the prefix shared with `prompt`.
    pub fn common_prefix(&self, prompt: &[u32]) -> usize {
        common_prefix(&self.tokens, prompt)
    }

    /// Keeps the first `len` tokens.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len < self.tokens.len() {
            for layer in &mut self.layers {
                layer.truncate(len)?;
            }
            self.tokens.truncate(len);
        }
        Ok(())
    }

    /// Host memory in use, counting storage shared through `seen` once.
    pub fn unique_bytes(&self, seen: &mut HashSet<usize>) -> usize {
        self.layers
            .iter()
            .map(|layer| match layer {
                LayerKv::Host(store) => store.unique_bytes(seen),
                LayerKv::Mirrored(sequence) => sequence.unique_bytes(seen),
                LayerKv::Device(_) => 0,
            })
            .sum()
    }

    /// Frees the GPU copy of keys and values that are also in host memory.
    /// The next prompt evaluated on the GPU uploads them again.
    pub fn release_gpu_copy(&mut self) {
        for layer in &mut self.layers {
            if let LayerKv::Mirrored(sequence) = layer {
                sequence.release_gpu_copy();
            }
        }
    }

    /// Whether keys and values can be written out.
    pub(crate) fn is_in_host_memory(&self) -> bool {
        let on_device = |layer: &LayerKv| matches!(layer, LayerKv::Device(_));
        !self.layers.iter().any(on_device)
    }

    /// Passes all keys and values to `sink`, layer by layer in the order of
    /// [`KvStore::write_to`], whichever path evaluated them.
    pub(crate) fn write_to(
        &self,
        shape: &KvShape,
        mut sink: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        for layer in &self.layers {
            match layer {
                LayerKv::Host(store) => store.write_to(&mut sink)?,
                LayerKv::Mirrored(sequence) => {
                    gpu::write_to(sequence, (shape.kv_heads, shape.head_dim), &mut sink)?;
                }
                LayerKv::Device(_) => return Err(io::Error::other("not in host memory")),
            }
        }
        Ok(())
    }

    pub(crate) fn from_host_layers(tokens: Vec<u32>, layers: Vec<KvStore>) -> Self {
        Self {
            tokens,
            layers: layers.into_iter().map(LayerKv::Host).collect(),
        }
    }
}

pub(crate) fn common_prefix(left: &[u32], right: &[u32]) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

/// Runs `f` on the f32 data of a contiguous CPU tensor.
fn with_f32<T>(tensor: &Tensor, f: impl FnOnce(&[f32]) -> T) -> Result<T> {
    let tensor = tensor.contiguous()?;
    let (guard, layout) = tensor.storage_and_layout();
    let Storage::Cpu(cpu) = &*guard else {
        candle_core::bail!("expected a CPU tensor")
    };
    let start = layout.start_offset();
    Ok(f(
        &cpu.as_slice::<f32>()?[start..start + tensor.elem_count()]
    ))
}

#[derive(Debug)]
struct AttentionWeights {
    q_proj: HybridQMatMul,
    k_proj: HybridQMatMul,
    v_proj: HybridQMatMul,
    o_proj: HybridQMatMul,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
}

impl AttentionWeights {
    fn forward(
        &self,
        shape: &KvShape,
        rotary: &RotaryEmbedding,
        x: &Tensor,
        mask: Option<&Tensor>,
        offset: usize,
        kv: &mut LayerKv,
    ) -> Result<Tensor> {
        let (_, l, _) = x.dims3()?;
        let (heads, kv_heads, dim) = (shape.query_heads, shape.kv_heads, shape.head_dim);
        let split = |t: Tensor, heads: usize| t.reshape((1, l, heads, dim))?.transpose(1, 2);

        let q = split(self.q_proj.forward(x)?, heads)?;
        let k = split(self.k_proj.forward(x)?, kv_heads)?;
        let v = split(self.v_proj.forward(x)?, kv_heads)?;
        let q = self.q_norm.forward(&q.contiguous()?)?;
        let k = self.k_norm.forward(&k.contiguous()?)?;
        let (q, k) = rotary.apply(&q, &k, offset)?;

        let context = match kv {
            LayerKv::Host(store) => {
                let probe = profiling::probe();
                with_f32(&k, |k| with_f32(&v, |v| store.append(k, v, l)))??;
                let context = with_f32(&q, |q| store.attend(q, heads, l))?;
                let phases = profiling::phases();
                let counter = if l == 1 {
                    &phases.decode_attn_ns
                } else {
                    &phases.attn_blocked_ns
                };
                profiling::commit(counter, probe);
                Tensor::from_vec(context, (1, l, heads * dim), x.device())?
            }
            LayerKv::Mirrored(_) => candle_core::bail!("the sequence belongs to another model"),
            LayerKv::Device(stored) => {
                let (k, v) = match stored.take() {
                    Some((old_k, old_v)) => (
                        Tensor::cat(&[&old_k, &k], 2)?,
                        Tensor::cat(&[&old_v, &v], 2)?,
                    ),
                    None => (k, v),
                };
                *stored = Some((k.clone(), v.clone()));
                let k = repeat_kv(k, heads / kv_heads)?.contiguous()?;
                let v = repeat_kv(v, heads / kv_heads)?.contiguous()?;
                let mut scores = (q.contiguous()?.matmul(&k.transpose(2, 3)?.contiguous()?)?
                    * (1.0 / (dim as f64).sqrt()))?;
                if let Some(mask) = mask {
                    scores = scores.broadcast_add(&mask.to_dtype(scores.dtype())?)?;
                }
                candle_nn::ops::softmax_last_dim(&scores)?
                    .matmul(&v)?
                    .transpose(1, 2)?
                    .reshape((1, l, heads * dim))?
            }
        };
        self.o_proj.forward(&context)
    }
}

#[derive(Debug)]
struct LayerWeights {
    self_attn: AttentionWeights,
    mlp: MlpWeights,
    ln1: RmsNorm,
    ln2: RmsNorm,
}

impl LayerWeights {
    fn load(gguf: &mut GgufFile, device: &Device, layer: usize, eps: f64) -> Result<Self> {
        let linear = |gguf: &mut GgufFile, name: &str| {
            let weight = gguf.tensor(&format!("blk.{layer}.{name}.weight"), device)?;
            HybridQMatMul::new(Arc::new(weight))
        };
        let self_attn = AttentionWeights {
            q_proj: linear(gguf, "attn_q")?,
            k_proj: linear(gguf, "attn_k")?,
            v_proj: linear(gguf, "attn_v")?,
            o_proj: linear(gguf, "attn_output")?,
            q_norm: rms_norm(
                gguf,
                device,
                &format!("blk.{layer}.attn_q_norm.weight"),
                eps,
            )?,
            k_norm: rms_norm(
                gguf,
                device,
                &format!("blk.{layer}.attn_k_norm.weight"),
                eps,
            )?,
        };
        let mlp = MlpWeights {
            gate_proj: linear(gguf, "ffn_gate")?,
            up_proj: linear(gguf, "ffn_up")?,
            down_proj: linear(gguf, "ffn_down")?,
        };
        Ok(Self {
            self_attn,
            mlp,
            ln1: rms_norm(gguf, device, &format!("blk.{layer}.attn_norm.weight"), eps)?,
            ln2: rms_norm(gguf, device, &format!("blk.{layer}.ffn_norm.weight"), eps)?,
        })
    }
}

fn rms_norm(gguf: &mut GgufFile, device: &Device, name: &str, eps: f64) -> Result<RmsNorm> {
    RmsNorm::from_qtensor(gguf.tensor(name, device)?, eps)
}

/// Shape of the keys and values a model stores per sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvShape {
    pub layers: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub dtype: KvDtype,
}

#[derive(Debug)]
enum Layers {
    Candle(Vec<LayerWeights>),
    Gpu(GpuLayers),
}

/// Loaded Qwen3 weights. Immutable, so one instance serves every sequence.
#[derive(Debug)]
pub struct Qwen3Model {
    /// Looked up in quantized form; shared with `lm_head` for tied models.
    embeddings: Arc<QTensor>,
    layers: Layers,
    /// Why the layers do not use a GPU.
    no_gpu: String,
    norm: RmsNorm,
    lm_head: HybridQMatMul,
    rotary: RotaryEmbedding,
    shape: KvShape,
    device: Device,
    context_length: usize,
}

impl Qwen3Model {
    /// Loads a model whose layers run on `device` alone.
    pub fn load(gguf: &mut GgufFile, device: &Device, kv_dtype: KvDtype) -> Result<Self> {
        let accelerator = Err("not requested".to_owned());
        Self::load_with(gguf, device, kv_dtype, accelerator)
    }

    /// Loads a model whose layers use `accelerator` if they can. An error is
    /// the reason for having none; see [`gpu_status`](Self::gpu_status).
    pub fn load_with(
        gguf: &mut GgufFile,
        device: &Device,
        kv_dtype: KvDtype,
        accelerator: std::result::Result<Arc<Accelerator>, String>,
    ) -> Result<Self> {
        let metadata = |gguf: &GgufFile, key: &str| match gguf.content.metadata.get(key) {
            None => candle_core::bail!("cannot find {key} in metadata"),
            Some(value) => Ok(value.clone()),
        };
        let integer = |gguf: &GgufFile, key: &str| -> Result<usize> {
            Ok(metadata(gguf, key)?.to_u32()? as usize)
        };
        let shape = KvShape {
            layers: integer(gguf, "qwen3.block_count")?,
            query_heads: integer(gguf, "qwen3.attention.head_count")?,
            kv_heads: integer(gguf, "qwen3.attention.head_count_kv")?,
            head_dim: integer(gguf, "qwen3.attention.key_length")?,
            dtype: kv_dtype,
        };
        if shape.kv_heads == 0 || !shape.query_heads.is_multiple_of(shape.kv_heads) {
            candle_core::bail!(
                "{} query heads cannot share {} KV heads",
                shape.query_heads,
                shape.kv_heads
            )
        }
        let context_length = integer(gguf, "qwen3.context_length")?;
        let eps = metadata(gguf, "qwen3.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let theta = metadata(gguf, "qwen3.rope.freq_base")?.to_f32()? as f64;

        let embeddings = Arc::new(gguf.tensor("token_embd.weight", device)?);
        let accelerated = accelerator.and_then(|accelerator| {
            GpuLayers::load(accelerator, gguf, &shape, eps as f32, theta as f32)
        });
        let (layers, no_gpu) = match accelerated {
            Ok(layers) => (Layers::Gpu(layers), String::new()),
            Err(reason) => {
                let layers = (0..shape.layers)
                    .map(|layer| LayerWeights::load(gguf, device, layer, eps))
                    .collect::<Result<Vec<_>>>()?;
                (Layers::Candle(layers), reason)
            }
        };
        let norm = rms_norm(gguf, device, "output_norm.weight", eps)?;
        // Output projection, falling back to tied embeddings.
        let lm_head = if gguf.content.tensor_infos.contains_key("output.weight") {
            Arc::new(gguf.tensor("output.weight", device)?)
        } else {
            embeddings.clone()
        };
        Ok(Self {
            embeddings,
            layers,
            no_gpu,
            norm,
            lm_head: HybridQMatMul::new(lm_head)?,
            rotary: RotaryEmbedding::new(shape.head_dim, context_length, theta, device)?,
            shape,
            device: device.clone(),
            context_length,
        })
    }

    /// Context length declared by the checkpoint (`qwen3.context_length`).
    pub fn context_length(&self) -> usize {
        self.context_length
    }

    pub fn kv_shape(&self) -> KvShape {
        self.shape
    }

    /// Whether prompts are evaluated on a GPU next to the CPU, and if not,
    /// why. Starts with the words of [`gpu::status`].
    pub fn gpu_status(&self) -> String {
        match &self.layers {
            Layers::Gpu(layers) => layers.status(),
            Layers::Candle(_) => format!("inactive: {}", self.no_gpu),
        }
    }

    /// An empty sequence for this model.
    pub fn new_state(&self) -> SequenceState {
        let layers = match &self.layers {
            Layers::Gpu(layers) => layers.sequences().map(LayerKv::Mirrored).collect(),
            Layers::Candle(layers) if self.device.is_cpu() => {
                let KvShape {
                    kv_heads,
                    head_dim,
                    dtype,
                    ..
                } = self.shape;
                vec![LayerKv::Host(KvStore::new(dtype, kv_heads, head_dim)); layers.len()]
            }
            Layers::Candle(layers) => vec![LayerKv::Device(None); layers.len()],
        };
        SequenceState {
            tokens: Vec::new(),
            layers,
        }
    }

    /// Makes a state read from disk usable by this model.
    pub(crate) fn adopt(&self, mut state: SequenceState) -> Result<SequenceState> {
        if let Layers::Gpu(layers) = &self.layers {
            for (index, layer) in state.layers.iter_mut().enumerate() {
                if let LayerKv::Host(store) = layer {
                    let sequence = layers.import(index, store);
                    *layer = LayerKv::Mirrored(sequence.map_err(candle_core::Error::wrap)?);
                }
            }
        }
        Ok(state)
    }

    /// Evaluates `tokens` after what `state` already holds. Returns the
    /// logits of the last token when `want_logits` is set.
    ///
    /// On error the state is emptied, since layers may disagree on length.
    pub fn forward(
        &self,
        state: &mut SequenceState,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let result = self.forward_inner(state, tokens, want_logits);
        if result.is_err() {
            *state = self.new_state();
        }
        result
    }

    fn forward_inner(
        &self,
        state: &mut SequenceState,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let probe = profiling::probe();
        let (offset, l) = (state.tokens.len(), tokens.len());
        if l == 0 {
            candle_core::bail!("at least one token is required")
        }
        let ids = Tensor::from_slice(tokens, (1, l), &self.device)?;
        let h = self.embeddings.embedding(&ids)?;
        // The hidden state of the last token, `(1, 1, width)`.
        let last = match &self.layers {
            Layers::Candle(layers) => self.run_candle(layers, state, h, offset)?,
            Layers::Gpu(layers) => {
                let mut hidden = h.flatten_all()?.to_vec1::<f32>()?;
                let mut output = Vec::new();
                for (index, kv) in state.layers.iter_mut().enumerate() {
                    let LayerKv::Mirrored(sequence) = kv else {
                        candle_core::bail!("the sequence belongs to another model")
                    };
                    layers
                        .forward(index, sequence, &mut hidden, &mut output)
                        .map_err(candle_core::Error::wrap)?;
                }
                let width = hidden.len() / l;
                Tensor::from_slice(&hidden[(l - 1) * width..], (1, 1, width), &self.device)?
            }
        };
        state.tokens.extend_from_slice(tokens);

        let logits = if want_logits {
            Some(
                self.lm_head
                    .forward(&self.norm.forward(&last)?)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            )
        } else {
            None
        };
        let phases = profiling::phases();
        if l == 1 {
            profiling::commit(&phases.decode_forward_ns, probe);
            profiling::count(&phases.decode_steps, 1);
        } else {
            profiling::commit(&phases.prefill_forward_ns, probe);
            profiling::count(&phases.prefill_calls, 1);
            profiling::count(&phases.prefill_tokens, l as u64);
        }
        Ok(logits)
    }

    /// Runs the layers on candle's kernels.
    fn run_candle(
        &self,
        layers: &[LayerWeights],
        state: &mut SequenceState,
        mut h: Tensor,
        offset: usize,
    ) -> Result<Tensor> {
        let l = h.dim(1)?;
        // The CPU kernel applies causality itself.
        let mask = if l == 1 || self.device.is_cpu() {
            None
        } else {
            Some(candle_transformers::utils::build_additive_causal_mask(
                l,
                offset,
                None,
                &self.device,
                candle_core::DType::F32,
            )?)
        };
        for (layer, kv) in layers.iter().zip(&mut state.layers) {
            let attended = layer.self_attn.forward(
                &self.shape,
                &self.rotary,
                &layer.ln1.forward(&h)?,
                mask.as_ref(),
                offset,
                kv,
            )?;
            h = (h + attended)?;
            let fed = layer.mlp.forward(&layer.ln2.forward(&h)?)?;
            h = (h + fed)?;
        }
        h.narrow(1, l - 1, 1)?.contiguous()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RoPE rows must match an f64 reference at positions where half
    /// precision breaks down, and stay finite past the f16 overflow point.
    #[test]
    fn rope_table_is_exact_at_long_positions() {
        let (head_dim, theta) = (128usize, 5_000_000f64);
        let rope = RotaryEmbedding::new(head_dim, 262_144, theta, &Device::Cpu).unwrap();
        for position in [
            0usize, 1, 1_024, 2_049, 4_095, 65_519, 65_520, 70_000, 262_143,
        ] {
            let (cos, sin) = rope.rows(position, 1).unwrap();
            let cos = cos.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let sin = sin.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (index, (c, s)) in cos.iter().zip(&sin).enumerate() {
                let angle = position as f64 / theta.powf((2 * index) as f64 / head_dim as f64);
                assert!(c.is_finite() && s.is_finite(), "non-finite at {position}");
                assert!((*c as f64 - angle.cos()).abs() < 1e-6, "cos at {position}");
                assert!((*s as f64 - angle.sin()).abs() < 1e-6, "sin at {position}");
            }
        }
    }

    #[test]
    fn rope_rejects_positions_past_the_context() {
        let rope = RotaryEmbedding::new(8, 16, 10_000.0, &Device::Cpu).unwrap();
        assert!(rope.rows(15, 1).is_ok());
        assert!(rope.rows(15, 2).is_err());
    }
}
