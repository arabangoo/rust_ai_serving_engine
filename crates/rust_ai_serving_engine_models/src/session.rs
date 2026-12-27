//! Loaded-model sessions and the process-wide session cache.
//!
//! Loading a GGUF checkpoint costs seconds and hashing its weights costs
//! seconds more, so neither may happen once per request. A session shares one
//! copy of the weights between all requests and keeps the state of recent
//! conversations, so a prompt that continues one of them (or starts with the
//! same system prompt or document) only evaluates what is new.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::PathBuf,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    time::Duration,
};

use rust_ai_serving_engine_core::{
    DevicePreference, EngineError, GenerationConfig, ModelFormat, ModelManifest, ModelRegistry,
    Result, RuntimeDevice, TokenDecoder,
};

use crate::{
    ChatTemplate, GenerationOutput, GgufTemplate, LocalTokenizer,
    generate::generate_text,
    gguf::GgufFile,
    gguf_eos_token,
    gpu::Accelerator,
    is_qwen3,
    kv::KvDtype,
    load_gguf_decoder,
    qwen3_gguf::{Qwen3GgufDecoder, candle_error},
    qwen3_model::{Qwen3Model, SequenceState},
    snapshot::{SnapshotInfo, SnapshotStore},
};

/// A snapshot is read from disk only when it saves at least this many tokens
/// over what is already in memory.
const SNAPSHOT_MIN_GAIN: usize = 32;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Memory and concurrency limits of a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionOptions {
    /// Storage type of keys and values (`RASE_KV_DTYPE`, default f16).
    pub kv_dtype: KvDtype,
    /// Generations running at once (`RASE_PARALLEL`, default 1). CPU decoding
    /// is bound by memory bandwidth, so more rarely raises total throughput.
    pub parallel: usize,
    /// Reuse evaluated prompt prefixes (`RASE_PROMPT_CACHE=0` turns it off).
    pub prompt_cache: bool,
    /// Idle conversations kept in memory (`RASE_KV_SEQUENCES`, default 4).
    pub idle_sequences: usize,
    /// Memory for idle conversations in MiB (`RASE_KV_BUDGET_MB`, default
    /// 1024). The most recent one is always kept.
    pub idle_budget_mb: usize,
}

impl SessionOptions {
    pub fn from_env() -> Self {
        let number = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(default)
        };
        Self {
            kv_dtype: KvDtype::from_env(),
            parallel: number("RASE_PARALLEL", 1).max(1),
            prompt_cache: number("RASE_PROMPT_CACHE", 1) != 0,
            idle_sequences: number("RASE_KV_SEQUENCES", 4).max(1),
            idle_budget_mb: number("RASE_KV_BUDGET_MB", 1024),
        }
    }
}

/// Admits a fixed number of generations, in arrival order.
struct Gate {
    limit: usize,
    state: Mutex<GateState>,
    changed: Condvar,
}

#[derive(Default)]
struct GateState {
    running: usize,
    waiting: VecDeque<u64>,
    next_ticket: u64,
}

struct Permit<'a>(&'a Gate);

impl Gate {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            state: Mutex::default(),
            changed: Condvar::new(),
        }
    }

    /// Waits for a turn; None when `cancelled` returned true first.
    fn enter(&self, cancelled: &mut dyn FnMut() -> bool) -> Option<Permit<'_>> {
        let mut state = lock(&self.state);
        let ticket = state.next_ticket;
        state.next_ticket += 1;
        state.waiting.push_back(ticket);
        loop {
            if state.running < self.limit && state.waiting.front() == Some(&ticket) {
                state.waiting.pop_front();
                state.running += 1;
                // The next in line may fit as well.
                self.changed.notify_all();
                return Some(Permit(self));
            }
            state = self
                .changed
                .wait_timeout(state, Duration::from_millis(50))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
            if cancelled() {
                state.waiting.retain(|&waiting| waiting != ticket);
                self.changed.notify_all();
                return None;
            }
        }
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        lock(&self.0.state).running -= 1;
        self.0.changed.notify_all();
    }
}

/// Weights shared by all sequences, plus the idle sequences to continue from.
struct SharedModel {
    model: Arc<Qwen3Model>,
    /// Most recently used first.
    idle: Mutex<VecDeque<SequenceState>>,
    snapshots: Option<SnapshotStore>,
}

impl SharedModel {
    /// Picks the state to evaluate `prompt` on.
    fn check_out(&self, prompt: &[u32], options: &SessionOptions) -> SequenceState {
        if !options.prompt_cache {
            return self.model.new_state();
        }
        let mut idle = lock(&self.idle);
        let best = idle
            .iter()
            .enumerate()
            .map(|(index, state)| (state.common_prefix(prompt), index))
            // On equal prefixes the most recent (lowest index) wins.
            .max_by_key(|&(shared, index)| (shared, std::cmp::Reverse(index)));
        let shared = best.map_or(0, |(shared, _)| shared);
        if let Some(snapshots) = &self.snapshots
            && let Some(state) = snapshots.best_match(prompt, shared + SNAPSHOT_MIN_GAIN)
            && let Ok(state) = self.model.adopt(state)
        {
            return state;
        }
        match best {
            Some((shared, index)) if shared > 0 => {
                if shared * 2 >= idle[index].tokens().len() {
                    // Mostly the same conversation: continue it in place.
                    idle.remove(index).expect("index comes from this queue")
                } else {
                    // Only a shared beginning: branch off and leave the other
                    // conversation intact. Storage is shared until written.
                    let mut fork = idle[index].clone();
                    match fork.truncate(shared) {
                        Ok(()) => fork,
                        Err(_) => self.model.new_state(),
                    }
                }
            }
            _ => self.model.new_state(),
        }
    }

    fn check_in(&self, state: SequenceState, options: &SessionOptions) {
        if !options.prompt_cache || state.tokens().is_empty() {
            return;
        }
        let mut idle = lock(&self.idle);
        idle.push_front(state);
        let budget = options.idle_budget_mb.saturating_mul(1 << 20);
        let mut seen = HashSet::new();
        let mut bytes = 0;
        let mut kept = 0;
        for state in idle.iter().take(options.idle_sequences) {
            bytes += state.unique_bytes(&mut seen);
            if kept > 0 && bytes > budget {
                break;
            }
            kept += 1;
        }
        idle.truncate(kept);
        // Only the conversation most likely to continue keeps its GPU copy.
        for state in idle.iter_mut().skip(1) {
            state.release_gpu_copy();
        }
    }
}

enum SessionModel {
    Shared(SharedModel),
    /// Decoders that own their weights and cache: one sequence at a time.
    Exclusive(Mutex<Box<dyn TokenDecoder>>),
}

/// One loaded model with everything needed to serve requests. All methods
/// take `&self`; share it between threads with an `Arc`.
pub struct ModelSession {
    model: SessionModel,
    gate: Gate,
    options: SessionOptions,
    context_length: Option<usize>,
    pub tokenizer: LocalTokenizer,
    pub eos_token: Option<u32>,
    pub chat_template: Option<ChatTemplate>,
}

impl ModelSession {
    /// Loads the decoder and tokenizer bundle described by a manifest.
    pub fn load(manifest: &ModelManifest, runtime: &RuntimeDevice) -> Result<Self> {
        Self::load_with(manifest, runtime, SessionOptions::from_env(), None)
    }

    /// Like [`load`](Self::load) with explicit limits and, when given, a
    /// folder for prompt snapshots.
    pub fn load_with(
        manifest: &ModelManifest,
        runtime: &RuntimeDevice,
        options: SessionOptions,
        snapshot_folder: Option<PathBuf>,
    ) -> Result<Self> {
        let accelerator = || Accelerator::for_runtime(runtime);
        Self::load_on(manifest, runtime, options, snapshot_folder, accelerator)
    }

    /// `accelerator` is only asked for by models that can use one, because
    /// opening a GPU can take seconds.
    fn load_on(
        manifest: &ModelManifest,
        runtime: &RuntimeDevice,
        options: SessionOptions,
        snapshot_folder: Option<PathBuf>,
        accelerator: impl FnOnce() -> std::result::Result<Arc<Accelerator>, String>,
    ) -> Result<Self> {
        if !matches!(manifest.format, ModelFormat::Gguf) {
            return Err(EngineError::UnsupportedFormat(
                "only GGUF model bundles are currently executable".to_owned(),
            ));
        }
        let architecture = manifest.architecture.as_deref().ok_or_else(|| {
            EngineError::UnsupportedArchitecture(
                "the registered model has no architecture metadata".to_owned(),
            )
        })?;
        let tokenizer_path = manifest.tokenizer.as_deref().ok_or_else(|| {
            EngineError::ModelFileNotFound(
                "tokenizer.json is not attached; attach it before generating".to_owned(),
            )
        })?;
        let tokenizer = LocalTokenizer::from_file(tokenizer_path)?;
        let mut gguf = GgufFile::open(&manifest.weights).map_err(candle_error)?;
        let chat_template = manifest
            .chat_template
            .as_deref()
            .and_then(ChatTemplate::from_name)
            .or_else(|| {
                let source = gguf.chat_template()?;
                let bos = gguf.bos_text().unwrap_or_default();
                let eos = gguf.eos_text().unwrap_or_default();
                GgufTemplate::new(source, bos, eos).map(ChatTemplate::Gguf)
            })
            .or_else(|| ChatTemplate::for_architecture(architecture));

        let (model, eos_token, context_length) = if is_qwen3(architecture) {
            crate::threading::apply_decode_thread_default();
            let model =
                Qwen3Model::load_with(&mut gguf, runtime.device(), options.kv_dtype, accelerator())
                    .map_err(candle_error)?;
            let context_length = Some(model.context_length());
            let snapshots = snapshot_folder.map(|folder| {
                SnapshotStore::new(folder, manifest.sha256.clone(), model.kv_shape())
            });
            let shared = SharedModel {
                model: Arc::new(model),
                idle: Mutex::default(),
                snapshots,
            };
            let eos_token = gguf_eos_token(&gguf.content);
            (SessionModel::Shared(shared), eos_token, context_length)
        } else {
            drop(gguf);
            let decoder = load_gguf_decoder(architecture, &manifest.weights, runtime)?;
            let (eos_token, context_length) = (decoder.eos_token(), decoder.context_length());
            let model = SessionModel::Exclusive(Mutex::new(decoder));
            (model, eos_token, context_length)
        };
        Ok(Self {
            model,
            gate: Gate::new(options.parallel),
            options,
            context_length,
            tokenizer,
            eos_token,
            chat_template,
        })
    }

    /// Positions the model can address, when the file declares it.
    pub fn context_length(&self) -> Option<usize> {
        self.context_length
    }

    /// Whether this model evaluates prompts on a GPU: `active: ...`,
    /// `fallback(runtime-failure): ...` or `inactive: <reason>`.
    pub fn gpu_status(&self) -> String {
        match &self.model {
            SessionModel::Shared(shared) => shared.model.gpu_status(),
            SessionModel::Exclusive(_) => "inactive: only Qwen3 models use it".to_owned(),
        }
    }

    /// Renders chat messages and tokenizes the result.
    pub fn chat_prompt(&self, messages: &[crate::ChatMessage]) -> Result<Vec<u32>> {
        let prompt = self.template()?.render(messages)?;
        // The template spells out every special token itself.
        self.tokenizer.encode(&prompt, false)
    }

    /// Tokens every conversation starting with `messages` begins with.
    pub fn chat_prefix(&self, messages: &[crate::ChatMessage]) -> Result<Vec<u32>> {
        let prefix = self.template()?.render_prefix(messages)?;
        self.tokenizer.encode(&prefix, false)
    }

    fn template(&self) -> Result<&ChatTemplate> {
        self.chat_template.as_ref().ok_or_else(|| {
            EngineError::InvalidGenerationConfig(
                "no chat template is known for this model; \
                 set chat_template in its manifest (chatml, llama3, or mistral)"
                    .to_owned(),
            )
        })
    }

    /// Runs `work` on a decoder prepared for `prompt`, waiting for a free slot
    /// first. None when cancelled while waiting.
    ///
    /// What the decoder evaluated is kept for later prompts, also when `work`
    /// was cancelled halfway; after an error it is discarded.
    pub fn with_decoder<T>(
        &self,
        prompt: &[u32],
        cancelled: &mut dyn FnMut() -> bool,
        work: impl FnOnce(&mut dyn TokenDecoder, &mut dyn FnMut() -> bool) -> Result<T>,
    ) -> Result<Option<T>> {
        let Some(_permit) = self.gate.enter(cancelled) else {
            return Ok(None);
        };
        match &self.model {
            SessionModel::Exclusive(decoder) => work(lock(decoder).as_mut(), cancelled).map(Some),
            SessionModel::Shared(shared) => {
                let state = shared.check_out(prompt, &self.options);
                let mut decoder =
                    Qwen3GgufDecoder::resume(shared.model.clone(), state, self.eos_token);
                let result = work(&mut decoder, cancelled)?;
                shared.check_in(decoder.into_state(), &self.options);
                Ok(Some(result))
            }
        }
    }

    /// Generates text; see [`generate_text`] for the callbacks. `cancelled`
    /// is also honoured while the request waits for its turn.
    pub fn generate(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        stop_strings: &[String],
        mut cancelled: impl FnMut() -> bool,
        on_text: impl FnMut(&str) -> bool,
    ) -> Result<GenerationOutput> {
        let output = self.with_decoder(prompt, &mut cancelled, |decoder, cancelled| {
            generate_text(
                decoder,
                &self.tokenizer,
                prompt,
                config,
                stop_strings,
                cancelled,
                on_text,
            )
        })?;
        Ok(output.unwrap_or_else(|| GenerationOutput::cancelled(prompt.len())))
    }

    /// Evaluates `prefix` and stores its state on disk. Later prompts that
    /// start with it, in this or another process, skip evaluating it.
    pub fn save_snapshot(&self, name: &str, prefix: &[u32]) -> Result<SnapshotInfo> {
        let unsupported = || {
            EngineError::InvalidGenerationConfig(
                "prompt snapshots need a registered Qwen3 model".to_owned(),
            )
        };
        let SessionModel::Shared(shared) = &self.model else {
            return Err(unsupported());
        };
        let snapshots = shared.snapshots.as_ref().ok_or_else(unsupported)?;
        if prefix.is_empty() || prefix.len() > shared.model.context_length() {
            return Err(EngineError::InvalidGenerationConfig(
                "the snapshot prefix must be non-empty and fit the model context".to_owned(),
            ));
        }
        let _permit = self.gate.enter(&mut || false).expect("never cancelled");
        let state = shared.check_out(prefix, &self.options);
        let mut decoder = Qwen3GgufDecoder::resume(shared.model.clone(), state, self.eos_token);
        decoder.prefill(prefix)?;
        let state = decoder.into_state();
        let saved = snapshots.save(name, &state);
        shared.check_in(state, &self.options);
        saved
    }
}

/// Process-wide cache of loaded model sessions keyed by store, model and
/// device.
#[derive(Default)]
pub struct SessionCache {
    sessions: Mutex<HashMap<String, CachedSession>>,
    /// Serializes loads so that concurrent first requests for one model do
    /// not each read the weights into memory.
    load_lock: Mutex<()>,
}

struct CachedSession {
    fingerprint: String,
    session: Arc<ModelSession>,
}

/// Size and modification time of a file, as a cheap change detector.
fn file_stamp(path: &str) -> String {
    match std::fs::metadata(path) {
        Ok(metadata) => {
            let modified = metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            format!("{}:{modified}", metadata.len())
        }
        Err(_) => "missing".to_owned(),
    }
}

/// Everything a loaded session was built from. A session is reused only
/// while all of it is unchanged: the registered weight hash, the tokenizer,
/// the chat template, the architecture, and the files on disk.
fn fingerprint(manifest: &ModelManifest) -> String {
    let tokenizer = manifest.tokenizer.as_deref().unwrap_or("");
    [
        manifest.sha256.as_str(),
        manifest.architecture.as_deref().unwrap_or(""),
        manifest.chat_template.as_deref().unwrap_or(""),
        manifest.tokenizer_sha256.as_deref().unwrap_or(""),
        tokenizer,
        &file_stamp(&manifest.weights),
        &file_stamp(tokenizer),
    ]
    .join("|")
}

impl SessionCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn lookup(&self, key: &str, fingerprint: &str) -> Option<Arc<ModelSession>> {
        lock(&self.sessions)
            .get(key)
            .filter(|cached| cached.fingerprint == fingerprint)
            .map(|cached| cached.session.clone())
    }

    /// Returns the cached session for a registered model, loading it when
    /// absent. Weights are integrity-checked once per load, not per call;
    /// a changed manifest (weights, tokenizer, template) or a changed file
    /// on disk evicts and reloads the session.
    pub fn get_or_load(
        &self,
        registry: &ModelRegistry,
        id: &str,
        device: DevicePreference,
    ) -> Result<Arc<ModelSession>> {
        let manifest = registry.get(id)?;
        let key = format!("{}|{id}@{device:?}", registry.root().display());
        let wanted = fingerprint(&manifest);
        if let Some(session) = self.lookup(&key, &wanted) {
            return Ok(session);
        }

        let _loading = lock(&self.load_lock);
        // Another request may have finished the same load while this one
        // waited for the lock.
        if let Some(session) = self.lookup(&key, &wanted) {
            return Ok(session);
        }

        let manifest = registry.verify(id)?;
        let runtime = RuntimeDevice::select(device)?;
        let session = Arc::new(ModelSession::load_with(
            &manifest,
            &runtime,
            SessionOptions::from_env(),
            Some(registry.root().join("snapshots").join(id)),
        )?);
        lock(&self.sessions).insert(
            key,
            CachedSession {
                fingerprint: fingerprint(&manifest),
                session: session.clone(),
            },
        );
        Ok(session)
    }

    /// Drops every cached session, forcing the next call to reload.
    pub fn clear(&self) {
        lock(&self.sessions).clear();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{ChatMessage, FinishReason, PREFILL_CHUNK};
    use candle_core::{
        Device, Tensor,
        quantized::{GgmlDType, QTensor, gguf_file},
    };
    use rust_ai_serving_engine_core::ModelKind;
    use std::path::Path;
    use tokenizers::{
        Tokenizer,
        decoders::byte_level::ByteLevel,
        models::bpe::{BPE, Vocab},
    };

    const VOCABULARY: usize = 256;
    const CONTEXT: u32 = 4096;

    /// A randomly initialized two-layer Qwen3 with one token per byte.
    pub(crate) fn write_model(folder: &Path) {
        let device = Device::Cpu;
        let (hidden, ffn, heads, kv_heads, dim) = (256usize, 512usize, 4usize, 2usize, 64usize);
        let mut tensors: Vec<(String, QTensor)> = Vec::new();
        let mut seed = 0u32;
        let mut add = |name: String, shape: &[usize], dtype: GgmlDType, base: f32| {
            // Deterministic pseudo-random weights, so failures reproduce.
            seed += 1;
            let mut x = seed.wrapping_mul(0x9E37_79B9) | 1;
            let data: Vec<f32> = (0..shape.iter().product())
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    base + (x as f32 / u32::MAX as f32 - 0.5) * 0.2
                })
                .collect();
            let tensor = Tensor::from_vec(data, shape, &device).unwrap();
            tensors.push((name, QTensor::quantize(&tensor, dtype).unwrap()));
        };
        let (q4, q6, f32) = (GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::F32);
        add("token_embd.weight".into(), &[VOCABULARY, hidden], q6, 0.0);
        add("output_norm.weight".into(), &[hidden], f32, 1.0);
        for layer in 0..2 {
            let name = |part: &str| format!("blk.{layer}.{part}.weight");
            add(name("attn_q"), &[heads * dim, hidden], q4, 0.0);
            add(name("attn_k"), &[kv_heads * dim, hidden], q4, 0.0);
            add(name("attn_v"), &[kv_heads * dim, hidden], q6, 0.0);
            add(name("attn_output"), &[hidden, heads * dim], q4, 0.0);
            add(name("attn_q_norm"), &[dim], f32, 1.0);
            add(name("attn_k_norm"), &[dim], f32, 1.0);
            add(name("attn_norm"), &[hidden], f32, 1.0);
            add(name("ffn_norm"), &[hidden], f32, 1.0);
            add(name("ffn_gate"), &[ffn, hidden], q4, 0.0);
            add(name("ffn_up"), &[ffn, hidden], q4, 0.0);
            add(name("ffn_down"), &[hidden, ffn], q6, 0.0);
        }
        use gguf_file::Value::{F32, String as Text, U32};
        let template = "{% for m in messages %}<{{ m.role }}>{{ m.content }}\n{% endfor %}\
                        {% if add_generation_prompt %}<assistant>{% endif %}";
        let metadata = [
            ("general.architecture", Text("qwen3".into())),
            ("qwen3.block_count", U32(2)),
            ("qwen3.context_length", U32(CONTEXT)),
            ("qwen3.embedding_length", U32(hidden as u32)),
            ("qwen3.attention.head_count", U32(heads as u32)),
            ("qwen3.attention.head_count_kv", U32(kv_heads as u32)),
            ("qwen3.attention.key_length", U32(dim as u32)),
            ("qwen3.attention.layer_norm_rms_epsilon", F32(1e-6)),
            ("qwen3.rope.freq_base", F32(1e6)),
            ("tokenizer.chat_template", Text(template.into())),
        ];
        let metadata: Vec<_> = metadata.iter().map(|(k, v)| (*k, v)).collect();
        let tensors: Vec<_> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let mut file = std::fs::File::create(folder.join("tiny.gguf")).unwrap();
        gguf_file::write(&mut file, &metadata, &tensors).unwrap();

        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let vocabulary = alphabet
            .iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id as u32))
            .collect::<Vec<_>>();
        let bpe = BPE::builder()
            .vocab_and_merges(vocabulary.into_iter().collect::<Vocab>(), vec![])
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(bpe);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
        tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
        tokenizer
            .save(folder.join("tokenizer.json"), false)
            .unwrap();
    }

    fn options() -> SessionOptions {
        SessionOptions {
            kv_dtype: KvDtype::F16,
            parallel: 1,
            prompt_cache: true,
            idle_sequences: 4,
            idle_budget_mb: 1024,
        }
    }

    fn registry(folder: &Path) -> ModelRegistry {
        // A session keeps the model file mapped, so it is written only once.
        if !folder.join("tiny.gguf").exists() {
            write_model(folder);
        }
        let registry = ModelRegistry::open(folder.join("store")).unwrap();
        registry
            .import_local(
                "tiny",
                folder.join("tiny.gguf"),
                ModelKind::Generator,
                Some("qwen3".to_owned()),
                None,
                None,
            )
            .unwrap();
        registry
            .attach_tokenizer("tiny", folder.join("tokenizer.json"))
            .unwrap();
        registry
    }

    type Accelerated = fn() -> std::result::Result<Arc<Accelerator>, String>;

    fn open_on(
        folder: &Path,
        options: SessionOptions,
        accelerator: impl FnOnce() -> std::result::Result<Arc<Accelerator>, String>,
    ) -> ModelSession {
        let manifest = registry(folder).get("tiny").unwrap();
        let runtime = RuntimeDevice::cpu();
        let snapshots = Some(folder.join("snapshots"));
        ModelSession::load_on(&manifest, &runtime, options, snapshots, accelerator).unwrap()
    }

    /// Runs the listed tests once per way of evaluating the layers.
    macro_rules! on_every_path {
        ($($test:ident)*) => {
            mod candle_path {
                $(#[test] fn $test() { super::$test(|| Err(String::new())) })*
            }
            mod ace_path {
                $(#[test] fn $test() { super::$test(|| Ok(crate::gpu::tests::without_gpu())) })*
            }
            /// `cargo test -- --ignored gpu_path`
            mod gpu_path {
                $(#[test]
                #[ignore = "needs a GPU"]
                fn $test() { super::$test(|| Ok(crate::gpu::tests::with_gpu())) })*
            }
        };
    }

    on_every_path! {
        reused_prefixes_give_the_logits_of_a_fresh_evaluation
        prompt_chunks_do_not_change_the_result
        conversations_sharing_a_beginning_both_stay_cached
        idle_conversations_respect_the_memory_budget
        snapshots_carry_a_prefix_to_another_session
        a_long_prompt_can_be_cancelled_and_resumed
        streamed_text_equals_the_returned_and_decoded_text
        concurrent_requests_on_one_session_do_not_mix
    }

    fn open(folder: &Path, options: SessionOptions) -> ModelSession {
        open_on(folder, options, || Err(String::new()))
    }

    fn prompt(len: usize, salt: u32) -> Vec<u32> {
        (0..len as u32)
            .map(|i| (i * 31 + i * i % 17 + salt) % VOCABULARY as u32)
            .collect()
    }

    /// Prompt logits, and how many prompt tokens came from the cache.
    fn logits(session: &ModelSession, prompt: &[u32]) -> (Vec<f32>, usize) {
        session
            .with_decoder(prompt, &mut || false, |decoder, cancelled| {
                let logits = decoder.prefill_cancellable(prompt, cancelled)?.unwrap();
                Ok((logits, decoder.cached_prompt_tokens()))
            })
            .unwrap()
            .unwrap()
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        let largest = want.iter().fold(0f32, |max, v| max.max(v.abs()));
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < largest * 1e-3, "{a} vs {b}");
        }
    }

    fn greedy(max_tokens: usize) -> GenerationConfig {
        GenerationConfig {
            max_tokens,
            temperature: 0.0,
            ..GenerationConfig::default()
        }
    }

    fn reused_prefixes_give_the_logits_of_a_fresh_evaluation(path: Accelerated) {
        let folder = tempfile::tempdir().unwrap();
        let session = open_on(folder.path(), options(), path);
        let uncached = SessionOptions {
            prompt_cache: false,
            ..options()
        };
        let folder = tempfile::tempdir().unwrap();
        let fresh = open_on(folder.path(), uncached, path);

        let document = prompt(2 * PREFILL_CHUNK + 77, 0);
        let ask = |question: u32| [document.as_slice(), &prompt(20, question)].concat();
        // A miss, a hit on the document, the identical prompt, and a prompt
        // that is a strict prefix of what is stored.
        for (tokens, reused) in [
            (ask(1), 0),
            (ask(2), document.len()),
            (ask(2), document.len() + 19),
            (document[..600].to_vec(), 599),
        ] {
            let (got, cached) = logits(&session, &tokens);
            let (want, none) = logits(&fresh, &tokens);
            assert_eq!((cached, none), (reused, 0));
            assert_close(&got, &want);
        }
    }

    fn prompt_chunks_do_not_change_the_result(path: Accelerated) {
        let folder = tempfile::tempdir().unwrap();
        write_model(folder.path());
        let mut gguf = GgufFile::open(folder.path().join("tiny.gguf")).unwrap();
        let model = Qwen3Model::load_with(&mut gguf, &Device::Cpu, KvDtype::F16, path()).unwrap();
        let tokens = prompt(700, 5);
        let run = |sizes: &[usize]| {
            let mut state = model.new_state();
            let mut at = 0;
            let mut last = None;
            for &size in sizes {
                last = model
                    .forward(&mut state, &tokens[at..at + size], true)
                    .unwrap();
                at += size;
            }
            assert_eq!(state.tokens(), tokens);
            last.unwrap()
        };
        let whole = run(&[700]);
        assert_close(&run(&[512, 188]), &whole);
        assert_close(&run(&[1, 63, 300, 335, 1]), &whole);
    }

    fn conversations_sharing_a_beginning_both_stay_cached(path: Accelerated) {
        let folder = tempfile::tempdir().unwrap();
        let session = open_on(folder.path(), options(), path);
        let system = prompt(200, 0);
        let first = [system.as_slice(), &prompt(400, 1)].concat();
        let second = [system.as_slice(), &prompt(400, 2)].concat();
        assert_eq!(logits(&session, &first).1, 0);
        assert_eq!(logits(&session, &second).1, 200);
        // Branching off for the second did not evict the first.
        let first_again = [first.as_slice(), &prompt(9, 3)].concat();
        assert_eq!(logits(&session, &first_again).1, 600);
        let second_again = [second.as_slice(), &prompt(9, 4)].concat();
        assert_eq!(logits(&session, &second_again).1, 600);
    }

    fn idle_conversations_respect_the_memory_budget(path: Accelerated) {
        let folder = tempfile::tempdir().unwrap();
        let limits = SessionOptions {
            idle_budget_mb: 0,
            ..options()
        };
        let session = open_on(folder.path(), limits, path);
        let (first, second) = (prompt(100, 1), prompt(100, 2));
        logits(&session, &first);
        logits(&session, &second);
        assert_eq!(logits(&session, &second).1, 99, "the latest is kept");
        assert_eq!(logits(&session, &first).1, 0, "older ones are dropped");
    }

    fn snapshots_carry_a_prefix_to_another_session(path: Accelerated) {
        let folder = tempfile::tempdir().unwrap();
        let document = prompt(900, 0);
        let question = [document.as_slice(), &prompt(20, 1)].concat();
        let (want, saved) = {
            let session = open_on(folder.path(), options(), path);
            let saved = session.save_snapshot("manual", &document).unwrap();
            assert_eq!(saved.tokens, 900);
            assert!(session.save_snapshot("../escape", &document).is_err());
            (logits(&session, &question).0, saved)
        };

        let restarted = open_on(folder.path(), options(), path);
        let (got, cached) = logits(&restarted, &question);
        assert_eq!(cached, 900);
        assert_close(&got, &want);

        // A damaged file is ignored, never trusted.
        let mut bytes = std::fs::read(&saved.path).unwrap();
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        std::fs::write(&saved.path, bytes).unwrap();
        let session = open_on(folder.path(), options(), path);
        let (got, cached) = logits(&session, &question);
        assert_eq!(cached, 0);
        assert_close(&got, &want);
    }

    /// The GPU disappears in the middle of a prompt, after a turn that used it.
    #[test]
    #[ignore = "needs a GPU"]
    fn gpu_path_survives_a_lost_device() {
        let accelerator = crate::gpu::tests::open_gpu();
        let folder = tempfile::tempdir().unwrap();
        let healthy = open_on(folder.path(), options(), || {
            Ok(crate::gpu::tests::cpu(
                rust_adaptive_compute_engine::Precision::Exact,
            ))
        });
        let session = open_on(folder.path(), options(), || Ok(accelerator.clone()));
        let first = prompt(200, 0);
        let second = [first.as_slice(), &prompt(150, 1)].concat();
        assert_close(&logits(&session, &first).0, &logits(&healthy, &first).0);

        accelerator.lose_at.set(1).unwrap();
        for prompt in [&second, &prompt(90, 2)] {
            let (got, cached) = logits(&session, prompt);
            let (want, same) = logits(&healthy, prompt);
            assert_eq!(cached, same);
            assert_close(&got, &want);
            let status = session.gpu_status();
            assert!(status.starts_with("fallback(runtime-failure)"), "{status}");
        }
    }

    /// A snapshot written on one path is good for the other.
    #[test]
    fn snapshots_do_not_depend_on_the_path_that_wrote_them() {
        let candle: Accelerated = || Err(String::new());
        let ace: Accelerated = || Ok(crate::gpu::tests::without_gpu());
        let document = prompt(300, 0);
        let question = [document.as_slice(), &prompt(20, 1)].concat();
        for (writer, reader) in [(candle, ace), (ace, candle)] {
            let folder = tempfile::tempdir().unwrap();
            let session = open_on(folder.path(), options(), writer);
            session.save_snapshot("manual", &document).unwrap();
            let want = logits(&session, &question).0;
            let session = open_on(folder.path(), options(), reader);
            let (got, cached) = logits(&session, &question);
            assert_eq!(cached, 300);
            // The paths round the activations of a matrix product differently.
            let scale = want.iter().map(|v| v * v).sum::<f32>();
            let error: f32 = got.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum();
            assert!((error / scale).sqrt() < 0.05, "{}", (error / scale).sqrt());
        }
    }

    fn a_long_prompt_can_be_cancelled_and_resumed(path: Accelerated) {
        let folder = tempfile::tempdir().unwrap();
        let session = open_on(folder.path(), options(), path);
        let tokens = prompt(3 * PREFILL_CHUNK, 0);
        let mut polls = 0;
        let output = session
            .generate(
                &tokens,
                &greedy(4),
                &[],
                || {
                    polls += 1;
                    polls > 2
                },
                |_| true,
            )
            .unwrap();
        assert_eq!(output.finish_reason, FinishReason::Cancelled);
        assert_eq!((output.completion_tokens, output.text.as_str()), (0, ""));
        // Both chunks evaluated before the cancellation are reused.
        assert_eq!(logits(&session, &tokens).1, 2 * PREFILL_CHUNK);
    }

    fn streamed_text_equals_the_returned_and_decoded_text(path: Accelerated) {
        let folder = tempfile::tempdir().unwrap();
        let session = open_on(folder.path(), options(), path);
        let mut streamed = String::new();
        let config = GenerationConfig {
            temperature: 1.5,
            seed: 9,
            ..greedy(120)
        };
        let output = session
            .generate(
                &prompt(30, 0),
                &config,
                &[],
                || false,
                |delta| {
                    streamed.push_str(delta);
                    true
                },
            )
            .unwrap();
        assert_eq!(output.finish_reason, FinishReason::Length);
        assert_eq!((output.prompt_tokens, output.completion_tokens), (30, 120));
        assert_eq!(streamed, output.text);
    }

    /// Replays fixed text instead of running a model.
    struct Script(VecDeque<u32>);

    impl TokenDecoder for Script {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>> {
            let mut logits = vec![0f32; VOCABULARY];
            if let Some(token) = self.0.pop_front() {
                logits[token as usize] = 1.0;
            }
            Ok(logits)
        }

        fn decode(&mut self, _: u32) -> Result<Vec<f32>> {
            self.prefill(&[])
        }
    }

    #[test]
    fn multi_byte_characters_and_stop_strings_stream_whole() {
        let folder = tempfile::tempdir().unwrap();
        write_model(folder.path());
        let tokenizer = LocalTokenizer::from_file(folder.path().join("tokenizer.json")).unwrap();
        // One token per byte: every Korean letter spans 3 tokens, the emoji 4.
        let text = "안녕, 세계 🦀! 끝<END>나머지";
        let tokens = tokenizer.encode(text, false).unwrap();
        assert_eq!(tokens.len(), text.len());

        let run = |stops: &[String]| {
            let mut pieces = Vec::new();
            let output = generate_text(
                &mut Script(tokens.iter().copied().collect()),
                &tokenizer,
                &[1],
                &greedy(tokens.len()),
                stops,
                || false,
                |delta| {
                    pieces.push(delta.to_owned());
                    true
                },
            )
            .unwrap();
            assert_eq!(pieces.concat(), output.text);
            assert!(!output.text.contains('\u{FFFD}'));
            (pieces, output)
        };
        let (pieces, output) = run(&[]);
        assert_eq!(output.text, text);
        assert_eq!(pieces[0], "안");
        assert_eq!(pieces.len(), text.chars().count());
        let (_, output) = run(&["<END>".to_owned()]);
        assert_eq!(output.text, "안녕, 세계 🦀! 끝");
        assert_eq!(output.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn the_embedded_template_is_used_and_prefixes_continue() {
        let folder = tempfile::tempdir().unwrap();
        let session = open(folder.path(), options());
        assert!(matches!(session.chat_template, Some(ChatTemplate::Gguf(_))));
        let message = |role: &str, content: &str| ChatMessage {
            role: role.to_owned(),
            content: content.to_owned(),
        };
        let system = message("system", "문서");
        let prefix = session.chat_prefix(std::slice::from_ref(&system)).unwrap();
        let full = session
            .chat_prompt(&[system, message("user", "질문")])
            .unwrap();
        assert!(full.starts_with(&prefix));
        assert_eq!(
            session.tokenizer.decode(&full, false).unwrap(),
            "<system>문서\n<user>질문\n<assistant>"
        );
    }

    #[test]
    fn sessions_are_shared_until_the_model_changes() {
        let folder = tempfile::tempdir().unwrap();
        let registry = registry(folder.path());
        let cache = SessionCache::new();
        let load = || {
            cache
                .get_or_load(&registry, "tiny", DevicePreference::Cpu)
                .unwrap()
        };
        let sessions: Vec<_> = std::thread::scope(|scope| {
            let loads: Vec<_> = (0..4).map(|_| scope.spawn(load)).collect();
            loads.into_iter().map(|load| load.join().unwrap()).collect()
        });
        assert!(sessions.iter().all(|s| Arc::ptr_eq(s, &sessions[0])));

        // Attaching another tokenizer must not serve the old session.
        let other = folder.path().join("other.json");
        std::fs::copy(folder.path().join("tokenizer.json"), &other).unwrap();
        registry.attach_tokenizer("tiny", &other).unwrap();
        assert!(!Arc::ptr_eq(&load(), &sessions[0]));
    }

    fn concurrent_requests_on_one_session_do_not_mix(path: Accelerated) {
        let folder = tempfile::tempdir().unwrap();
        let two = SessionOptions {
            parallel: 2,
            ..options()
        };
        let session = open_on(folder.path(), two, path);
        let run = |salt: u32| {
            session
                .generate(&prompt(80, salt), &greedy(12), &[], || false, |_| true)
                .unwrap()
                .text
        };
        let alone: Vec<String> = (0..6).map(run).collect();
        let together: Vec<String> = std::thread::scope(|scope| {
            let runs: Vec<_> = (0..6).map(|salt| scope.spawn(move || run(salt))).collect();
            runs.into_iter().map(|run| run.join().unwrap()).collect()
        });
        assert_eq!(alone, together);
    }

    #[test]
    fn waiting_requests_can_be_cancelled_and_keep_their_order() {
        let gate = Gate::new(1);
        let first = gate.enter(&mut || false).unwrap();
        assert!(gate.enter(&mut || true).is_none());
        drop(first);
        assert!(gate.enter(&mut || true).is_some(), "a free slot is taken");
        assert!(lock(&gate.state).waiting.is_empty());
    }
}
