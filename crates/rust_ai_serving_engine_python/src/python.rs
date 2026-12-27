use std::{
    collections::HashMap,
    ffi::OsString,
    path::PathBuf,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use pyo3::exceptions::PyRuntimeError;
use pyo3::{prelude::*, sync::GILOnceCell};
use rust_ai_serving_engine_core::{
    DevicePreference, GenerationConfig, HuggingFaceHub, ModelKind, ModelRegistry, Result,
    RuntimeDevice, random_seed,
};
use rust_ai_serving_engine_models::{
    ChatMessage, LlamaGgufDecoder, LocalTokenizer, ModelSession, SessionCache, generate_text, gpu,
};

/// Loaded models are cached for the lifetime of the Python process so that
/// repeated generate calls skip re-hashing and re-loading multi-gigabyte
/// weights.
static SESSION_CACHE: OnceLock<SessionCache> = OnceLock::new();

fn session_cache() -> &'static SessionCache {
    SESSION_CACHE.get_or_init(SessionCache::new)
}

fn python_error(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

fn parse_model_kind(kind: &str) -> PyResult<ModelKind> {
    match kind {
        "generator" => Ok(ModelKind::Generator),
        "embedding" => Ok(ModelKind::Embedding),
        _ => Err(PyRuntimeError::new_err(
            "kind must be either 'generator' or 'embedding'",
        )),
    }
}

fn parse_device_preference(device: &str) -> PyResult<DevicePreference> {
    match device {
        "auto" => Ok(DevicePreference::Auto),
        "cpu" => Ok(DevicePreference::Cpu),
        "cuda" => Ok(DevicePreference::Cuda),
        "metal" => Ok(DevicePreference::Metal),
        _ => Err(PyRuntimeError::new_err(
            "device must be one of 'auto', 'cpu', 'cuda', or 'metal'",
        )),
    }
}

fn parse_chat_messages(messages: Vec<HashMap<String, String>>) -> PyResult<Vec<ChatMessage>> {
    messages
        .into_iter()
        .map(|mut message| {
            let role = message
                .remove("role")
                .ok_or_else(|| PyRuntimeError::new_err("every chat message needs a 'role' key"))?;
            let content = message.remove("content").ok_or_else(|| {
                PyRuntimeError::new_err("every chat message needs a 'content' key")
            })?;
            Ok(ChatMessage { role, content })
        })
        .collect()
}

/// Registers a local GGUF or Safetensors file and returns its TOML manifest.
#[pyfunction]
#[pyo3(signature = (store, path, id, kind="generator", architecture=None, context_length=None, chat_template=None))]
fn import_model(
    py: Python<'_>,
    store: &str,
    path: &str,
    id: &str,
    kind: &str,
    architecture: Option<String>,
    context_length: Option<u32>,
    chat_template: Option<String>,
) -> PyResult<String> {
    let kind = parse_model_kind(kind)?;
    py.allow_threads(|| {
        let registry = ModelRegistry::open(store).map_err(python_error)?;
        let imported = registry
            .import_local(id, path, kind, architecture, context_length, chat_template)
            .map_err(python_error)?;
        toml::to_string_pretty(&imported.manifest).map_err(python_error)
    })
}

/// Downloads one model artifact from Hugging Face Hub, registers it, and returns its TOML manifest.
#[pyfunction]
#[pyo3(signature = (store, repo, file, id, kind="generator", architecture=None, context_length=None, chat_template=None))]
fn pull_model(
    py: Python<'_>,
    store: &str,
    repo: &str,
    file: &str,
    id: &str,
    kind: &str,
    architecture: Option<String>,
    context_length: Option<u32>,
    chat_template: Option<String>,
) -> PyResult<String> {
    let kind = parse_model_kind(kind)?;
    py.allow_threads(|| {
        let weights = HuggingFaceHub.download(repo, file).map_err(python_error)?;
        let registry = ModelRegistry::open(store).map_err(python_error)?;
        let imported = registry
            .import_local(
                id,
                weights,
                kind,
                architecture,
                context_length,
                chat_template,
            )
            .map_err(python_error)?;
        toml::to_string_pretty(&imported.manifest).map_err(python_error)
    })
}

/// Returns the TOML manifest for a registered model.
#[pyfunction]
fn inspect_model(store: &str, id: &str) -> PyResult<String> {
    let registry = ModelRegistry::open(store).map_err(python_error)?;
    toml::to_string_pretty(&registry.get(id).map_err(python_error)?).map_err(python_error)
}

/// Returns registered model identifiers in sorted order.
#[pyfunction]
fn list_models(store: &str) -> PyResult<Vec<String>> {
    let registry = ModelRegistry::open(store).map_err(python_error)?;
    Ok(registry
        .list()
        .map_err(python_error)?
        .into_iter()
        .map(|manifest| manifest.id)
        .collect())
}

/// Recomputes a registered model's SHA-256 digest and returns its TOML manifest.
#[pyfunction]
fn verify_model(py: Python<'_>, store: &str, id: &str) -> PyResult<String> {
    py.allow_threads(|| {
        let registry = ModelRegistry::open(store).map_err(python_error)?;
        toml::to_string_pretty(&registry.verify(id).map_err(python_error)?).map_err(python_error)
    })
}

/// Attaches and hashes the `tokenizer.json` required by a registered model.
#[pyfunction]
fn attach_tokenizer(py: Python<'_>, store: &str, id: &str, tokenizer: &str) -> PyResult<String> {
    py.allow_threads(|| {
        let registry = ModelRegistry::open(store).map_err(python_error)?;
        toml::to_string_pretty(
            &registry
                .attach_tokenizer(id, tokenizer)
                .map_err(python_error)?,
        )
        .map_err(python_error)
    })
}

/// Selects a Candle runtime backend and performs a minimal Tensor operation.
#[pyfunction]
#[pyo3(signature = (device="auto"))]
fn probe_runtime(device: &str) -> PyResult<String> {
    let runtime = RuntimeDevice::select(parse_device_preference(device)?).map_err(python_error)?;
    runtime.smoke_test().map_err(python_error)?;
    Ok(format!(
        "backend={:?}; accelerated={}",
        runtime.kind(),
        runtime.is_accelerated()
    ))
}

/// Collects the sampling arguments shared by every generate function.
#[allow(clippy::too_many_arguments)]
fn sampling(
    max_tokens: usize,
    temperature: f32,
    top_k: Option<usize>,
    seed: Option<u64>,
    stop_tokens: Vec<u32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repetition_penalty: f32,
) -> GenerationConfig {
    GenerationConfig {
        max_tokens,
        temperature,
        top_k,
        top_p,
        min_p,
        repetition_penalty,
        seed: seed.unwrap_or_else(random_seed),
        stop_tokens,
        ..GenerationConfig::default()
    }
}

/// Polls Python for a pending signal, so Ctrl-C interrupts a generation. Only
/// the main thread receives signals; elsewhere this never touches the GIL.
struct SignalPoll {
    main_thread: bool,
    last: Instant,
    raised: Option<PyErr>,
}

impl SignalPoll {
    fn new(py: Python<'_>) -> Self {
        let main_thread = py.import("threading").and_then(|threading| {
            let current = threading.call_method0("current_thread")?;
            Ok(current.is(&threading.call_method0("main_thread")?))
        });
        Self {
            main_thread: main_thread.unwrap_or(false),
            last: Instant::now(),
            raised: None,
        }
    }

    fn cancelled(&mut self) -> bool {
        if self.main_thread && self.last.elapsed() >= Duration::from_millis(100) {
            self.last = Instant::now();
            self.raised = Python::with_gil(|py| py.check_signals()).err();
        }
        self.raised.is_some()
    }

    fn finish(self) -> PyResult<()> {
        self.raised.map_or(Ok(()), Err)
    }
}

/// Generates text from a local Llama or Mistral compatible GGUF file.
///
/// `weights` and `tokenizer` are deliberately explicit; registered model
/// bundles should use `generate_registered_gguf` instead, which also caches
/// the loaded model across calls.
#[pyfunction]
#[pyo3(signature = (weights, tokenizer, prompt, max_tokens=256, temperature=0.7, top_k=Some(40), seed=None, stop_tokens=Vec::new(), device="auto", top_p=None, min_p=None, repetition_penalty=1.0, stop=Vec::new()))]
#[allow(clippy::too_many_arguments)]
fn generate_llama_gguf(
    py: Python<'_>,
    weights: &str,
    tokenizer: &str,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    top_k: Option<usize>,
    seed: Option<u64>,
    stop_tokens: Vec<u32>,
    device: &str,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repetition_penalty: f32,
    stop: Vec<String>,
) -> PyResult<String> {
    let device = parse_device_preference(device)?;
    let config = sampling(
        max_tokens,
        temperature,
        top_k,
        seed,
        stop_tokens,
        top_p,
        min_p,
        repetition_penalty,
    );
    let mut signals = SignalPoll::new(py);
    let output = py.allow_threads(|| {
        let tokenizer = LocalTokenizer::from_file(tokenizer).map_err(python_error)?;
        let prompt = tokenizer.encode(prompt, true).map_err(python_error)?;
        let runtime = RuntimeDevice::select(device).map_err(python_error)?;
        let mut decoder = LlamaGgufDecoder::load(weights, &runtime).map_err(python_error)?;
        generate_text(
            &mut decoder,
            &tokenizer,
            &prompt,
            &config,
            &stop,
            || signals.cancelled(),
            |_| true,
        )
        .map_err(python_error)
    })?;
    signals.finish()?;
    Ok(output.text)
}

/// Generates through a registered GGUF model bundle using its model identifier.
///
/// The loaded model is cached process-wide; the first call hashes and loads
/// the weights, subsequent calls reuse them and any prompt prefix they share.
#[pyfunction]
#[pyo3(signature = (store, id, prompt, max_tokens=256, temperature=0.7, top_k=Some(40), seed=None, stop_tokens=Vec::new(), device="auto", top_p=None, min_p=None, repetition_penalty=1.0, stop=Vec::new()))]
#[allow(clippy::too_many_arguments)]
fn generate_registered_gguf(
    py: Python<'_>,
    store: &str,
    id: &str,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    top_k: Option<usize>,
    seed: Option<u64>,
    stop_tokens: Vec<u32>,
    device: &str,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repetition_penalty: f32,
    stop: Vec<String>,
) -> PyResult<String> {
    let config = sampling(
        max_tokens,
        temperature,
        top_k,
        seed,
        stop_tokens,
        top_p,
        min_p,
        repetition_penalty,
    );
    let encode = |session: &ModelSession| session.tokenizer.encode(prompt, true);
    generate_registered(py, store, id, device, encode, &config, &stop, None)
}

/// Chat-completes through a registered GGUF model bundle.
///
/// `messages` is a list of `{"role": ..., "content": ...}` dictionaries. The
/// model's chat template (named in its manifest, embedded in its file, or the
/// default of its architecture) is applied before generation, and generation
/// stops at the model's end-of-sequence token.
#[pyfunction]
#[pyo3(signature = (store, id, messages, max_tokens=256, temperature=0.7, top_k=Some(40), seed=None, device="auto", top_p=None, min_p=None, repetition_penalty=1.0, stop=Vec::new()))]
#[allow(clippy::too_many_arguments)]
fn generate_chat_registered_gguf(
    py: Python<'_>,
    store: &str,
    id: &str,
    messages: Vec<HashMap<String, String>>,
    max_tokens: usize,
    temperature: f32,
    top_k: Option<usize>,
    seed: Option<u64>,
    device: &str,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repetition_penalty: f32,
    stop: Vec<String>,
) -> PyResult<String> {
    let messages = parse_chat_messages(messages)?;
    let config = sampling(
        max_tokens,
        temperature,
        top_k,
        seed,
        Vec::new(),
        top_p,
        min_p,
        repetition_penalty,
    );
    let encode = |session: &ModelSession| session.chat_prompt(&messages);
    generate_registered(py, store, id, device, encode, &config, &stop, None)
}

/// Streams a chat completion through a registered GGUF model bundle.
///
/// `on_delta` is called with each printable text fragment as it is decoded.
/// Returning `False` from the callback cancels generation; any other return
/// value (including `None`) continues it. Exceptions raised by the callback
/// also cancel generation and propagate to the caller. Returns the full text
/// generated so far, so a cancelled call yields the partial answer.
///
/// The generation loop runs with the GIL released; the GIL is re-acquired
/// only for the duration of each callback invocation.
#[pyfunction]
#[pyo3(signature = (store, id, messages, on_delta, max_tokens=256, temperature=0.7, top_k=Some(40), seed=None, device="auto", top_p=None, min_p=None, repetition_penalty=1.0, stop=Vec::new()))]
#[allow(clippy::too_many_arguments)]
fn generate_chat_stream_registered_gguf(
    py: Python<'_>,
    store: &str,
    id: &str,
    messages: Vec<HashMap<String, String>>,
    on_delta: Py<PyAny>,
    max_tokens: usize,
    temperature: f32,
    top_k: Option<usize>,
    seed: Option<u64>,
    device: &str,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repetition_penalty: f32,
    stop: Vec<String>,
) -> PyResult<String> {
    let messages = parse_chat_messages(messages)?;
    let config = sampling(
        max_tokens,
        temperature,
        top_k,
        seed,
        Vec::new(),
        top_p,
        min_p,
        repetition_penalty,
    );
    let encode = |session: &ModelSession| session.chat_prompt(&messages);
    generate_registered(
        py,
        store,
        id,
        device,
        encode,
        &config,
        &stop,
        Some(on_delta),
    )
}

/// Shared body of the registered-model functions.
#[allow(clippy::too_many_arguments)]
fn generate_registered(
    py: Python<'_>,
    store: &str,
    id: &str,
    device: &str,
    encode: impl FnOnce(&ModelSession) -> Result<Vec<u32>> + Send,
    config: &GenerationConfig,
    stop: &[String],
    on_delta: Option<Py<PyAny>>,
) -> PyResult<String> {
    let device = parse_device_preference(device)?;
    let mut signals = SignalPoll::new(py);
    let mut callback_error: Option<PyErr> = None;
    let output = py.allow_threads(|| {
        let session = open_session(store, id, device)?;
        let prompt = encode(&session)?;
        // Only an explicit `False` cancels; `None` and other values continue.
        let on_text = |delta: &str| {
            let Some(on_delta) = &on_delta else {
                return true;
            };
            let kept_going = Python::with_gil(|py| {
                let value = on_delta.call1(py, (delta,))?;
                Ok(value.extract::<bool>(py).unwrap_or(true))
            });
            kept_going.unwrap_or_else(|error| {
                callback_error = Some(error);
                false
            })
        };
        session.generate(&prompt, config, stop, || signals.cancelled(), on_text)
    });
    if let Some(error) = callback_error {
        return Err(error);
    }
    signals.finish()?;
    Ok(output.map_err(python_error)?.text)
}

fn open_session(store: &str, id: &str, device: DevicePreference) -> Result<Arc<ModelSession>> {
    session_cache().get_or_load(&ModelRegistry::open(store)?, id, device)
}

/// Evaluates the beginning of a prompt once and stores the result on disk.
///
/// Give either `messages` (for chat: typically the system message holding a
/// long document) or `prompt`. Later calls whose prompt starts the same way,
/// in this or any other process using the store, skip evaluating that part.
/// Returns the path of the snapshot file, which contains the prompt.
#[pyfunction]
#[pyo3(signature = (store, id, name, messages=None, prompt=None, device="auto"))]
fn save_prompt_snapshot(
    py: Python<'_>,
    store: &str,
    id: &str,
    name: &str,
    messages: Option<Vec<HashMap<String, String>>>,
    prompt: Option<&str>,
    device: &str,
) -> PyResult<String> {
    let device = parse_device_preference(device)?;
    let messages = messages.map(parse_chat_messages).transpose()?;
    if messages.is_some() == prompt.is_some() {
        return Err(PyRuntimeError::new_err(
            "give exactly one of messages and prompt",
        ));
    }
    py.allow_threads(|| {
        let session = open_session(store, id, device)?;
        let prefix = match (&messages, prompt) {
            (Some(messages), _) => session.chat_prefix(messages)?,
            (None, prompt) => session.tokenizer.encode(prompt.unwrap_or_default(), true)?,
        };
        session.save_snapshot(name, &prefix)
    })
    .map(|snapshot| snapshot.path.display().to_string())
    .map_err(python_error)
}

/// Drops every cached model session, releasing their memory.
#[pyfunction]
fn unload_models() -> PyResult<()> {
    session_cache().clear();
    Ok(())
}

/// Reports whether prompts of supported models can run on a GPU:
/// "active: <adapter>", "fallback(runtime-failure): <adapter>" after the
/// device was lost, or "inactive: <reason>". The first call tests the GPU in
/// a child process, which can take seconds.
#[pyfunction]
fn gpu_info(py: Python<'_>) -> String {
    py.allow_threads(gpu::status)
}

/// What the child process that tests the GPU calls.
#[pyfunction]
fn _probe_child() {
    gpu::probe_hook();
}

/// This extension module, whose file the child process loads.
static MODULE: GILOnceCell<Py<PyModule>> = GILOnceCell::new();

/// A fresh interpreter that loads only this extension module and tests the
/// GPU, or nothing if there is no interpreter to start.
///
/// In a program that embeds or bundles Python, `sys.executable` is that
/// program. Starting it would open the application a second time.
fn probe_command(py: Python<'_>) -> PyResult<Vec<OsString>> {
    const CODE: &str = "import sys, importlib.util as u; \
        s = u.spec_from_file_location('rust_ai_serving_engine', sys.argv[1]); \
        m = u.module_from_spec(s); s.loader.exec_module(m); m._probe_child()";
    let sys = py.import("sys")?;
    let executable: Option<PathBuf> = sys.getattr("executable")?.extract()?;
    let (Some(python), Some(module)) = (executable, MODULE.get(py)) else {
        return Ok(Vec::new());
    };
    let is_python = python.file_name().is_some_and(|name| {
        let name = name.to_string_lossy().to_ascii_lowercase();
        name.starts_with("python")
    });
    if !is_python || sys.hasattr("frozen")? {
        return Ok(Vec::new());
    }
    let module: PathBuf = module.bind(py).getattr("__file__")?.extract()?;
    let mut command = vec![python.into_os_string()];
    // -I and -S keep files of the current folder and user settings out.
    command.extend(["-I", "-S", "-c", CODE].map(OsString::from));
    command.push(module.into_os_string());
    Ok(command)
}

/// Returns forward-pass phase counters as a JSON string.
///
/// Profiling is collected only when the process was started with
/// RASE_PROFILE=1; otherwise every counter stays zero (and the default
/// inference path takes no timing probes). `reset=True` zeroes the counters
/// after reading, so successive calls delimit measurement windows.
#[pyfunction]
#[pyo3(signature = (reset=true))]
fn profiling_snapshot(reset: bool) -> PyResult<String> {
    Ok(rust_ai_serving_engine_models::profiling::snapshot(reset))
}

/// Python module exposed by maturin as `rust_ai_serving_engine`.
#[pymodule]
fn rust_ai_serving_engine(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // Apply the decode thread-count default at import, before any model is
    // loaded. SAFETY: always sound on Windows. Elsewhere it requires that no
    // other thread touches the environment during import, the same
    // condition under which Python code assigns to `os.environ`.
    unsafe { rust_ai_serving_engine_models::threading::init_decode_thread_default() };
    let _ = MODULE.set(module.py(), module.clone().unbind());
    gpu::set_probe_command(|| Python::with_gil(probe_command).unwrap_or_default());
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(import_model, module)?)?;
    module.add_function(wrap_pyfunction!(pull_model, module)?)?;
    module.add_function(wrap_pyfunction!(inspect_model, module)?)?;
    module.add_function(wrap_pyfunction!(list_models, module)?)?;
    module.add_function(wrap_pyfunction!(verify_model, module)?)?;
    module.add_function(wrap_pyfunction!(attach_tokenizer, module)?)?;
    module.add_function(wrap_pyfunction!(probe_runtime, module)?)?;
    module.add_function(wrap_pyfunction!(generate_llama_gguf, module)?)?;
    module.add_function(wrap_pyfunction!(generate_registered_gguf, module)?)?;
    module.add_function(wrap_pyfunction!(generate_chat_registered_gguf, module)?)?;
    module.add_function(wrap_pyfunction!(
        generate_chat_stream_registered_gguf,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(save_prompt_snapshot, module)?)?;
    module.add_function(wrap_pyfunction!(unload_models, module)?)?;
    module.add_function(wrap_pyfunction!(profiling_snapshot, module)?)?;
    module.add_function(wrap_pyfunction!(gpu_info, module)?)?;
    module.add_function(wrap_pyfunction!(_probe_child, module)?)?;
    Ok(())
}
