# rust_ai_serving_engine

> **A Rust-based local AI model serving engine**
>
> It moves a GGUF model downloaded from Hugging Face through `register -> verify integrity -> load -> infer -> serve over an OpenAI-compatible API`.
> The local model experience offered by Ollama, llama.cpp, and LM Studio is reimplemented here
> as a **pure-Rust single binary plus a one-line Python import**.

This document is the engine's **complete developer manual**. It covers the design principles, the public API, the supported models,
chat templates and generation control, HTTP/CLI/Python usage, service integration, how to add a new architecture, and the build/test procedures.

[Key reference papers]

1. Attention Is All You Need (the origin of the Transformer architecture): https://arxiv.org/abs/1706.03762
2. LLaMA: Open and Efficient Foundation Language Models (the Llama-family decoder architecture): https://arxiv.org/abs/2302.13971
3. Efficiently Scaling Transformer Inference (the origin of the model that decomposes inference into prefill and decode phases and analyzes performance by compute and memory-bandwidth bounds; the theoretical basis for RASE_PROFILE phase profiling): https://arxiv.org/abs/2211.05102
4. The Case for 4-bit Precision: k-bit Inference Scaling Laws (the basis for 4-bit quantized inference): https://arxiv.org/abs/2212.09720
5. Efficient Memory Management for Large Language Model Serving with PagedAttention (LLM serving and KV cache management): https://arxiv.org/abs/2309.06180

---

## Table of Contents

1. [Core Features](#1-core-features)
2. [Quick Start](#2-quick-start)
3. [Installation and Cargo Features](#3-installation-and-cargo-features)
4. [Architecture](#4-architecture)
5. [Model Manifest and Registry](#5-model-manifest-and-registry)
6. [Public API Reference](#6-public-api-reference)
7. [Supported Models](#7-supported-models)
8. [Chat Templates and Generation Control](#8-chat-templates-and-generation-control)
9. [HTTP API (OpenAI-compatible)](#9-http-api-openai-compatible)
10. [CLI Tools](#10-cli-tools)
11. [Python Binding (PyO3)](#11-python-binding-pyo3)
12. [Embedding into a Service Pipeline](#12-embedding-into-a-service-pipeline)
13. [Adding a New Model Architecture](#13-adding-a-new-model-architecture)
14. [Build, Features, and Tests](#14-build-features-and-tests)
15. [Directory Structure](#15-directory-structure)
16. [License and Model Responsibility](#16-license-and-model-responsibility)
17. [Changelog](#17-changelog)

---

## 1. Core Features

The most underrated part of running a local large language model (LLM) is the **model lifecycle and the serving contract**.
No matter how good the inference kernel is, if "which file is an executable model, what is loaded in memory right now,
and whether the same input yields the same output" is not managed, local AI turns into an irreproducible toy.
Instead of writing a new inference kernel, this engine aims to be the **runtime framework** that owns the systems engineering above and below the kernel.

| Principle | Meaning |
|---|---|
| **Assemble the kernels, own the state** | Tensor operations and quantized matmuls come from Candle, Hugging Face's Rust framework, and from ACE ([rust_adaptive_compute_engine](https://github.com/arabangoo/rust_adaptive_compute_engine)), our own library of CPU and GPU kernels. What the engine writes itself is what decides how a local model feels in use: the Qwen3 forward pass, the KV storage and the attention kernel that reads it, prompt reuse, and the model lifecycle. |
| **Use the GPU that is already there** | Long prompts of Qwen3 models run on the GPU, including the one built into most laptop processors, over Vulkan, Direct3D 12 or Metal. There is nothing to install or configure, and without a usable GPU everything runs on the CPU (see [GPU prompt evaluation](#gpu-prompt-evaluation-rase_gpu)). |
| **Never evaluate the same prompt twice** | The keys and values of recent conversations stay in memory. A prompt that continues one of them, or starts with the same system prompt or document, evaluates only its new tokens. A long prefix can also be stored on disk and picked up by a later process (see [Prompt reuse and snapshots](#prompt-reuse-and-snapshots)). |
| **Small memory footprint** | Weights are memory-mapped and shared by all conversations, the embedding table is read in quantized form, keys and values are stored once in half precision, and long prompts are evaluated in chunks of 512 tokens. |
| **The manifest is the contract** | A model file is only executable through a TOML manifest that records its SHA-256 hash, architecture, tokenizer, and chat template. It separates "an executable model" from "just a big file". |
| **Deterministic generation** | The same model, prompt, seed, and sampling settings produce the same output. Pass an explicit `seed` (or `temperature = 0`) to make regression testing possible; without a seed each request draws a fresh one. |
| **Load once, reuse continuously** | A process-global session cache performs hash verification and model loading only on the first call. It does not re-read several GB per request. |
| **Pure Rust, zero external runtime** | This is not a wrapper around C++ llama.cpp. It runs as a single binary with no Python, Node.js, or external process, and Python attaches as a PyO3 extension module. |

### What is the same as Ollama, and what is different

The user-experience goal is the same: get a model, register it, and chat locally. The implementation philosophy differs.

- Ollama is a Go server wrapping llama.cpp (C++). This engine is **Rust across every layer**, so it is assembled
  type-safely in a single Cargo workspace, and the library, CLI, and Python extension share the same core.
- Model management is an **explicit manifest** rather than an implicit cache. Weight and tokenizer hashes are recorded,
  integrity is verified before load, and the cache is invalidated automatically when a file changes.
- Embedding is a first-class scenario. Without starting a separate server, you can run inference directly
  **inside the host service process** as a Rust crate or a Python module.

---

## 2. Quick Start

All three surfaces (CLI server, Python, Rust) follow the same flow: get a model, register it, attach a tokenizer, and generate.

### CLI: from pulling a model to an OpenAI-compatible server

```bash
cargo build --release

# 1) Download weights + tokenizer.json from Hugging Face and register as an executable bundle
./target/release/rust-ai-serving-engine model pull \
  --repo unsloth/Qwen3-4B-Instruct-2507-GGUF \
  --file Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --id qwen3-4b \
  --architecture qwen3 \
  --tokenizer-repo Qwen/Qwen3-4B-Instruct-2507 \
  --tokenizer-file tokenizer.json

# 2) Start the OpenAI-compatible server
./target/release/rust-ai-serving-engine serve --port 8080
```

```bash
# 3) Chat with any OpenAI client (streaming with "stream": true)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-4b", "messages": [{"role": "user", "content": "Hello?"}]}'
```

### Python

```python
import rust_ai_serving_engine as engine

# Register (once): download weights + link a local tokenizer.json
engine.pull_model("./models", "unsloth/Qwen3-4B-Instruct-2507-GGUF",
                  "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "qwen3-4b", architecture="qwen3")
engine.attach_tokenizer("./models", "qwen3-4b", "./tokenizer.json")

# Chat: chat template and stop token applied automatically, model stays resident in the process cache
answer = engine.generate_chat_registered_gguf(
    "./models", "qwen3-4b",
    [{"role": "user", "content": "Introduce yourself in one sentence."}],
    max_tokens=64,
)
print(answer)
```

### Rust library

```rust
use rust_ai_serving_engine_core::{DevicePreference, GenerationConfig, ModelRegistry};
use rust_ai_serving_engine_models::{ChatMessage, SessionCache};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Lets the GPU self-test run in a copy of this program (section 8)
    rust_ai_serving_engine_models::gpu::probe_hook();

    let registry = ModelRegistry::open("./models")?;
    let cache = SessionCache::new();

    // First call: hash verification + load / afterwards: reuse the memory-resident session
    let session = cache.get_or_load(&registry, "qwen3-4b", DevicePreference::Auto)?;
    let prompt = session.chat_prompt(&[ChatMessage {
        role: "user".into(),
        content: "What is the capital of France?".into(),
    }])?;

    let config = GenerationConfig::default();
    let output = session.generate(
        &prompt,
        &config,
        &[],          // stop strings
        || false,     // polled between prompt chunks and tokens; true cancels
        |delta| {     // every printable fragment; false cancels
            print!("{delta}");
            true
        },
    )?;
    println!("\n{} ({} of {} prompt tokens reused)",
        output.finish_reason.as_str(), output.cached_tokens, output.prompt_tokens);
    Ok(())
}
```

---

## 3. Installation and Cargo Features

In a Rust project's `Cargo.toml`:

```toml
[dependencies]
rust-ai-serving-engine-core = { git = "https://github.com/arabangoo/rust_ai_serving_engine" }
rust-ai-serving-engine-models = { git = "https://github.com/arabangoo/rust_ai_serving_engine" }
```

### Workspace crates

| Crate | Role | Key dependencies |
|---|---|---|
| `rust_ai_serving_engine_core` | Manifest, registry, generation loop, sampler, device selection, error contract | `candle-core`, `hf-hub`, `sha2` |
| `rust_ai_serving_engine_models` | Qwen3 forward pass, KV storage and attention, GGUF loading, Llama decoder, tokenizer, chat templates, text generation, sessions, snapshots, GPU prompt evaluation | `candle-transformers`, `rust_adaptive_compute_engine`, `tokenizers`, `minijinja` |
| `rust_ai_serving_engine_api` | OpenAI-compatible HTTP API and SSE streaming | `axum`, `tokio` |
| `rust_ai_serving_engine_cli` | `model`, `runtime`, `serve`, `snapshot`, `bench` command line (binary name `rust-ai-serving-engine`) | `clap` |
| `rust_ai_serving_engine_python` | PyO3 extension module (module name `rust_ai_serving_engine`) | `pyo3` (abi3) |

### Feature list

| Feature | Crate | Enables | Notes |
|---|---|---|---|
| **`cpu`** | core, models | CPU execution (enabled by default) | Pure Rust, no external runtime |
| `cuda` | core, models | NVIDIA GPU execution path | Forwards `candle-core/cuda` |
| `metal` | core, models | Apple Silicon GPU execution path | Forwards `candle-core/metal` |
| **`python`** | python | PyO3 cdylib binding | Enabled automatically by maturin |

> `cuda` and `metal` run the whole model on that device through Candle. The GPU prompt evaluation of
> [section 8](#gpu-prompt-evaluation-rase_gpu) is separate, needs no feature, and is part of every build.
>
> The default build requires no external shared library: a graphics driver is used if the system has one. With just the model file and a single binary,
> it runs in offline and air-gapped environments (Hugging Face download is only needed when using `model pull`).

---

## 4. Architecture

```text
request (HTTP/CLI/Python)
  -> registry: look up the manifest (architecture, tokenizer, template, hash)
  -> session cache: hash verification + map the weights, only once
  -> render the chat template -> tokenize
  -> wait for a generation slot (RASE_PARALLEL, in arrival order)
  -> pick the conversation or snapshot sharing the longest prefix
  -> prefill: evaluate the remaining prompt tokens, 512 at a time (cancellation check in between),
     on the GPU if the model uses one
  -> decode: sample a token -> evaluate it, repeat (stop token, stop string, cancellation check)
  -> text fragment -> send an SSE delta or assemble the completed text
  -> keep the conversation state for the next request
```

The heart of it is the **separation of contracts**. `core` contains no inference backend; it only defines the manifest, the generation loop, and the traits.
`models` is the Candle implementation of that contract. HTTP, CLI, and Python are just three surfaces over the same `models`
and call the same `ModelSession::generate`.

- **Register**: [`ModelRegistry`](#61-modelregistry-core) hashes the weights and writes the TOML manifest atomically.
- **Load**: [`SessionCache`](#63-modelsession-and-sessioncache-models) reuses the memory-resident session when the manifest hash matches, and verifies and reloads when it differs.
- **Generate**: `ModelSession::generate` turns tokens into text on top of the architecture-neutral loop
  [`generate_with`](#62-generation-contract-core).
- **Weights and state are separate**: `Qwen3Model` is immutable and shared; everything a conversation adds lives in a
  `SequenceState`. A session therefore keeps several conversations at once, and branching one off a shared beginning copies
  almost nothing (KV chunks are shared until written).
- **Two sets of layers, one contract**: a Qwen3 model runs its transformer layers either on Candle's kernels or, with a
  usable GPU, on ACE, which compiles each layer into one kernel for the GPU and one for the CPU over the same keys and
  values. The choice is made when the model loads. Prompt reuse, snapshots and cancellation work the same on both.
- **Admission**: `RASE_PARALLEL` generations run at a time (default 1, because CPU decoding is bound by memory bandwidth);
  the others wait in arrival order and can be cancelled while waiting.

---

## 5. Model Manifest and Registry

A model store is a single folder. Under `manifests/`, one TOML file is written per model.

```toml
id = "qwen3-4b"
kind = "generator"                 # generator | embedding
format = "gguf"                    # gguf | safetensors
weights = "<absolute path to the weight file>"
sha256 = "<weight SHA-256>"
tokenizer = "<absolute path to tokenizer.json>"
tokenizer_sha256 = "<tokenizer SHA-256>"
architecture = "qwen3"
context_length = 262144
chat_template = "chatml"           # chatml | llama3 | mistral (defaults to the architecture default if omitted)
```

The manifest is the contract that distinguishes an executable model from a plain file:

- **Integrity**: `verify` recomputes the SHA-256 of the weights and tokenizer and compares against the manifest.
  The session cache runs the same check at load time, and if the hash has changed it discards the cache and reloads.
- **Executable conditions**: generation requires three things, `format = "gguf"` + `architecture` + `tokenizer`.
  If any is missing, the load stage states exactly what is absent and refuses.
- **Weight file location**: `model pull` points the manifest at the file it downloaded into the Hugging Face cache.
  Clearing the cache means the model must be downloaded again. For a model you want to keep, move it to a folder of your choice and register it with `model import`.

---

## 6. Public API Reference

### 6.1 `ModelRegistry` (core)

```rust
ModelRegistry::open(root) -> Result<Self>          // open the store folder (create if absent)

fn import_local(&self, id, weights, kind: ModelKind,
                architecture: Option<String>, context_length: Option<u32>,
                chat_template: Option<String>) -> Result<ImportedModel>
fn attach_tokenizer(&self, id, tokenizer_path) -> Result<ModelManifest>
fn get(&self, id) -> Result<ModelManifest>         // look up the manifest (no hash recompute)
fn list(&self) -> Result<Vec<ModelManifest>>       // list sorted by id
fn verify(&self, id) -> Result<ModelManifest>      // re-verify the weight and tokenizer hashes
```

`HuggingFaceHub::download(repo, file) -> Result<PathBuf>` downloads a public file from the Hugging Face Hub
into the managed cache (core, based on `hf-hub`).

### 6.2 Generation Contract (core)

```rust
/// The architecture-neutral decoder contract implemented by a loaded model.
pub trait TokenDecoder: Send {
    fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>>;  // init the KV cache + first logits
    fn decode(&mut self, token: u32) -> Result<Vec<f32>>;       // evaluate one token -> next logits
    fn eos_token(&self) -> Option<u32> { None }                 // the stop token declared by the model file
    fn context_length(&self) -> Option<usize> { None }          // positions the model can address
    // Prefill that gives up (Ok(None)) when `cancelled` returns true; the default polls once.
    fn prefill_cancellable(&mut self, prompt, cancelled) -> Result<Option<Vec<f32>>>;
    fn cached_prompt_tokens(&self) -> usize { 0 }               // prompt tokens the last prefill did not evaluate
    fn reset(&mut self) {}                                      // forget everything evaluated so far
}

pub struct GenerationConfig {
    pub max_tokens: usize,        // default 256
    pub temperature: f32,         // default 0.7 (0.0 = greedy selection)
    pub top_k: Option<usize>,     // default Some(40)
    pub top_p: Option<f32>,       // nucleus sampling, default off
    pub min_p: Option<f32>,       // drop tokens below this fraction of the best one, default off
    pub repetition_penalty: f32,  // over the last 64 prompt and generated tokens, 1.0 = off
    pub presence_penalty: f32,    // over generated tokens, 0.0 = off
    pub frequency_penalty: f32,   // over generated tokens, per occurrence, 0.0 = off
    pub seed: u64,                // the same seed gives the same output; random_seed() draws a fresh one
    pub stop_tokens: Vec<u32>,    // generation stops immediately when this token appears
}

// Completion-style generation: aborts when the cancel callback returns true
generate(decoder, prompt, &config, cancelled) -> Result<GenerationResult>

// For streaming: on_token is called per token, and returning false stops decoding
generate_with(decoder, prompt, &config, cancelled, on_token) -> Result<GenerationResult>
// Both work on tokens. For text, use ModelSession::generate (6.3).

pub struct GenerationResult { pub tokens: Vec<u32>, pub stop_reason: GenerationStopReason }
pub enum GenerationStopReason { MaxTokens, StopToken, Cancelled }
```

### 6.3 `ModelSession` and `SessionCache` (models)

```rust
/// One loaded model. Every method takes &self; share it with an Arc.
pub struct ModelSession {
    pub tokenizer: LocalTokenizer,
    pub eos_token: Option<u32>,
    pub chat_template: Option<ChatTemplate>,
    /* weights, recent conversations, admission */
}
ModelSession::load(&manifest, &runtime) -> Result<Self>
ModelSession::load_with(&manifest, &runtime, SessionOptions, snapshot_folder: Option<PathBuf>) -> Result<Self>

fn chat_prompt(&self, messages) -> Result<Vec<u32>>   // render the template and tokenize
fn chat_prefix(&self, messages) -> Result<Vec<u32>>   // the same without opening the assistant turn
fn generate(&self, prompt, &config, stop_strings, cancelled, on_text) -> Result<GenerationOutput>
fn save_snapshot(&self, name, prefix) -> Result<SnapshotInfo>
fn with_decoder(&self, prompt, cancelled, work) -> Result<Option<T>>   // token-level access
fn gpu_status(&self) -> String                        // "active: ...", "fallback(...): ..." or "inactive: <reason>"

pub struct GenerationOutput {
    pub text: String,
    pub finish_reason: FinishReason,   // Stop | Length | Cancelled
    pub prompt_tokens: usize,
    pub cached_tokens: usize,          // prompt tokens reused instead of evaluated
    pub completion_tokens: usize,
}

/// Process-global session cache. Key = store + model id + device.
SessionCache::new() -> Self
fn get_or_load(&self, registry, id, device: DevicePreference) -> Result<Arc<ModelSession>>
fn clear(&self)                            // unload everything (free memory)
```

### 6.4 Decoder and Tokenizer (models)

```rust
// Select a GGUF decoder by the registered architecture name
load_gguf_decoder(architecture, weights, &runtime) -> Result<Box<dyn TokenDecoder>>

LlamaGgufDecoder::load(path, &runtime) -> Result<Self>   // Llama/Mistral-compatible GGUF
Qwen3GgufDecoder::load(path, &runtime) -> Result<Self>   // Qwen3-compatible GGUF

// Several sequences over one set of weights
let model = Qwen3Model::load(&mut GgufFile::open(path)?, &device, KvDtype::F16)?;
let mut state = model.new_state();
let logits = model.forward(&mut state, &tokens, true)?;  // state.truncate(n), state.clone() to branch
// The same with prompts on the GPU if there is a usable one (section 8)
let model = Qwen3Model::load_with(&mut gguf, &device, KvDtype::F16, gpu::Accelerator::shared())?;
model.gpu_status();

LocalTokenizer::from_file(path) -> Result<Self>           // Hugging Face tokenizer.json
fn encode(&self, text, add_special_tokens: bool) -> Result<Vec<u32>>
fn decode(&self, tokens, skip_special_tokens: bool) -> Result<String>
```

### 6.5 Device Selection (core)

```rust
pub enum DevicePreference { Auto, Cpu, Cuda, Metal }   // Auto = CUDA -> Metal -> CPU fallback

RuntimeDevice::select(preference) -> Result<RuntimeDevice>
fn smoke_test(&self) -> Result<()>     // confirm the backend works with a real tensor op
fn is_accelerated(&self) -> bool
fn is_cpu_only(&self) -> bool          // Cpu was asked for; after Auto, prompts may still use a GPU (section 8)
```

### 6.6 Error Types (core)

```rust
pub enum EngineError {
    InvalidModelId(String), UnsupportedFormat(String), UnsupportedArchitecture(String),
    ModelNotFound(String), ModelFileNotFound(String),
    IntegrityMismatch { id, expected, actual },
    BackendUnavailable(String), Candle(String), Tokenizer(String), HuggingFaceHub(String),
    InvalidGenerationConfig(String), InvalidLogits,
    Io(std::io::Error), TomlSerialize(..), TomlDeserialize(..),
}
```

> Load failures are distinguished by cause. A corrupt file, a hash mismatch, an unsupported architecture, and a missing backend
> are each reported as a different error, so the caller can pass "why it failed" straight through to the user.

---

## 7. Supported Models

The execution format is GGUF quantized models, and the architecture name selects the decoder.

| Architecture (`--architecture`) | Decoder | Representative models |
|---|---|---|
| `qwen3` | `Qwen3Model` (this crate) | Qwen3-1.7B, Qwen3-4B-Instruct-2507. Verified end to end with real models: chat completion, SSE streaming, Korean multi-byte characters, and session-cache reuse. On a 4-core laptop with its integrated GPU (i7-1195G7, Q4_K_M, 512-token prompt) `bench` measures 1.7B: prompt 360 tokens/s, generation 23 tokens/s; 4B: 160 and 11 tokens/s. See [section 8](#gpu-prompt-evaluation-rase_gpu) for the CPU alone. |
| `llama` `llama2` `llama3` `mistral` `mixtral` | `LlamaGgufDecoder` (Candle quantized_llama) | Llama 2/3, Mistral, Mixtral instruct family |

Operational notes:

- **Unsupported architectures are refused with a clear error instead of wrong output.** `qwen2` returns an error
  guiding you to use a Qwen3 GGUF, and `phi` returns an error stating why it is excluded. Safetensors can be registered and
  hash-verified in the registry, but execution runs on GGUF.
- **Qwen3 hybrid (thinking) models are handled with `/no_think`.** The Qwen3 base editions (0.6B, 1.7B, and so on) are hybrid
  models that emit a `<think>` reasoning block before answering. For CPU serving, the standard approach is to disable reasoning
  by adding Qwen's official soft switch `/no_think` to the system prompt, and this is how the Qwen3-1.7B production run was
  validated. However, **the engine does not filter `<think>` blocks out of the answer, so handling any residual tags is the
  caller's responsibility.** Even in the `/no_think` state, variants such as an empty block (`<think></think>`), a `</think>`
  with no opening tag, or a duplicated closing tag are observed at the head of the stream, so a caller-side filter is needed.
  The thinking-removed instruct variants (Qwen3-4B-Instruct-2507 and similar) work without such
  handling (verified).
- **One generation at a time by default.** Conversations share the weights and each keeps its own state, but generations of
  one model take turns unless `RASE_PARALLEL` is raised. Different models generate concurrently. Large multi-user batching is a
  non-goal of this engine (that is vLLM's domain).
- **Prompt reuse, snapshots, memory mapping, half-precision KV and GPU prompt evaluation apply to Qwen3.** The Llama path still runs on Candle's
  decoder, which owns its weights and cache: one conversation at a time, evaluated from the start for every request.
- **Do not rewrite a model file in place while it is loaded.** It is memory-mapped. Windows refuses such writes; elsewhere
  replace the file by renaming a new one over it. `RASE_MMAP=0` reads weights into memory instead.
- **The tokenizer uses an external `tokenizer.json`.** If a quantized GGUF repository has no tokenizer.json, download it from the
  original model repository and attach it (`model pull --tokenizer-repo` handles this in one step).

---

## 8. Chat Templates and Generation Control

An instruct model works correctly only when the conversation markup used during training is reproduced exactly. The engine renders
a list of conversation messages into the per-model markup and ends generation automatically at the stop token.

### Template selection rules

1. If the manifest's `chat_template` value (`chatml` | `llama3` | `mistral`) is present, use it.
2. Otherwise use the Jinja template embedded in the GGUF file (`tokenizer.chat_template`), rendered the way Hugging Face
   does it, including Python string methods. A template that does not compile is skipped.
3. Otherwise use the architecture default: `qwen3` -> ChatML, `llama3` -> Llama3, `llama`/`llama2`/`mistral`/`mixtral` -> Mistral `[INST]`.
4. If none applies, the chat request is refused (the completion API works without a template).

An embedded template can reject messages (for example an unknown role); that is reported as a request error (400).
Tool definitions are not passed to templates yet.

| Template | Markup | Target |
|---|---|---|
| `chatml` | `<|im_start|>role ... <|im_end|>` | Qwen family, many ChatML fine-tunes |
| `llama3` | `<|start_header_id|>role<|end_header_id|> ... <|eot_id|>` | Llama 3 instruct |
| `mistral` | `<s>[INST] ... [/INST]` (system is merged into the following user turn) | Mistral/Llama 2 instruct |

Because the template writes the special tokens directly, the chat prompt is encoded without the tokenizer's automatic special tokens.

### Automatic stop at the end-of-sequence (EOS) token

The `tokenizer.ggml.eos_token_id` from the GGUF metadata is read at load time, and the HTTP and Python chat surfaces
add it to the stop tokens automatically. The user does not need to know the token id.

### stop strings

The OpenAI-compatible `stop` (a single string or an array) is supported. When a stop string appears in the generated text,
only the text up to just before it is returned and generation ends. In streaming, only text that could still become a stop
string is held back, so **a stop string that straddles a chunk boundary does not leak to the client either.**

### Sampling

- `temperature = 0.0`: deterministic greedy selection (for regression testing)
- `temperature > 0` + `top_k`: probability sampling driven by `seed`. The same seed gives the same output. When the HTTP or Python caller omits `seed`, a random one is drawn per request (before 0.1.7 the default was `0`, so every unseeded request repeated the same text)
- `top_p` and `min_p` cut the unlikely tail after `top_k`; `repetition_penalty`, `presence_penalty` and `frequency_penalty`
  apply to the logits before anything else, also with `temperature = 0.0`
- When a multi-byte character (such as Korean) straddles a token boundary, emission is deferred until it is complete, so a broken character never goes out on the stream

### Prompt reuse and snapshots

Evaluating a prompt is the slow part of answering on a CPU, and prompts repeat: every turn of a chat resends the conversation,
and questions about a document resend the document. For Qwen3 models the engine keeps what it has already evaluated.

- **In memory, automatic.** After a request, its state stays with the session. The next prompt continues from the longest
  shared prefix, token by token. If it only shares the beginning with a conversation, it branches off and the original stays.
  `usage.prompt_tokens_details.cached_tokens` in the HTTP response shows how many tokens were reused.
- **On disk, explicit.** `snapshot` (CLI) or `save_prompt_snapshot` (Python) evaluates a prefix once and writes its state to
  `<store>/snapshots/<model id>/<name>.kv`. Any process using that store loads it when a prompt starts with it and memory
  holds nothing better. A snapshot belongs to one weights hash and `RASE_KV_DTYPE`, is checksummed, and is ignored when it
  does not match or is damaged. Delete the file to remove it.

```bash
rust-ai-serving-engine snapshot --id qwen3-4b --name manual --system-file ./manual.txt
# Chats whose system message is exactly that file now evaluate only the question.
```

| Variable | Default | Meaning |
|---|---|---|
| `RASE_PROMPT_CACHE` | 1 | `0` turns reuse off, in memory and from snapshots |
| `RASE_KV_SEQUENCES` | 4 | idle conversations kept per model |
| `RASE_KV_BUDGET_MB` | 1024 | memory for idle conversations; the latest is always kept |
| `RASE_KV_DTYPE` | `f16` | `f32` stores keys and values in full precision at twice the memory |
| `RASE_PARALLEL` | 1 | generations running at once per model |
| `RASE_MMAP` | 1 | `0` reads weights into memory instead of mapping the file |

Two things to know. Reused and freshly evaluated prompts give the same logits only up to rounding, so a sampled answer can
differ between the two; turn reuse off when bit-identical runs matter. And reuse makes a prompt answer faster when someone
asked something with the same beginning before, which is observable: do not share one server between users who must not learn
that. A snapshot file contains the prompt in readable form (as token ids); protect it like the document itself.

### GPU prompt evaluation (RASE_GPU)

Evaluating a prompt is matrix work that suits a GPU, even one that shares the memory of a laptop processor. For Qwen3 models
the engine hands whole transformer layers (attention with its keys and values, feed-forward, and the norms) to ACE
([rust_adaptive_compute_engine](https://github.com/arabangoo/rust_adaptive_compute_engine)). Prompts run on the GPU over
Vulkan, Direct3D 12 or Metal. Generated tokens run on the CPU kernels of ACE: a single token is bound by memory bandwidth,
which an integrated GPU shares with the CPU.

| i7-1195G7 with Iris Xe graphics, Q4_K_M | CPU only | With the GPU |
|---|---|---|
| 1.7B, first token after 128 / 512 prompt tokens | 1.5 s / 5.2 s | 0.5 s / 1.4 s |
| 4B, first token after 128 / 512 prompt tokens | 3.3 s / 12.8 s | 1.0 s / 3.2 s |
| Generation after 512 prompt tokens, 1.7B / 4B | 20 / 8.7 tokens/s | 23 / 11 tokens/s |
| Loading, 1.7B / 4B | 1.7 s / 2.6 s | 3.5 s / 5.2 s |
| Committed memory after a 1,024-token prompt, 1.7B / 4B | 1.2 / 3.0 GiB | 2.2 / 4.9 GiB |

Measured with `bench` on a 4-core laptop on AC power, in alternating runs with pauses. The CPU column leaves out the first
prompt after loading, which takes longer because the weights are prepared then. The laptop throttles when it is hot: a GPU run
right after a long CPU run took more than twice as long.

It is used without configuration when all of these hold; otherwise the model runs on the CPU as before:

- The device is `auto` and the model does not run on CUDA or Metal through Candle. `--device cpu` never uses the GPU.
- The processor is x86-64. Elsewhere the CPU kernels of ACE are not vectorized, which would slow down generation.
- The GPU passes the self-test of ACE. It runs in a child process, so a driver that crashes cannot take the engine down, and
  is repeated only after an update of the driver or the engine. Software renderers are excluded.
- On Linux, a Vulkan driver and the loader `libvulkan.so.1` are installed. Minimal container images have neither.
- The weights are Q4_K, Q6_K or F32 (as in Q4_K_M files), and `RASE_KV_DTYPE` is `f16`.
- The GPU is faster than the CPU on the layers of this model for a prompt of at most 512 tokens. This is measured while
  loading, and it sets the prompt length from which the GPU is used.

| `RASE_GPU` | Effect |
|---|---|
| unset | Use the GPU if it passes the test and is faster |
| `0` | Never use the GPU |
| `1` | Skip the comparison with the CPU and the processor check; the self-test still has to pass |

`runtime probe`, `bench` and the Python function `gpu_info()` show the outcome: `active: <adapter>`, or `inactive:` followed by the
reason. Things to know:

- **Memory.** The weights are held a second time for the GPU: about 1 GiB more for the 1.7B and 2 GiB more for the
  4B model above. An integrated GPU takes this from main memory. If the GPU has too little memory, the remaining layers stay on
  the CPU. About 0.5 GiB stays with the graphics driver after the models are unloaded.
- **Loading** takes two to three seconds longer. The first load on a machine adds a few seconds for the self-test.
- **Rounding.** The two kinds of kernels round differently, so the same request can give a different answer with and without
  the GPU, also at `temperature = 0`. No loss of quality was measurable: at 192 places in a text of
  12,288 tokens the 1.7B model predicts the next token with a mean loss of 2.364 with the GPU and 2.354 without, a difference
  of 0.010 with a standard error of 0.026. The prompt length from which the GPU is used is measured once per load and fixed
  after that, so with prompt reuse off a loaded model repeats itself bit for bit, whatever the thread count. Set `RASE_GPU=0` if answers have to match between machines
  or restarts.
- **Failures.** If the GPU is lost while running, the layer is computed again on the CPU and the process stays on the CPU. The
  request succeeds and the status changes to `fallback(runtime-failure): <adapter>`.
- **Rust programs** have to call `rust_ai_serving_engine_models::gpu::probe_hook()` as the first statement of `main`. The
  self-test starts the program a second time, and this call is where that copy does its work and exits. Without it the GPU stays
  inactive. The CLI and the Python module do this themselves. A program that embeds or bundles Python has no interpreter to
  start, so there the GPU stays inactive too.

### Decode thread policy (CANDLE_NUM_THREADS)

Quantized matmuls and attention run over a pool sized by `CANDLE_NUM_THREADS`, on Candle and on ACE. On a hybrid CPU (a mix of performance cores, efficiency cores, and low-power efficiency
cores), every barrier waits for the slowest core, so the default of using all cores actually halves decode throughput
(measured on a 16-core Core Ultra 7 255H: Qwen3-4B decode at 16 threads 10 tok/s, 12 threads 20 tok/s. The cliff appears
at the point where the low-power cores enter the pool).

The engine applies the following defaults at startup: the CLI does it at the top of `main` before any thread exists, and the Python module does it at import. On Windows the first model load applies them too. A Rust embedder on Linux or macOS calls `threading::init_decode_thread_default()` (an `unsafe fn`, because writing the process environment is only sound while no other thread touches it) from single-threaded startup, or sets `CANDLE_NUM_THREADS` itself:

- If `CANDLE_NUM_THREADS` is already set, it is respected as is (the default is not applied)
- If unset and there are 12 or more physical cores, it is set to `physical cores - 4`. Because decode is memory-bandwidth
  bound and saturates below the core count, the loss from this cap is small on a homogeneous many-core CPU and the
  straggler penalty disappears on a hybrid CPU
- Below 12 physical cores it is left untouched

Thread count only changes the work partition, and the per-output-element computation is the same, so output under the same
seed is identical regardless of thread count.

---

## 9. HTTP API (OpenAI-compatible)

Start it with the `serve` command. The default binding is `127.0.0.1:8080` (local only; external exposure is the user's responsibility).

| Path | Method | Role |
|---|---|---|
| `/health` | GET | Process liveness check |
| `/v1/models` | GET | List of registered models (OpenAI list format) |
| `/v1/models/{id}` | GET | Check that a model exists |
| `/v1/completions` | POST | Prompt completion (non-streaming) |
| `/v1/chat/completions` | POST | Chat completion: SSE token streaming when `stream: true` |

### Chat completion

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-4b",
    "messages": [
      {"role": "system", "content": "You are a concise assistant."},
      {"role": "user", "content": "What is the capital of France?"}
    ],
    "max_tokens": 64,
    "temperature": 0.0,
    "stop": ["\n\n"]
  }'
```

The response is in OpenAI `chat.completion` format: `choices[0].message.content`, `finish_reason` (`stop` | `length`), and `usage` token counts, including
`prompt_tokens_details.cached_tokens`.

### SSE streaming

With `"stream": true`, it streams OpenAI `chat.completion.chunk` as `text/event-stream`.
The first chunk carries the role, later chunks carry `delta.content`, the last chunk carries `finish_reason`, and the terminator is `data: [DONE]`.
If the client disconnects, streaming or not, the server stops at the next token or prompt chunk, or leaves the queue.

```bash
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-4b", "messages": [{"role": "user", "content": "Count to 5."}], "stream": true}'
```

### Request parameters

| Parameter | Type | Default | Notes |
|---|---|---|---|
| `model` | string | required | a registered model id |
| `messages` / `prompt` | array / string | required | chat / completion |
| `max_tokens` | int | 256 | clamped to what still fits in the model context; a prompt that fills the context is rejected with 400 |
| `temperature` | float | 0.7 | 0.0 = deterministic |
| `top_k` | int | 40 | extension beyond the OpenAI standard |
| `top_p` | float | off | nucleus sampling, (0, 1] |
| `min_p` | float | off | extension; keep tokens at least this fraction as likely as the best one |
| `repetition_penalty` | float | 1.0 | extension; over the last 64 tokens |
| `presence_penalty` / `frequency_penalty` | float | 0.0 | over generated tokens |
| `seed` | int | random per request | pass a value for fixed-seed reproduction |
| `stop` | string or array | none | stop string. The stop token is always applied separately |
| `stream` | bool | false | chat completion only |

---

## 10. CLI Tools

The binary name is `rust-ai-serving-engine`, and the model store is `--store <folder>` (default `.rust_ai_serving_engine`).

| Command | Arguments | Action |
|---|---|---|
| `model import` | `<path>` `--id` `[--kind]` `[--architecture]` `[--context-length]` `[--chat-template]` | Register a local GGUF/Safetensors with its hash |
| `model pull` | `--repo --file --id` `[--architecture]` `[--chat-template]` `[--tokenizer-repo --tokenizer-file]` | Download from Hugging Face and register. Given the tokenizer options, it downloads and links automatically |
| `model attach-tokenizer` | `<id>` `--tokenizer <path>` | Link a local tokenizer.json to a registered model |
| `model list` | | List registered models |
| `model inspect` | `<id>` | Print the manifest TOML |
| `model verify` | `<id>` | Re-verify the weight and tokenizer hashes |
| `runtime probe` | `[--device auto\|cpu\|cuda\|metal]` | Device selection, a real tensor-op smoke test, and whether prompts can use a GPU |
| `serve` | `[--host]` `[--port]` `[--device]` | Start the OpenAI-compatible API server |
| `snapshot` | `--id` `--name` `--system-file \| --prompt-file` `[--device]` | Evaluate a prompt beginning once and store it (see [Prompt reuse and snapshots](#prompt-reuse-and-snapshots)) |
| `bench` | `--id` `[--prompt-tokens 64,256,1024]` `[--gen-tokens 32]` `[--repeats 3]` `[--device]` | Measure load time, prefill and decode tokens per second, and the prefill of a follow-up prompt that shares the prefix (medians), and print JSON, including whether the GPU was used and the top logits after prefill for build-to-build comparison |

```bash
# Register a local file then verify integrity
rust-ai-serving-engine model import ./my-model.gguf --id my-model --architecture llama3
rust-ai-serving-engine model verify my-model

# Check the device
rust-ai-serving-engine runtime probe --device auto
```

---

## 11. Python Binding (PyO3)

Built with **abi3 (stable ABI)**, so it is compatible with Python 3.9 and up as a single wheel. The module name is `rust_ai_serving_engine`.

### Installation

```bash
# After publishing to PyPI: no Rust toolchain needed
pip install rust_ai_serving_engine

# From source (latest main / before publishing): the install machine needs a Rust toolchain
pip install "git+https://github.com/arabangoo/rust_ai_serving_engine"
```

### API

```python
import rust_ai_serving_engine as engine

engine.__version__                                  # e.g. "0.3.0"
engine.probe_runtime(device="auto")                 # device selection + tensor smoke test

# Model lifecycle (store = the model store folder)
engine.pull_model(store, repo, file, id, kind="generator",
                  architecture=None, context_length=None, chat_template=None)
engine.import_model(store, path, id, ...)           # register a local file (same arguments)
engine.attach_tokenizer(store, id, tokenizer_path)
engine.list_models(store)                           # ["qwen3-4b", ...]
engine.inspect_model(store, id)                     # manifest TOML string
engine.verify_model(store, id)                      # re-verify hashes
engine.unload_models()                              # free the entire process cache

# Generation: registered model (resident in the process cache, stop token automatic)
engine.generate_registered_gguf(store, id, prompt, max_tokens=256,
                                temperature=0.7, top_k=40, seed=None,
                                stop_tokens=[], device="auto",
                                top_p=None, min_p=None, repetition_penalty=1.0, stop=[])
# The four arguments of the last line exist on every generate function.

# Chat generation: template applied automatically
engine.generate_chat_registered_gguf(store, id,
    [{"role": "user", "content": "..."}], max_tokens=256, ...)

# Chat streaming: the callback is called per text fragment. If it returns False, generation
# stops and the partial text so far is returned (other return values such as None continue).
engine.generate_chat_stream_registered_gguf(store, id, messages, on_delta,
                                            max_tokens=256, ...)

# Evaluate a long beginning once and store it on disk (section 8, prompt snapshots)
engine.save_prompt_snapshot(store, id, "manual",
    messages=[{"role": "system", "content": manual_text}])      # or prompt="..."

# Generation: direct file specification (one-off, without the registry)
engine.generate_llama_gguf(weights_path, tokenizer_path, prompt, ...)

# Performance profiling: forward-pass phase counters (see the "Performance profiling" section below)
engine.profiling_snapshot(reset=True)               # JSON string

# Can prompts run on a GPU (section 8)? "active: <adapter>", "fallback(runtime-failure): <adapter>" or "inactive: <reason>"
engine.gpu_info()
```

### Performance profiling (RASE_PROFILE)

A diagnostic surface that aggregates the per-phase time of the forward pass in nanosecond counters.
It decomposes prefill into "quantized linear GEMM work" and "attention kernel work", and decode into "quantized matvec"
and "fused attention", so you can judge numerically, before writing any code, the upper bound of what kernel optimization
would gain.

- **How to enable**: set the environment variable `RASE_PROFILE=1` before the process starts. It is read only once per
  process, so changing it during a run has no effect. When off (the default) it does not even set up the timers, so the
  inference path cost is zero, and measurement does not affect output (the same seed gives the same output whether on or off).
- **How to read**: `profiling_snapshot(reset=True)` returns all counters as a JSON string.
  `reset=True` zeroes them after reading, so the gap between successive calls is the measurement window.
- **Scope**: the Qwen3 GGUF decoder. With an active GPU the layers are compiled as a whole, so only the totals, the
  `gemm_gpu` counters and the output layer are recorded; `RASE_GPU=0` gives the full breakdown. On other decoders the counters
  stay at 0.

| Counter | Meaning |
|---|---|
| `prefill_calls` / `prefill_tokens` | number of forward calls with sequence length 2 or more / number of prompt tokens processed |
| `prefill_forward_ns` | total wall-clock of prefill forward (from embedding to logits) |
| `gemm_dequant_ns` / `gemm_matmul_ns` | prefill linear layers: one-off dequantization (only types without a packed kernel) / matmul |
| `attn_blocked_ns` / `attn_flash_ns` | prefill attention, including KV storage / unused since 0.2.0, always 0 |
| `decode_steps` / `decode_forward_ns` | number of single-token forwards / wall-clock (for computing decode tok/s) |
| `decode_matvec_ns` / `decode_attn_ns` | decode quantized matvec / fused attention time |
| `gemm_gpu_ns` / `gemm_gpu_calls` | time and number of layer evaluations on the GPU |

```python
import json
import os

os.environ["RASE_PROFILE"] = "1"      # must be before the first inference
import rust_ai_serving_engine as engine

engine.generate_chat_registered_gguf("./models", "qwen3-4b", [...], max_tokens=256)
p = json.loads(engine.profiling_snapshot(reset=True))
prefill = p["prefill_forward_ns"] / 1e9
gemm = (p["gemm_dequant_ns"] + p["gemm_matmul_ns"]) / 1e9
attn = p["attn_blocked_ns"] / 1e9
print(f"prefill {prefill:.1f}s = GEMM {gemm:.1f}s + attention {attn:.1f}s + etc")
print(f"decode {p['decode_steps'] / (p['decode_forward_ns'] / 1e9):.1f} tok/s")
```

Note: `decode_matvec_ns` counts all sequence-length-1 linear calls, so it also includes the last prefill lm_head call
(once per prompt). If decode is several hundred tokens, the error is under 1%.

### Streaming integration recipe

The callback is the raw API. If you need server-sent events (SSE) or a generator, wrap it with a thread and a queue:
the generation loop runs with the GIL released and grabs the GIL only at the moment of the callback, so it runs
naturally alongside the host service. Called from the main thread, a generation also stops on Ctrl-C.

```python
import queue
import threading

def stream_chat(messages):
    """A generator that yields token fragments in order (wires straight into FastAPI StreamingResponse etc.)."""
    q: queue.Queue = queue.Queue()
    done = object()

    def worker():
        try:
            engine.generate_chat_stream_registered_gguf(
                "./models", "qwen3-4b", messages,
                lambda delta: q.put(delta) or True,
            )
        finally:
            q.put(done)

    threading.Thread(target=worker, daemon=True).start()
    while (item := q.get()) is not done:
        yield item
```

### It does not stall the host service: GIL released

Long-running work such as download, hash verification, model load, and token generation all runs in Rust
**with the GIL (Global Interpreter Lock) released**. Even embedded in a host service such as FastAPI or Flask, other
request threads do not stall during generation (a Python heartbeat thread was confirmed to run normally during generation).

### Cache behavior

The first call of a registered-model generation function performs hash verification and load, and later calls reuse the
memory-resident model. If the manifest hash changes (the model file was replaced), it re-verifies and reloads automatically.
To reclaim memory, call `unload_models()`.

---

## 12. Embedding into a Service Pipeline

This engine is not a standalone app but a **core dependency you embed wherever local inference is needed**.
Pick one of the surfaces below according to the host environment.

| Host | Surface | Integration method |
|---|---|---|
| Existing OpenAI client code | HTTP server | Just change `base_url` to local |
| Python service (FastAPI etc.) | Python module | In-process inference with no server |
| Rust service | crate | Use the registry + session cache directly |
| Other languages / batch / orchestration | CLI + HTTP | `serve` as a sidecar |

### 12.1 OpenAI SDK: a one-line base_url swap

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
out = client.chat.completions.create(
    model="qwen3-4b",
    messages=[{"role": "user", "content": "Summarize this: ..."}],
    stream=True,
)
for chunk in out:
    print(chunk.choices[0].delta.content or "", end="")
```

LangChain is the same way: `ChatOpenAI(base_url="http://127.0.0.1:8080/v1", model="qwen3-4b")`.

### 12.2 In-process embedding into a Python service

Run inference directly inside the service without a separate server process. Because the GIL is released,
wrap it with the event loop's `run_in_executor` (or FastAPI's thread pool).

```python
import asyncio
import rust_ai_serving_engine as engine

STORE = "./models"

async def answer(messages: list[dict]) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        lambda: engine.generate_chat_registered_gguf(STORE, "qwen3-4b", messages, max_tokens=256),
    )
```

### 12.3 Embedding into a Rust service

Generation is synchronous and CPU bound, so in an async server (axum etc.) wrap it with `spawn_blocking`.
Sharing `SessionCache` via `Arc` loads the model only once in the process.

```rust
use std::sync::Arc;
use rust_ai_serving_engine_core::{DevicePreference, GenerationConfig, ModelRegistry};
use rust_ai_serving_engine_models::SessionCache;

// First statement of main, for GPU prompt evaluation (section 8)
rust_ai_serving_engine_models::gpu::probe_hook();

// Once at startup
let cache = Arc::new(SessionCache::new());

// Handler
let cache = cache.clone();
let text = tokio::task::spawn_blocking(move || -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let registry = ModelRegistry::open("./models")?;
    let session = cache.get_or_load(&registry, "qwen3-4b", DevicePreference::Auto)?;
    let prompt = session.tokenizer.encode("The capital of France is", true)?;
    let output = session.generate(&prompt, &GenerationConfig::default(), &[], || false, |_| true)?;
    Ok(output.text)
}).await??;
```

If you need a ready-made HTTP surface, you can also compose `rust_ai_serving_engine_api::{router, serve, ApiState}`
straight into your own server.

### 12.4 Other languages / batch: sidecar

In Java, Node, Go, and so on, the simplest approach is to run `serve` as a sidecar process and connect with an OpenAI client.
Being a single binary, you only need to put one executable + a model folder into the container.

---

## 13. Adding a New Model Architecture

A new GGUF architecture attaches in three steps. You do not touch the core generation loop, the API, or the CLI.

1. **Implement the decoder**: implement `TokenDecoder`. Wrapping Candle's quantized model implementation is the basic form.

```rust
use rust_ai_serving_engine_core::{Result, TokenDecoder};

pub struct MyArchDecoder { /* ModelWeights + device + position */ }

impl TokenDecoder for MyArchDecoder {
    fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        // init the KV cache -> forward the whole prompt -> logits at the last position (rank-1 Vec<f32>)
    }
    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        // forward one token (accumulate the KV cache) -> next logits
    }
    fn eos_token(&self) -> Option<u32> { /* the value read from the GGUF metadata */ }
}
```

2. **Register the architecture mapping**: add the architecture name to the match in `load_gguf_decoder`.
   The convention is to refuse an unsupported combination with `UnsupportedArchitecture` instead of producing wrong output.

3. **Wire the chat template**: the template embedded in the GGUF file is used automatically. If a model lacks one and the bundled three are enough, add only a default to `ChatTemplate::for_architecture`,
   and if new markup is needed, add a variant and a render function (rendering is a pure function, so it is pinned by unit tests).

Two contracts to watch: `prefill` must give the result of evaluating the whole prompt from an empty state (anything reused has
to be a true prefix of it, to prevent contamination from the previous conversation),
and logits must be returned as a **rank-1 vector** (if Candle forward gives `(batch, vocab)` rank-2, a squeeze is needed;
this missing step was in fact a fatal bug, caught by a real-model end-to-end test).

---

## 14. Build, Features, and Tests

If you clone this repository, you must build it once with a **Rust toolchain (stable)**.

| Usage | Build command | Output |
|---|---|---|
| CLI + server | `cargo build --release` | `target/release/rust-ai-serving-engine` single binary |
| Python module | `pip install maturin && maturin develop --release` | `import rust_ai_serving_engine` in the current venv |
| Rust library | a `git`/`path` dependency in `Cargo.toml` | linked into another Rust project |

```bash
# Build and test the whole workspace
cargo build --release
cargo test --workspace
cargo test -p rust-ai-serving-engine-models -- --ignored gpu_path   # needs a GPU
cargo clippy --all-targets

# Confirm the Python extension gate compiles
cargo check -p rust-ai-serving-engine-python --features python

# Build the distribution wheel
maturin build --release          # abi3 wheel in dist/
```

The tests need no model file. They cover the generation loop, the sampler (against a full-sort reference), the registry, the
templates, and, on a tiny randomly initialized Qwen3 written to a temporary folder, the whole inference path: attention against
a naive reference, chunked against whole prompts, reused and snapshot prefixes against fresh evaluation, cancellation,
concurrent requests, and streaming of multi-byte text. The session tests run on Candle's kernels and on the CPU kernels of
ACE, and with `--ignored gpu_path` on a real GPU. CI runs those on a software Vulkan driver (`ACE_ALLOW_SOFTWARE=1`).

### Real-model smoke (manual)

After a code change, a real-model regression follows the CLI flow of [Section 2](#2-quick-start) exactly: pull a small GGUF,
start `serve`, and call chat completion (non-streaming and streaming). With `temperature: 0.0` + a fixed `seed`, also confirm
output stability for the same input.

---

## 15. Directory Structure

```text
rust_ai_serving_engine/
  Cargo.toml                              # workspace definition
  pyproject.toml                          # maturin build metadata (PyPI package)
  README.md                               # this document
  crates/
    rust_ai_serving_engine_core/
      src/
        lib.rs                            # crate root, re-exports
        manifest.rs                       # ModelManifest / ModelKind / ModelFormat
        registry.rs                       # ModelRegistry (register, hash, verify, atomic write)
        generation.rs                     # TokenDecoder / GenerationConfig / generate(_with) / sampler
        runtime.rs                        # DevicePreference / RuntimeDevice (CPU, CUDA, Metal)
        hub.rs                            # HuggingFaceHub download
        error.rs                          # EngineError
    rust_ai_serving_engine_models/
      src/
        lib.rs                            # load_gguf_decoder, GGUF metadata helpers
        gguf.rs                           # GGUF file access, memory-mapped tensors
        qwen3_model.rs                    # Qwen3 weights, forward pass, SequenceState
        qwen3_gguf.rs                     # Qwen3 decoder: chunked prefill, prefix reuse
        kv.rs                             # KV storage (shared chunks, f16/f32) and attention kernel
        llama_gguf.rs                     # Llama/Mistral GGUF decoder
        generate.rs                       # tokens to text: incremental decoding, stop strings
        snapshot.rs                       # prompt snapshots on disk
        profiling.rs                      # RASE_PROFILE phase counters (section 11 performance profiling)
        threading.rs                      # decode thread default policy (section 8 decode thread policy)
        gpu.rs                            # Qwen3 layers on ACE: prompts on the GPU (section 8)
        chat.rs                           # ChatTemplate: embedded Jinja, ChatML, Llama3, Mistral
        session.rs                        # ModelSession (conversations, admission) / SessionCache
        tokenizer.rs                      # LocalTokenizer (tokenizer.json)
    rust_ai_serving_engine_api/
      src/lib.rs                          # OpenAI-compatible HTTP API + SSE streaming
    rust_ai_serving_engine_cli/
      src/main.rs                         # model / runtime / serve / snapshot / bench commands
    rust_ai_serving_engine_python/
      src/
        lib.rs                            # feature gate
        python.rs                         # PyO3 binding (GIL released + process session cache)
```

---

## 16. License and Model Responsibility

The engine code is Apache-2.0.

The licenses of the model weights, tokenizer, and GGUF conversions are separate from the engine. For each model registered in
the registry, the user must confirm the source and license terms (including whether redistribution is allowed), and for
commercial distribution include it in a bundle only after confirming the per-model terms.

---

## 17. Changelog

### 0.3.0

Long prompts of Qwen3 models run on the GPU, also on the integrated GPU of a laptop. On a 4-core laptop the first token after
a 512-token prompt comes after 3.2 s instead of 12.8 s with a 4B model, and after 1.4 s instead of 5.2 s with a 1.7B model.

- **GPU prompt evaluation, on by default.** Whole transformer layers run on ACE ([rust_adaptive_compute_engine](https://github.com/arabangoo/rust_adaptive_compute_engine))
  with one set of keys and values for the GPU and the CPU. Requirements, memory use and the ways to turn it off are in
  [GPU prompt evaluation](#gpu-prompt-evaluation-rase_gpu). Prompt reuse, branching, snapshots and cancellation work
  unchanged, and snapshot files of 0.2.0 stay valid.
- **The GPU is tested in a child process first.** A driver that crashes no longer ends the engine.
- **`runtime probe` and `bench` report the GPU**, and `gpu_info()` gives the reason when it is not used.
- The experimental GPU path of 0.1.x and 0.2.0 is gone. It covered only the Q4_K matrix products and was off by default.

What changes for existing users: loading takes longer and uses more memory when a GPU is active, and answers can differ from
0.2.0 by rounding; `RASE_GPU=0` restores the behavior of 0.2.0. `RASE_GPU=1` used to turn the experimental path on and now
skips the comparison with the CPU. `gpu_info()` returns `inactive: <reason>` instead of `inactive`. For Rust users the module
`gpu_gemm` is replaced by `gpu`, and `main` has to call `gpu::probe_hook()` for the GPU to be used. The HTTP API, the CLI
arguments and the other Python functions are unchanged.

### 0.2.0

Faster prompts, less memory, and prompts that repeat are no longer evaluated again. Measured against 0.1.7 on a 4-core
laptop (i7-1195G7, 32 GB, Q4_K_M, CPU; single runs on a machine that throttles, so read them as about +-20%):

| Measurement | 0.1.7 | 0.2.0 |
|---|---|---|
| 1.7B, 2,048-token prompt | 48.3 s | 25.6 s |
| 4B, 1,024-token prompt | 57.8 s | 35.7 s |
| 1.7B, decoding after 2,048 tokens | 11.3 tok/s | 16.8 tok/s |
| 4B, decoding (three alternating runs) | 5.6-7.8 tok/s | 5.8-9.5 tok/s, no clear difference |
| Committed memory, 1.7B / 4B runs above | 3.8 / 5.6 GiB | 1.4 / 3.1 GiB |
| 1.7B, five questions about one 2,000-token document (HTTP) | 286 s | 37 s |
| of which each question after the first | 48-61 s | 1.4-1.8 s |
| First question after a restart, document in a snapshot | 68 s | 4 s |

Mapped weights are not part of committed memory: the OS can drop them, but while there is room they stay resident, so the
working set of the 4B run is 5.4 GiB (0.1.7: 4.6 GiB). Known limit: on x86 CPUs without VNNI, candle's packed matrices
make single-token matmuls 14-20% slower than the compact ones of 0.1.x (measured with the AVX2 kernels forced).

- **Prompt reuse.** A prompt evaluates only the tokens after the longest prefix it shares with a recent conversation. Several
  conversations are kept per model, and ones that share only a beginning branch off without copying it.
- **Prompt snapshots.** The state of a long prefix can be stored on disk and is picked up by later processes.
- **Weights and conversation state are separate.** `Qwen3Model` is immutable and shared, `SequenceState` belongs to a
  conversation. Requests no longer hold a lock on the model; they are admitted in order (`RASE_PARALLEL`).
- **One KV store instead of two**, in chunks that never move, in half precision by default (`RASE_KV_DTYPE=f32` for full).
  A new attention kernel reads it for prompts and single tokens alike.
- **Chunked prefill.** Prompts are evaluated 512 tokens at a time, which bounds transient memory, and can be cancelled in
  between. Disconnecting stops non-streaming HTTP requests too, and a slow SSE reader no longer holds up the model.
- **Memory-mapped weights** (`RASE_MMAP=0` to turn off) and quantized embedding lookup.
- **candle 0.11.1.** Its packed quantized kernels beat the dequantize-once GEMM path of 0.1.x at every prompt length
  measured, so that path now only serves weight types without a packed kernel (such as Q5_K and Q3_K on x86).
- **Chat templates embedded in GGUF files** are used unless the manifest names one.
- **Sampling**: `top_p`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`; partial selection instead of
  sorting the vocabulary for every token. The same seed still picks the same tokens from the same logits.
- **One text generation path** for HTTP, Python and Rust, decoding incrementally. The Python functions gain stop strings and
  stop on Ctrl-C.
- The `onig` C library is gone; tokenizers uses a Rust regex engine.

Breaking changes for Rust users: `SessionCache::get_or_load` returns `Arc<ModelSession>` without a mutex, and
`ModelSession::decoder` is replaced by `generate` and `with_decoder`; `GenerationConfig` has new fields (use
`..GenerationConfig::default()`); `ChatTemplate` is no longer `Copy`. The HTTP API and the Python functions stay compatible.
Logits differ slightly from 0.1.x (other kernels, half-precision KV).

### 0.1.7

Correctness and safety release. Sampled output and long-prompt logits change; greedy output on short prompts does not.

- **RoPE angles are computed in f64.** Checkpoints without `general.dtype` (the common Qwen3 GGUF files) had their
  position angles computed in half precision: phase errors reached 0.18 rad by position 1,024 and exceeded 1 rad past
  2,048, and positions from 65,520 on became NaN. The sin/cos table now grows on demand instead of being built for the
  whole context at load, and two unused f32 copies of it are gone (about 200 MB less for a 262,144-token context).
- **Requests are bounded by the model context.** `max_tokens` is clamped to the remaining context and never sizes an
  allocation; a prompt that fills the context returns 400 instead of running past the position table.
- **HTTP status codes.** An unknown model is 404, a caller error is 400, an engine failure is 500 (everything was 400).
  Response ids are unique per request, and a failed stream now ends with `[DONE]`.
- **`seed` defaults to a random value** in the HTTP API and the Python binding (it was `0`). Pass `seed` for
  reproducible sampling.
- **Session cache.** A session is reused only while the weights hash, tokenizer, chat template, architecture and the
  files on disk are unchanged, and concurrent first requests for one model load it once.
- **Thread default without a data race.** The `CANDLE_NUM_THREADS` default is applied at single-threaded startup
  (see [Decode thread policy](#decode-thread-policy-candle_num_threads)) instead of from a worker thread.
- The final decode step of a `max_tokens`-terminated generation is skipped (its logits were never sampled).
- New `bench` CLI command. CI runs the test suite on Linux and Windows and gates the PyPI release; GPU kernel tests
  are opt-in (`cargo test -- --ignored`). `LICENSE` file added. Dependencies refreshed within semver ranges.
