//! Local model adapters: GGUF loading, inference and text generation.
//!
//! Qwen3 GGUF files run on this crate's own forward pass ([`Qwen3Model`]):
//! memory-mapped weights shared between conversations, prompt-prefix reuse,
//! on-disk prompt snapshots, and prompt evaluation on a GPU ([`gpu`]). Llama
//! and Mistral GGUF layouts use candle's quantized Llama decoder, one
//! conversation at a time.

mod chat;
mod cpu_ops;
mod generate;
pub mod gguf;
pub mod gpu;
pub mod kv;
mod llama_gguf;
pub mod profiling;
mod qwen3_gguf;
mod qwen3_model;
mod session;
mod snapshot;
pub mod threading;
mod tokenizer;

pub use chat::{ChatMessage, ChatTemplate, GgufTemplate};
pub use generate::{FinishReason, GenerationOutput, generate_text};
pub use llama_gguf::{LlamaGgufAdapter, LlamaGgufDecoder};
pub use qwen3_gguf::{PREFILL_CHUNK, Qwen3GgufAdapter, Qwen3GgufDecoder};
pub use qwen3_model::{KvShape, Qwen3Model, SequenceState};
pub use session::{ModelSession, SessionCache, SessionOptions};
pub use snapshot::{SnapshotInfo, SnapshotStore};
pub use tokenizer::LocalTokenizer;

use std::path::Path;

use candle_core::quantized::gguf_file;
use rust_ai_serving_engine_core::{EngineError, Result, RuntimeDevice, TokenDecoder};

/// Opens a GGUF decoder selected by the registered architecture name.
pub fn load_gguf_decoder(
    architecture: &str,
    weights: impl AsRef<Path>,
    runtime: &RuntimeDevice,
) -> Result<Box<dyn TokenDecoder>> {
    // 첫 추론 전에 디코드 스레드 기본값을 확정한다 (하이브리드 CPU 낙오자 회피).
    threading::apply_decode_thread_default();
    match architecture.to_ascii_lowercase().as_str() {
        "llama" | "llama2" | "llama3" | "llama-gguf" | "mistral" | "mixtral" => {
            Ok(Box::new(LlamaGgufDecoder::load(weights, runtime)?))
        }
        name if is_qwen3(name) => Ok(Box::new(Qwen3GgufDecoder::load(weights, runtime)?)),
        "qwen" | "qwen2" | "qwen2.5" | "qwen2-gguf" => Err(EngineError::UnsupportedArchitecture(
            "Qwen2 support was replaced by Qwen3; use a Qwen3 GGUF (architecture 'qwen3')"
                .to_owned(),
        )),
        "phi" | "phi2" | "phi3" | "phi4" => Err(EngineError::UnsupportedArchitecture(
            "Phi GGUF is not yet enabled because Candle's Phi variants do not expose a safe KV-cache reset API".to_owned(),
        )),
        other => Err(EngineError::UnsupportedArchitecture(other.to_owned())),
    }
}

pub(crate) fn is_qwen3(architecture: &str) -> bool {
    matches!(
        architecture.to_ascii_lowercase().as_str(),
        "qwen3" | "qwen3-gguf"
    )
}

/// Reads the end-of-sequence token id recorded in GGUF metadata, when present.
pub(crate) fn gguf_eos_token(content: &gguf_file::Content) -> Option<u32> {
    content
        .metadata
        .get("tokenizer.ggml.eos_token_id")
        .and_then(|value| value.to_u32().ok())
}

/// Reads `<architecture>.context_length` from GGUF metadata, when present.
pub(crate) fn gguf_context_length(content: &gguf_file::Content) -> Option<usize> {
    let architecture = content
        .metadata
        .get("general.architecture")
        .and_then(|value| value.to_string().ok())?;
    content
        .metadata
        .get(&format!("{architecture}.context_length"))
        .and_then(|value| value.to_u32().ok())
        .map(|length| length as usize)
}
