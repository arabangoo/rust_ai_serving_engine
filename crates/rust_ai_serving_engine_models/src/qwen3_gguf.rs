use std::{path::Path, sync::Arc};

use rust_ai_serving_engine_core::{
    EngineError, ModelAdapter, ModelFormat, Result, RuntimeDevice, TokenDecoder,
};

use crate::{
    gguf::GgufFile,
    gguf_eos_token,
    gpu::Accelerator,
    kv::KvDtype,
    qwen3_model::{Qwen3Model, SequenceState},
};

/// Prompt tokens evaluated per forward pass. Bounds the transient memory of
/// a long prompt and the time until a cancellation is noticed.
pub const PREFILL_CHUNK: usize = 512;

/// Qwen3 GGUF adapter.
#[derive(Debug, Default)]
pub struct Qwen3GgufAdapter;

impl ModelAdapter for Qwen3GgufAdapter {
    fn architecture(&self) -> &'static str {
        "qwen3-gguf"
    }

    fn supports_format(&self, format: ModelFormat) -> bool {
        matches!(format, ModelFormat::Gguf)
    }
}

pub(crate) fn candle_error(error: candle_core::Error) -> EngineError {
    EngineError::Candle(error.to_string())
}

/// One Qwen3 sequence over shared weights.
///
/// Prefill keeps the part of the previous sequence that the new prompt
/// starts with and evaluates only the rest.
pub struct Qwen3GgufDecoder {
    model: Arc<Qwen3Model>,
    state: SequenceState,
    eos_token: Option<u32>,
    cached: usize,
}

impl Qwen3GgufDecoder {
    pub fn load(path: impl AsRef<Path>, runtime: &RuntimeDevice) -> Result<Self> {
        let mut gguf = GgufFile::open(path).map_err(candle_error)?;
        let eos_token = gguf_eos_token(&gguf.content);
        let model = Qwen3Model::load_with(
            &mut gguf,
            runtime.device(),
            KvDtype::from_env(),
            Accelerator::for_runtime(runtime),
        )
        .map_err(candle_error)?;
        let model = Arc::new(model);
        let state = model.new_state();
        Ok(Self::resume(model, state, eos_token))
    }

    /// Continues `state`, which must come from the same weights.
    pub fn resume(model: Arc<Qwen3Model>, state: SequenceState, eos_token: Option<u32>) -> Self {
        Self {
            model,
            state,
            eos_token,
            cached: 0,
        }
    }

    /// Hands back the sequence, including everything generated since.
    pub fn into_state(self) -> SequenceState {
        self.state
    }

    pub fn clear_cache(&mut self) {
        self.state = self.model.new_state();
        self.cached = 0;
    }
}

impl TokenDecoder for Qwen3GgufDecoder {
    fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        let logits = self.prefill_cancellable(prompt, &mut || false)?;
        Ok(logits.expect("prefill was not cancelled"))
    }

    fn prefill_cancellable(
        &mut self,
        prompt: &[u32],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>> {
        if prompt.is_empty() {
            return Err(EngineError::InvalidGenerationConfig(
                "the prompt must contain at least one token".to_owned(),
            ));
        }
        // The last token is always evaluated: its logits are not stored.
        self.cached = self.state.common_prefix(prompt).min(prompt.len() - 1);
        self.state.truncate(self.cached).map_err(candle_error)?;

        let mut rest = &prompt[self.cached..];
        loop {
            // What was evaluated before a cancellation stays usable as a prefix.
            if cancelled() {
                return Ok(None);
            }
            let (chunk, tail) = rest.split_at(rest.len().min(PREFILL_CHUNK));
            let logits = self
                .model
                .forward(&mut self.state, chunk, tail.is_empty())
                .map_err(candle_error)?;
            if tail.is_empty() {
                return Ok(logits);
            }
            rest = tail;
        }
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        self.model
            .forward(&mut self.state, &[token], true)
            .map(|logits| logits.expect("logits were requested"))
            .map_err(candle_error)
    }

    fn eos_token(&self) -> Option<u32> {
        self.eos_token
    }

    fn context_length(&self) -> Option<usize> {
        Some(self.model.context_length())
    }

    fn cached_prompt_tokens(&self) -> usize {
        self.cached
    }

    fn reset(&mut self) {
        self.clear_cache();
    }
}
