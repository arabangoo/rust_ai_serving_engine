use crate::{EngineError, ModelFormat, Result};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet, VecDeque},
};

/// Common contract implemented by each loaded Llama, Qwen, or Mistral model.
pub trait TokenDecoder: Send {
    /// Evaluates the prompt and initializes the model-specific KV cache.
    fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>>;

    /// Evaluates one sampled token and returns logits for the next token.
    fn decode(&mut self, token: u32) -> Result<Vec<f32>>;

    /// Like [`prefill`](Self::prefill), but gives up when `cancelled` returns
    /// true and reports that as `Ok(None)`. Decoders that evaluate the prompt
    /// in chunks poll between chunks; the default polls once up front.
    fn prefill_cancellable(
        &mut self,
        prompt: &[u32],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>> {
        if cancelled() {
            return Ok(None);
        }
        self.prefill(prompt).map(Some)
    }

    /// Prompt tokens the last prefill took from cached state instead of
    /// evaluating them.
    fn cached_prompt_tokens(&self) -> usize {
        0
    }

    /// Forgets all evaluated tokens, so the next prefill starts from zero.
    fn reset(&mut self) {}

    /// End-of-sequence token declared by the model file, when it exposes one.
    fn eos_token(&self) -> Option<u32> {
        None
    }

    /// Maximum number of positions (prompt plus generated tokens) the model
    /// can address, when the model file declares it. The generation loop
    /// rejects prompts that do not fit and never decodes past this bound.
    fn context_length(&self) -> Option<usize> {
        None
    }
}

/// Upper bound on the token buffer reserved up front. `max_tokens` comes
/// from callers (including HTTP clients), so it must never size an
/// allocation directly.
const TOKEN_RESERVE_CAP: usize = 4096;

/// Returns a fresh seed for callers that did not pin one. A fixed default
/// seed would make every unseeded request with the same prompt produce the
/// same sampled text.
pub fn random_seed() -> u64 {
    rand::random::<u64>()
}

/// Factory contract for an architecture-specific model adapter.
pub trait ModelAdapter: Send + Sync {
    fn architecture(&self) -> &'static str;
    fn supports_format(&self, format: ModelFormat) -> bool;
}

/// Sampling and stopping parameters of one generation.
///
/// Filters apply in this order: penalties, temperature, `top_k`, `top_p`,
/// `min_p`. With `temperature == 0` the penalized argmax is taken.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationConfig {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: Option<usize>,
    /// Keeps the smallest set of tokens whose probabilities sum to this value.
    pub top_p: Option<f32>,
    /// Drops tokens less likely than this fraction of the most likely token.
    pub min_p: Option<f32>,
    /// Divides (or multiplies, when negative) the logits of tokens seen in
    /// the last [`REPETITION_WINDOW`] prompt or generated tokens. 1.0 = off.
    pub repetition_penalty: f32,
    /// Subtracted once from the logit of every token already generated.
    pub presence_penalty: f32,
    /// Subtracted from a generated token's logit once per occurrence.
    pub frequency_penalty: f32,
    pub seed: u64,
    pub stop_tokens: Vec<u32>,
}

/// Number of most recent tokens the repetition penalty looks at.
pub const REPETITION_WINDOW: usize = 64;

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.7,
            top_k: Some(40),
            top_p: None,
            min_p: None,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
            stop_tokens: Vec::new(),
        }
    }
}

impl GenerationConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_tokens == 0 {
            return Err(EngineError::InvalidGenerationConfig(
                "max_tokens must be greater than zero".to_owned(),
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(EngineError::InvalidGenerationConfig(
                "temperature must be finite and non-negative".to_owned(),
            ));
        }
        if self.top_k == Some(0) {
            return Err(EngineError::InvalidGenerationConfig(
                "top_k must be greater than zero when supplied".to_owned(),
            ));
        }
        if self.top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0)) {
            return Err(EngineError::InvalidGenerationConfig(
                "top_p must be in (0, 1]".to_owned(),
            ));
        }
        if self.min_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
            return Err(EngineError::InvalidGenerationConfig(
                "min_p must be in [0, 1]".to_owned(),
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(EngineError::InvalidGenerationConfig(
                "repetition_penalty must be finite and greater than zero".to_owned(),
            ));
        }
        if !self.presence_penalty.is_finite() || !self.frequency_penalty.is_finite() {
            return Err(EngineError::InvalidGenerationConfig(
                "presence_penalty and frequency_penalty must be finite".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationStopReason {
    MaxTokens,
    StopToken,
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationResult {
    pub tokens: Vec<u32>,
    pub stop_reason: GenerationStopReason,
}

/// Seeded sampler over raw logits. Holds the token history the penalties
/// need and reuses its buffers between steps.
pub struct LogitsSampler {
    rng: StdRng,
    recent: VecDeque<u32>,
    generated: HashMap<u32, u32>,
    penalized: Vec<f32>,
    candidates: Vec<(u32, f32)>,
    weights: Vec<f32>,
}

/// Descending logit, then ascending token id. A total order, so partial
/// selection and a full sort agree on ties.
fn by_logit(left: &(u32, f32), right: &(u32, f32)) -> Ordering {
    right.1.total_cmp(&left.1).then(left.0.cmp(&right.0))
}

impl LogitsSampler {
    pub fn seeded(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            recent: VecDeque::with_capacity(REPETITION_WINDOW),
            generated: HashMap::new(),
            penalized: Vec::new(),
            candidates: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// Feeds the prompt to the repetition window.
    pub fn observe_prompt(&mut self, prompt: &[u32]) {
        let tail = prompt.len().saturating_sub(REPETITION_WINDOW);
        for &token in &prompt[tail..] {
            self.remember(token);
        }
    }

    fn remember(&mut self, token: u32) {
        if self.recent.len() == REPETITION_WINDOW {
            self.recent.pop_front();
        }
        self.recent.push_back(token);
    }

    pub fn sample(&mut self, logits: &[f32], config: &GenerationConfig) -> Result<u32> {
        if logits.is_empty() || logits.iter().any(|logit| !logit.is_finite()) {
            return Err(EngineError::InvalidLogits);
        }
        let penalize = config.repetition_penalty != 1.0
            || config.presence_penalty != 0.0
            || config.frequency_penalty != 0.0;
        let token = if penalize {
            let mut penalized = std::mem::take(&mut self.penalized);
            penalized.clear();
            penalized.extend_from_slice(logits);
            self.apply_penalties(&mut penalized, config);
            let token = self.pick(&penalized, config);
            self.penalized = penalized;
            token?
        } else {
            self.pick(logits, config)?
        };
        self.remember(token);
        *self.generated.entry(token).or_insert(0) += 1;
        Ok(token)
    }

    fn apply_penalties(&self, logits: &mut [f32], config: &GenerationConfig) {
        if config.repetition_penalty != 1.0 {
            let seen: HashSet<u32> = self.recent.iter().copied().collect();
            for token in seen {
                if let Some(logit) = logits.get_mut(token as usize) {
                    if *logit > 0.0 {
                        *logit /= config.repetition_penalty;
                    } else {
                        *logit *= config.repetition_penalty;
                    }
                }
            }
        }
        for (&token, &count) in &self.generated {
            if let Some(logit) = logits.get_mut(token as usize) {
                *logit -= config.presence_penalty + config.frequency_penalty * count as f32;
            }
        }
    }

    fn pick(&mut self, logits: &[f32], config: &GenerationConfig) -> Result<u32> {
        if config.temperature == 0.0 {
            return Ok(argmax(logits) as u32);
        }
        let candidates = &mut self.candidates;
        candidates.clear();
        candidates.extend(
            logits
                .iter()
                .enumerate()
                .map(|(token, &logit)| (token as u32, logit)),
        );
        // Selecting the top k first avoids sorting the whole vocabulary.
        if let Some(top_k) = config.top_k.filter(|&k| k < candidates.len()) {
            candidates.select_nth_unstable_by(top_k - 1, by_logit);
            candidates.truncate(top_k);
        }
        candidates.sort_unstable_by(by_logit);

        let peak = candidates[0].1 / config.temperature;
        let weights = &mut self.weights;
        weights.clear();
        weights.extend(
            candidates
                .iter()
                .map(|(_, logit)| ((logit / config.temperature) - peak).exp()),
        );
        let mut total: f32 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(EngineError::InvalidLogits);
        }

        // Candidates are sorted, so both filters keep a prefix. The first
        // candidate always survives.
        let mut keep = weights.len();
        if let Some(top_p) = config.top_p.filter(|&p| p < 1.0) {
            let target = top_p * total;
            let mut mass = 0f32;
            for (index, weight) in weights.iter().enumerate() {
                mass += weight;
                if mass >= target {
                    keep = index + 1;
                    break;
                }
            }
        }
        if let Some(min_p) = config.min_p.filter(|&p| p > 0.0) {
            // The peak weight is exp(0) = 1.
            let passing = weights.partition_point(|&weight| weight >= min_p);
            keep = keep.min(passing.max(1));
        }
        if keep < weights.len() {
            weights.truncate(keep);
            total = weights.iter().sum();
        }

        let mut threshold = self.rng.random::<f32>() * total;
        for ((token, _), weight) in candidates.iter().zip(weights.iter()) {
            if threshold <= *weight {
                return Ok(*token);
            }
            threshold -= weight;
        }
        Ok(candidates[keep - 1].0)
    }
}

/// Runs the architecture-neutral generation loop.
pub fn generate<D, C>(
    decoder: &mut D,
    prompt: &[u32],
    config: &GenerationConfig,
    cancelled: C,
) -> Result<GenerationResult>
where
    D: TokenDecoder + ?Sized,
    C: FnMut() -> bool,
{
    generate_with(decoder, prompt, config, cancelled, |_| true)
}

/// Generation loop variant that reports each sampled token as it is produced.
///
/// `on_token` receives every non-stop sampled token. Returning `false` ends
/// the loop with a `Cancelled` stop reason, which lets streaming callers stop
/// decoding as soon as their client disconnects.
pub fn generate_with<D, C, F>(
    decoder: &mut D,
    prompt: &[u32],
    config: &GenerationConfig,
    mut cancelled: C,
    mut on_token: F,
) -> Result<GenerationResult>
where
    D: TokenDecoder + ?Sized,
    C: FnMut() -> bool,
    F: FnMut(u32) -> bool,
{
    config.validate()?;
    // Clamp the generation budget to what still fits in the model context;
    // a prompt that leaves no room is a caller error, not a model failure.
    let max_tokens = match decoder.context_length() {
        Some(context_length) => {
            if prompt.len() >= context_length {
                return Err(EngineError::ContextLengthExceeded {
                    prompt_tokens: prompt.len(),
                    context_length,
                });
            }
            config.max_tokens.min(context_length - prompt.len())
        }
        None => config.max_tokens,
    };
    let Some(mut logits) = decoder.prefill_cancellable(prompt, &mut cancelled)? else {
        return Ok(GenerationResult {
            tokens: Vec::new(),
            stop_reason: GenerationStopReason::Cancelled,
        });
    };
    let mut sampler = LogitsSampler::seeded(config.seed);
    sampler.observe_prompt(prompt);
    let mut tokens = Vec::with_capacity(max_tokens.min(TOKEN_RESERVE_CAP));

    for step in 0..max_tokens {
        if cancelled() {
            return Ok(GenerationResult {
                tokens,
                stop_reason: GenerationStopReason::Cancelled,
            });
        }
        let token = sampler.sample(&logits, config)?;
        tokens.push(token);
        if config.stop_tokens.contains(&token) {
            return Ok(GenerationResult {
                tokens,
                stop_reason: GenerationStopReason::StopToken,
            });
        }
        if !on_token(token) {
            return Ok(GenerationResult {
                tokens,
                stop_reason: GenerationStopReason::Cancelled,
            });
        }
        // The logits after the final token are never sampled, so the last
        // step skips its decode (one full forward pass saved per request).
        if step + 1 < max_tokens {
            logits = decoder.decode(token)?;
        }
    }
    Ok(GenerationResult {
        tokens,
        stop_reason: GenerationStopReason::MaxTokens,
    })
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .expect("non-empty logits")
        .0
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockDecoder;

    impl TokenDecoder for MockDecoder {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>> {
            Ok(vec![0.0, 3.0, 1.0])
        }

        fn decode(&mut self, _: u32) -> Result<Vec<f32>> {
            Ok(vec![2.0, 1.0, 0.0])
        }
    }

    #[test]
    fn greedy_generation_stops_on_a_stop_token() {
        let config = GenerationConfig {
            max_tokens: 4,
            temperature: 0.0,
            stop_tokens: vec![1],
            ..GenerationConfig::default()
        };
        let result = generate(&mut MockDecoder, &[42], &config, || false).unwrap();
        assert_eq!(result.tokens, vec![1]);
        assert_eq!(result.stop_reason, GenerationStopReason::StopToken);
    }

    struct CountingDecoder {
        context: Option<usize>,
        decodes: usize,
    }

    impl TokenDecoder for CountingDecoder {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>> {
            Ok(vec![0.0, 3.0, 1.0])
        }

        fn decode(&mut self, _: u32) -> Result<Vec<f32>> {
            self.decodes += 1;
            Ok(vec![0.0, 3.0, 1.0])
        }

        fn context_length(&self) -> Option<usize> {
            self.context
        }
    }

    fn greedy(max_tokens: usize) -> GenerationConfig {
        GenerationConfig {
            max_tokens,
            temperature: 0.0,
            ..GenerationConfig::default()
        }
    }

    #[test]
    fn the_final_token_is_not_decoded() {
        let mut decoder = CountingDecoder {
            context: None,
            decodes: 0,
        };
        let result = generate(&mut decoder, &[42], &greedy(4), || false).unwrap();
        assert_eq!(result.tokens.len(), 4);
        assert_eq!(decoder.decodes, 3);
    }

    #[test]
    fn generation_is_clamped_to_the_model_context() {
        let mut decoder = CountingDecoder {
            context: Some(8),
            decodes: 0,
        };
        let result = generate(&mut decoder, &[1, 2, 3, 4, 5], &greedy(100), || false).unwrap();
        assert_eq!(result.tokens.len(), 3);
        assert_eq!(result.stop_reason, GenerationStopReason::MaxTokens);
    }

    #[test]
    fn a_prompt_that_fills_the_context_is_rejected() {
        let mut decoder = CountingDecoder {
            context: Some(4),
            decodes: 0,
        };
        let error = generate(&mut decoder, &[1, 2, 3, 4], &greedy(1), || false).unwrap_err();
        assert!(matches!(
            error,
            EngineError::ContextLengthExceeded {
                prompt_tokens: 4,
                context_length: 4
            }
        ));
    }

    #[test]
    fn an_absurd_max_tokens_does_not_reserve_memory() {
        let mut decoder = CountingDecoder {
            context: None,
            decodes: 0,
        };
        let config = GenerationConfig {
            max_tokens: usize::MAX,
            temperature: 0.0,
            stop_tokens: vec![1],
            ..GenerationConfig::default()
        };
        let result = generate(&mut decoder, &[42], &config, || false).unwrap();
        assert_eq!(result.stop_reason, GenerationStopReason::StopToken);
    }

    #[test]
    fn generation_honors_cancellation() {
        let config = GenerationConfig {
            max_tokens: 4,
            temperature: 0.0,
            ..GenerationConfig::default()
        };
        // The first poll happens before the prompt is evaluated.
        let mut checks = 0;
        let result = generate(&mut MockDecoder, &[42], &config, || {
            checks += 1;
            checks > 2
        })
        .unwrap();
        assert_eq!(result.tokens, vec![1]);
        assert_eq!(result.stop_reason, GenerationStopReason::Cancelled);
    }

    #[test]
    fn cancelling_before_the_prompt_generates_nothing() {
        let result = generate(&mut MockDecoder, &[42], &greedy(4), || true).unwrap();
        assert!(result.tokens.is_empty());
        assert_eq!(result.stop_reason, GenerationStopReason::Cancelled);
    }

    fn noisy_logits(n: usize) -> Vec<f32> {
        // Coarse steps on purpose: many exact ties.
        (0..n).map(|i| ((i * 7919) % 211) as f32 * 0.05).collect()
    }

    /// The 0.1.x sampler, kept as the reference: a stable full sort.
    fn full_sort_sample(rng: &mut StdRng, logits: &[f32], temperature: f32, top_k: usize) -> u32 {
        let mut candidates: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        candidates.sort_by(|left, right| right.1.total_cmp(&left.1));
        candidates.truncate(top_k);
        let peak = candidates[0].1 / temperature;
        let weights: Vec<f32> = candidates
            .iter()
            .map(|(_, logit)| ((logit / temperature) - peak).exp())
            .collect();
        let mut threshold = rng.random::<f32>() * weights.iter().sum::<f32>();
        for ((index, _), weight) in candidates.iter().zip(weights) {
            if threshold <= weight {
                return *index as u32;
            }
            threshold -= weight;
        }
        candidates.last().unwrap().0 as u32
    }

    #[test]
    fn partial_selection_reproduces_the_full_sort_sampler() {
        let logits = noisy_logits(5_000);
        for top_k in [1usize, 7, 40, 5_000] {
            let config = GenerationConfig {
                top_k: Some(top_k),
                ..GenerationConfig::default()
            };
            let mut sampler = LogitsSampler::seeded(11);
            let mut reference = StdRng::seed_from_u64(11);
            for _ in 0..200 {
                assert_eq!(
                    sampler.sample(&logits, &config).unwrap(),
                    full_sort_sample(&mut reference, &logits, 0.7, top_k)
                );
            }
        }
    }

    fn sampled_set(logits: &[f32], config: &GenerationConfig) -> HashSet<u32> {
        let mut sampler = LogitsSampler::seeded(3);
        (0..2_000)
            .map(|_| sampler.pick(logits, config).unwrap())
            .collect()
    }

    #[test]
    fn top_p_and_min_p_cut_the_tail() {
        // Probabilities 0.5, 0.3, 0.15, 0.05.
        let logits: Vec<f32> = [0.5f32, 0.3, 0.15, 0.05].iter().map(|p| p.ln()).collect();
        let base = GenerationConfig {
            temperature: 1.0,
            top_k: None,
            ..GenerationConfig::default()
        };
        assert_eq!(sampled_set(&logits, &base).len(), 4);
        let top_p = GenerationConfig {
            top_p: Some(0.75),
            ..base.clone()
        };
        assert_eq!(sampled_set(&logits, &top_p), HashSet::from([0, 1]));
        let min_p = GenerationConfig {
            min_p: Some(0.2),
            ..base
        };
        assert_eq!(sampled_set(&logits, &min_p), HashSet::from([0, 1, 2]));
    }

    #[test]
    fn penalties_steer_greedy_decoding_away_from_repeats() {
        let logits = [1.0f32, 3.0, 2.9];
        let mut plain = LogitsSampler::seeded(0);
        assert_eq!(plain.sample(&logits, &greedy(1)).unwrap(), 1);
        assert_eq!(plain.sample(&logits, &greedy(1)).unwrap(), 1);
        for config in [
            GenerationConfig {
                repetition_penalty: 1.3,
                ..greedy(1)
            },
            GenerationConfig {
                presence_penalty: 0.5,
                ..greedy(1)
            },
            GenerationConfig {
                frequency_penalty: 0.5,
                ..greedy(1)
            },
        ] {
            let mut sampler = LogitsSampler::seeded(0);
            assert_eq!(sampler.sample(&logits, &config).unwrap(), 1);
            assert_eq!(sampler.sample(&logits, &config).unwrap(), 2);
        }
    }

    #[test]
    fn sampling_parameters_are_validated() {
        for config in [
            GenerationConfig {
                top_p: Some(0.0),
                ..greedy(1)
            },
            GenerationConfig {
                min_p: Some(1.5),
                ..greedy(1)
            },
            GenerationConfig {
                repetition_penalty: 0.0,
                ..greedy(1)
            },
            GenerationConfig {
                presence_penalty: f32::NAN,
                ..greedy(1)
            },
        ] {
            assert!(config.validate().is_err());
        }
    }
}
