//! Text generation shared by the HTTP server, the Python binding and Rust
//! embedders: decoding tokens to text incrementally, cutting at stop
//! strings, and reporting why generation ended.

use rust_ai_serving_engine_core::{
    GenerationConfig, GenerationStopReason, Result, TokenDecoder, generate_with,
};

use crate::LocalTokenizer;

/// Why a generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// End-of-sequence token, stop token or stop string.
    Stop,
    /// `max_tokens` or the model context was used up.
    Length,
    /// The caller cancelled.
    Cancelled,
}

impl FinishReason {
    /// OpenAI spelling of the reason.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "cancelled",
        }
    }
}

/// A finished (or cancelled) generation.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationOutput {
    pub text: String,
    pub finish_reason: FinishReason,
    pub prompt_tokens: usize,
    /// Prompt tokens served from cached state instead of being evaluated.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

impl GenerationOutput {
    pub(crate) fn cancelled(prompt_tokens: usize) -> Self {
        Self {
            text: String::new(),
            finish_reason: FinishReason::Cancelled,
            prompt_tokens,
            cached_tokens: 0,
            completion_tokens: 0,
        }
    }
}

/// Turns tokens into text one at a time.
///
/// A token's text can depend on its neighbours, so each step decodes the
/// tokens since the last emitted boundary with and without the new ones and
/// emits the difference. The window stays a few tokens long, unlike decoding
/// the whole output at every step.
struct TextDecoder<'a> {
    tokenizer: &'a LocalTokenizer,
    tokens: Vec<u32>,
    /// Start of the context tokens, whose text is already emitted.
    context: usize,
    /// End of the context tokens.
    emitted: usize,
}

impl<'a> TextDecoder<'a> {
    fn new(tokenizer: &'a LocalTokenizer) -> Self {
        Self {
            tokenizer,
            tokens: Vec::new(),
            context: 0,
            emitted: 0,
        }
    }

    fn push(&mut self, token: u32) -> Result<String> {
        self.tokens.push(token);
        self.take(false)
    }

    /// Text still held back, including an incomplete character.
    fn finish(&mut self) -> Result<String> {
        self.take(true)
    }

    fn take(&mut self, flush: bool) -> Result<String> {
        let old = self
            .tokenizer
            .decode(&self.tokens[self.context..self.emitted], true)?;
        let new = self.tokenizer.decode(&self.tokens[self.context..], true)?;
        // A trailing replacement character means the next token carries the
        // rest of a multi-byte character.
        if new.len() <= old.len() || (!flush && new.ends_with('\u{FFFD}')) {
            return Ok(String::new());
        }
        self.context = self.emitted;
        self.emitted = self.tokens.len();
        Ok(new.get(old.len()..).unwrap_or_default().to_owned())
    }
}

/// Cuts text at the first stop string, holding back only what could still
/// turn into one.
struct StopFilter<'a> {
    stops: Vec<&'a str>,
    pending: String,
}

impl<'a> StopFilter<'a> {
    fn new(stops: &'a [String]) -> Self {
        Self {
            stops: stops
                .iter()
                .map(String::as_str)
                .filter(|stop| !stop.is_empty())
                .collect(),
            pending: String::new(),
        }
    }

    /// Returns the text that is safe to emit and whether a stop string hit.
    fn push(&mut self, text: &str) -> (String, bool) {
        self.pending.push_str(text);
        if let Some(position) = self
            .stops
            .iter()
            .filter_map(|stop| self.pending.find(stop))
            .min()
        {
            self.pending.truncate(position);
            return (std::mem::take(&mut self.pending), true);
        }
        let held = self
            .pending
            .char_indices()
            .map(|(index, _)| index)
            .find(|&index| {
                let tail = &self.pending[index..];
                self.stops.iter().any(|stop| stop.starts_with(tail))
            })
            .unwrap_or(self.pending.len());
        let tail = self.pending.split_off(held);
        (std::mem::replace(&mut self.pending, tail), false)
    }

    fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

/// Generates text from an already tokenized prompt.
///
/// The model's end-of-sequence token always stops generation. `on_text`
/// receives each printable fragment and cancels by returning `false`;
/// `cancelled` is polled between prompt chunks and between tokens. The
/// fragments concatenate to exactly the returned text.
pub fn generate_text(
    decoder: &mut dyn TokenDecoder,
    tokenizer: &LocalTokenizer,
    prompt: &[u32],
    config: &GenerationConfig,
    stop_strings: &[String],
    cancelled: impl FnMut() -> bool,
    mut on_text: impl FnMut(&str) -> bool,
) -> Result<GenerationOutput> {
    let mut config = config.clone();
    if let Some(eos) = decoder.eos_token()
        && !config.stop_tokens.contains(&eos)
    {
        config.stop_tokens.push(eos);
    }
    let mut decoded = TextDecoder::new(tokenizer);
    let mut stops = StopFilter::new(stop_strings);
    let mut text = String::new();
    let mut stopped = false;
    let mut error = None;

    let result = generate_with(decoder, prompt, &config, cancelled, |token| {
        let piece = match decoded.push(token) {
            Ok(piece) => piece,
            Err(failure) => {
                error = Some(failure);
                return false;
            }
        };
        let (delta, hit) = stops.push(&piece);
        stopped = hit;
        text.push_str(&delta);
        (delta.is_empty() || on_text(&delta)) && !hit
    })?;
    if let Some(error) = error {
        return Err(error);
    }

    let finish_reason = match result.stop_reason {
        _ if stopped => FinishReason::Stop,
        GenerationStopReason::StopToken => FinishReason::Stop,
        GenerationStopReason::MaxTokens => FinishReason::Length,
        GenerationStopReason::Cancelled => FinishReason::Cancelled,
    };
    if !stopped {
        let (mut delta, hit) = stops.push(&decoded.finish()?);
        if !hit {
            delta.push_str(&stops.finish());
        }
        text.push_str(&delta);
        if !delta.is_empty() && finish_reason != FinishReason::Cancelled {
            on_text(&delta);
        }
    }
    Ok(GenerationOutput {
        text,
        finish_reason,
        prompt_tokens: prompt.len(),
        cached_tokens: decoder.cached_prompt_tokens(),
        completion_tokens: result.tokens.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filter(stops: &[&str], pieces: &[&str]) -> (Vec<String>, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut filter = StopFilter::new(&stops);
        let mut out = Vec::new();
        for piece in pieces {
            let (delta, hit) = filter.push(piece);
            out.push(delta);
            if hit {
                return (out, true);
            }
        }
        out.push(filter.finish());
        (out, false)
    }

    #[test]
    fn stop_strings_spanning_pieces_never_leak() {
        let (out, hit) = filter(&["</end>"], &["안녕 <", "/en", "d> tail"]);
        assert_eq!((out.concat().as_str(), hit), ("안녕 ", true));
        assert_eq!(out[0], "안녕 ");
    }

    #[test]
    fn a_false_start_is_released() {
        let (out, hit) = filter(&["###"], &["a#", "#b", "##"]);
        assert_eq!(out, ["a", "##b", "", "##"]);
        assert!(!hit);
    }

    #[test]
    fn the_earliest_of_several_stops_wins() {
        let (out, hit) = filter(&["world", "lo"], &["hello world"]);
        assert_eq!((out.concat().as_str(), hit), ("hel", true));
        assert_eq!(filter(&[""], &["abc"]).0.concat(), "abc");
    }
}
