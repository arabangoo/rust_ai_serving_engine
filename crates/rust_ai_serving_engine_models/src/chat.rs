//! Prompt templates that turn chat messages into a model-specific prompt.
//!
//! Instruct-tuned GGUF models only behave when their training-time chat
//! markup is reproduced exactly. The template also decides which special
//! tokens appear in the prompt, so chat prompts are encoded without the
//! tokenizer's automatic special tokens.
//!
//! The template a model file carries is the most faithful source, so it is
//! preferred over the bundled ones unless the manifest names a template.

use std::{collections::BTreeMap, sync::Arc};

use minijinja::{Environment, ErrorKind, Value, context, syntax::SyntaxConfig};
use rust_ai_serving_engine_core::{EngineError, Result};

/// One conversation turn as accepted by the chat surfaces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Jinja chat template embedded in a GGUF file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTemplate {
    source: Arc<str>,
    bos_token: String,
    eos_token: String,
}

impl GgufTemplate {
    /// Checks that the template compiles; None means it uses syntax the
    /// engine does not support.
    pub fn new(source: &str, bos_token: String, eos_token: String) -> Option<Self> {
        environment().template_from_str(source).ok()?;
        Some(Self {
            source: source.into(),
            bos_token,
            eos_token,
        })
    }

    fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Result<String> {
        let messages: Vec<Value> = messages
            .iter()
            .map(|message| {
                Value::from(BTreeMap::from([
                    ("role", message.role.clone()),
                    ("content", message.content.clone()),
                ]))
            })
            .collect();
        environment()
            .template_from_str(&self.source)
            .and_then(|template| {
                template.render(context! {
                    messages => messages,
                    add_generation_prompt => add_generation_prompt,
                    bos_token => self.bos_token.as_str(),
                    eos_token => self.eos_token.as_str(),
                })
            })
            .map_err(|error| {
                EngineError::InvalidGenerationConfig(format!(
                    "the model's chat template rejected the messages: {error}"
                ))
            })
    }
}

/// Jinja environment configured the way Hugging Face renders chat templates.
fn environment() -> Environment<'static> {
    let mut environment = Environment::new();
    let syntax = SyntaxConfig::builder()
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build()
        .expect("default delimiters are valid");
    environment.set_syntax(syntax);
    environment.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    environment.add_function(
        "raise_exception",
        |message: String| -> std::result::Result<Value, minijinja::Error> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, message))
        },
    );
    environment
}

/// Chat markup dialects: the bundled templates and the model's own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatTemplate {
    /// `<|im_start|>` markup used by Qwen and many ChatML fine-tunes.
    ChatMl,
    /// Llama 3 header markup with `<|eot_id|>` turn terminators.
    Llama3,
    /// `[INST]` markup used by Mistral and Llama 2 instruct models.
    MistralInstruct,
    /// The template embedded in the model file.
    Gguf(GgufTemplate),
}

impl ChatTemplate {
    /// Resolves an explicit template name recorded in a model manifest.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "chatml" => Some(Self::ChatMl),
            "llama3" => Some(Self::Llama3),
            "mistral" | "llama2" => Some(Self::MistralInstruct),
            _ => None,
        }
    }

    /// Falls back to the conventional template for a registered architecture.
    pub fn for_architecture(architecture: &str) -> Option<Self> {
        match architecture.to_ascii_lowercase().as_str() {
            "qwen3" | "qwen3-gguf" => Some(Self::ChatMl),
            "llama3" => Some(Self::Llama3),
            "llama" | "llama2" | "llama-gguf" | "mistral" | "mixtral" => {
                Some(Self::MistralInstruct)
            }
            _ => None,
        }
    }

    /// Renders the conversation and the opening of the assistant turn.
    pub fn render(&self, messages: &[ChatMessage]) -> Result<String> {
        self.render_with(messages, true)
    }

    /// Renders the conversation without opening an assistant turn, which is
    /// the longest text every continuation of it starts with.
    pub fn render_prefix(&self, messages: &[ChatMessage]) -> Result<String> {
        self.render_with(messages, false)
    }

    fn render_with(&self, messages: &[ChatMessage], generation_prompt: bool) -> Result<String> {
        if messages.is_empty() {
            return Err(EngineError::InvalidGenerationConfig(
                "chat messages must not be empty".to_owned(),
            ));
        }
        match self {
            Self::ChatMl => Ok(render_chatml(messages, generation_prompt)),
            Self::Llama3 => Ok(render_llama3(messages, generation_prompt)),
            Self::MistralInstruct => render_mistral(messages),
            Self::Gguf(template) => template.render(messages, generation_prompt),
        }
    }
}

fn render_chatml(messages: &[ChatMessage], generation_prompt: bool) -> String {
    let mut prompt = String::new();
    for message in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(&message.role);
        prompt.push('\n');
        prompt.push_str(&message.content);
        prompt.push_str("<|im_end|>\n");
    }
    if generation_prompt {
        prompt.push_str("<|im_start|>assistant\n");
    }
    prompt
}

fn render_llama3(messages: &[ChatMessage], generation_prompt: bool) -> String {
    let mut prompt = String::from("<|begin_of_text|>");
    for message in messages {
        prompt.push_str("<|start_header_id|>");
        prompt.push_str(&message.role);
        prompt.push_str("<|end_header_id|>\n\n");
        prompt.push_str(&message.content);
        prompt.push_str("<|eot_id|>");
    }
    if generation_prompt {
        prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    }
    prompt
}

fn render_mistral(messages: &[ChatMessage]) -> Result<String> {
    let mut prompt = String::from("<s>");
    let mut pending_system = String::new();
    for message in messages {
        match message.role.as_str() {
            "system" => pending_system = message.content.clone(),
            "user" => {
                let content = if pending_system.is_empty() {
                    message.content.clone()
                } else {
                    format!("{pending_system}\n\n{}", message.content)
                };
                pending_system.clear();
                prompt.push_str("[INST] ");
                prompt.push_str(&content);
                prompt.push_str(" [/INST]");
            }
            "assistant" => {
                prompt.push_str(&message.content);
                prompt.push_str("</s>");
            }
            other => {
                return Err(EngineError::InvalidGenerationConfig(format!(
                    "unsupported chat role for the Mistral template: {other}"
                )));
            }
        }
    }
    Ok(prompt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_owned(),
            content: content.to_owned(),
        }
    }

    #[test]
    fn chatml_renders_system_and_user_turns() {
        let rendered = ChatTemplate::ChatMl
            .render(&[message("system", "You are terse."), message("user", "Hi")])
            .unwrap();
        assert_eq!(
            rendered,
            "<|im_start|>system\nYou are terse.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[test]
    fn llama3_renders_headers_and_turn_terminators() {
        let rendered = ChatTemplate::Llama3
            .render(&[message("user", "Hi")])
            .unwrap();
        assert_eq!(
            rendered,
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    #[test]
    fn mistral_folds_the_system_prompt_into_the_next_user_turn() {
        let rendered = ChatTemplate::MistralInstruct
            .render(&[
                message("system", "Be brief."),
                message("user", "Hi"),
                message("assistant", "Hello."),
                message("user", "Bye"),
            ])
            .unwrap();
        assert_eq!(
            rendered,
            "<s>[INST] Be brief.\n\nHi [/INST]Hello.</s>[INST] Bye [/INST]"
        );
    }

    #[test]
    fn architecture_fallback_matches_known_families() {
        assert_eq!(
            ChatTemplate::for_architecture("qwen3"),
            Some(ChatTemplate::ChatMl)
        );
        assert_eq!(
            ChatTemplate::for_architecture("llama3"),
            Some(ChatTemplate::Llama3)
        );
        assert_eq!(
            ChatTemplate::for_architecture("mistral"),
            Some(ChatTemplate::MistralInstruct)
        );
        assert_eq!(ChatTemplate::for_architecture("bert"), None);
    }

    /// The constructs real chat templates lean on: Python string methods,
    /// slices, namespaces, whitespace control and `raise_exception`.
    const TEMPLATE: &str = r#"{{ bos_token }}
{%- if messages[0].role == 'system' %}
    {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
{%- endif %}
{%- set ns = namespace(last=0) %}
{%- for message in messages[::-1] %}
    {%- if message.role == 'user' and ns.last == 0 %}{% set ns.last = messages|length - 1 - loop.index0 %}{% endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if message.role == 'user' %}
        {{- '<|im_start|>user\n' + message.content.strip() + '<|im_end|>\n' }}
    {%- elif message.role == 'assistant' %}
        {%- set content = message.content %}
        {%- if '</think>' in content and loop.index0 < ns.last %}
            {%- set content = content.split('</think>')[-1].lstrip('\n') %}
        {%- endif %}
        {{- '<|im_start|>assistant\n' + content + '<|im_end|>\n' }}
    {%- elif message.role != 'system' %}
        {{- raise_exception('unexpected role ' + message.role) }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
"#;

    #[test]
    fn embedded_templates_render_like_hugging_face() {
        let template =
            GgufTemplate::new(TEMPLATE, "<s>".to_owned(), "</s>".to_owned()).expect("compiles");
        let template = ChatTemplate::Gguf(template);
        let messages = [
            message("system", "Be <b>brief</b>."),
            message("user", " Hi "),
            message("assistant", "<think>\nhm\n</think>\n\nHello."),
            message("user", "Bye"),
        ];
        let conversation = "<s><|im_start|>system\nBe <b>brief</b>.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHello.<|im_end|>\n\
             <|im_start|>user\nBye<|im_end|>\n";
        assert_eq!(template.render_prefix(&messages).unwrap(), conversation);
        assert_eq!(
            template.render(&messages).unwrap(),
            format!("{conversation}<|im_start|>assistant\n")
        );

        let error = template.render(&[message("tool", "x")]).unwrap_err();
        assert!(
            error.to_string().contains("unexpected role tool"),
            "{error}"
        );
    }

    #[test]
    fn templates_that_do_not_compile_are_refused() {
        assert_eq!(
            GgufTemplate::new("{% if %}", String::new(), String::new()),
            None
        );
    }

    #[test]
    fn empty_conversations_are_rejected() {
        assert!(ChatTemplate::ChatMl.render(&[]).is_err());
    }
}
