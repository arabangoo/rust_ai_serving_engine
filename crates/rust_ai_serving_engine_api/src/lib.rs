//! OpenAI-compatible HTTP surface for locally registered GGUF models.
//!
//! Loaded models are cached in a process-wide `SessionCache`; weights are
//! hashed and loaded once, not per request. Generation runs on blocking
//! worker threads, and chat streaming pushes tokens through a channel that
//! ends decoding as soon as the client disconnects.

use std::{
    convert::Infallible,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    extract::{Path, State},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use rust_ai_serving_engine_core::{
    DevicePreference, EngineError, GenerationConfig, ModelRegistry, random_seed,
};
/// Startup hook for binaries embedding this server; see its safety contract.
pub use rust_ai_serving_engine_models::threading::init_decode_thread_default;
use rust_ai_serving_engine_models::{ChatMessage, GenerationOutput, ModelSession, SessionCache};
use serde::{Deserialize, Serialize};
use tokio_stream::{StreamExt, wrappers::UnboundedReceiverStream};

#[derive(Clone)]
pub struct ApiState {
    store: PathBuf,
    device: DevicePreference,
    cache: Arc<SessionCache>,
}

impl ApiState {
    pub fn new(store: impl Into<PathBuf>, device: DevicePreference) -> Self {
        Self {
            store: store.into(),
            device,
            cache: Arc::new(SessionCache::new()),
        }
    }

    fn session(&self, id: &str) -> Result<Arc<ModelSession>, ApiError> {
        let registry = ModelRegistry::open(&self.store).map_err(api_error)?;
        self.cache
            .get_or_load(&registry, id, self.device)
            .map_err(api_error)
    }
}

pub fn router(state: ApiState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(inspect_model))
        .route("/v1/completions", post(completion))
        .route("/v1/chat/completions", post(chat_completion))
        .with_state(Arc::new(state))
}

pub async fn serve(address: SocketAddr, state: ApiState) -> Result<(), std::io::Error> {
    let listener = tokio::net::TcpListener::bind(address).await?;
    axum::serve(listener, router(state)).await
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn list_models(State(state): State<Arc<ApiState>>) -> ApiResult<ModelsResponse> {
    let registry = ModelRegistry::open(&state.store).map_err(api_error)?;
    let data = registry
        .list()
        .map_err(api_error)?
        .into_iter()
        .map(|manifest| ModelResponse {
            id: manifest.id,
            object: "model",
        })
        .collect();
    Ok(Json(ModelsResponse {
        object: "list",
        data,
    }))
}

async fn inspect_model(
    State(state): State<Arc<ApiState>>,
    Path(id): Path<String>,
) -> ApiResult<ModelResponse> {
    let registry = ModelRegistry::open(&state.store).map_err(api_error)?;
    let manifest = registry.get(&id).map_err(api_error)?;
    Ok(Json(ModelResponse {
        id: manifest.id,
        object: "model",
    }))
}

async fn completion(
    State(state): State<Arc<ApiState>>,
    Json(request): Json<CompletionRequest>,
) -> ApiResult<CompletionResponse> {
    if request.stream.unwrap_or(false) {
        return Err(ApiError::not_implemented(
            "stream=true is only implemented for /v1/chat/completions",
        ));
    }
    let cancel = CancelOnDrop::default();
    let cancelled = cancel.flag();
    let state = (*state).clone();
    let output = tokio::task::spawn_blocking(move || complete(state, request, cancelled))
        .await
        .map_err(|error| ApiError::internal(error.to_string()))??;
    Ok(Json(output))
}

/// Raises its flag when dropped. A handler holds one while it waits for a
/// generation, so a client that disconnects stops the work it asked for.
#[derive(Default)]
struct CancelOnDrop(Arc<AtomicBool>);

impl CancelOnDrop {
    fn flag(&self) -> impl FnMut() -> bool + Send + 'static {
        let flag = self.0.clone();
        move || flag.load(Ordering::Relaxed)
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn complete(
    state: ApiState,
    request: CompletionRequest,
    cancelled: impl FnMut() -> bool,
) -> Result<CompletionResponse, ApiError> {
    let session = state.session(&request.model)?;
    let prompt = session
        .tokenizer
        .encode(&request.prompt, true)
        .map_err(api_error)?;
    let (config, stop) = request.sampling.into_config();
    let output = session
        .generate(&prompt, &config, &stop, cancelled, |_| true)
        .map_err(api_error)?;
    Ok(CompletionResponse {
        id: request_id("cmpl"),
        object: "text_completion",
        created: unix_timestamp(),
        model: request.model,
        usage: Usage::from(&output),
        choices: vec![CompletionChoice {
            finish_reason: output.finish_reason.as_str(),
            text: output.text,
            index: 0,
        }],
    })
}

async fn chat_completion(
    State(state): State<Arc<ApiState>>,
    Json(request): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let state = (*state).clone();
    if !request.stream.unwrap_or(false) {
        let cancel = CancelOnDrop::default();
        let cancelled = cancel.flag();
        let output = tokio::task::spawn_blocking(move || chat_complete(state, request, cancelled))
            .await
            .map_err(|error| ApiError::internal(error.to_string()))??;
        return Ok(Json(output).into_response());
    }

    // Load the model and build the prompt before opening the SSE response, so
    // that these failures still surface as plain HTTP errors.
    let (session, prompt, request) = tokio::task::spawn_blocking(move || {
        let session = state.session(&request.model)?;
        let prompt = session
            .chat_prompt(&request.chat_messages())
            .map_err(api_error)?;
        Ok::<_, ApiError>((session, prompt, request))
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))??;

    // Unbounded on purpose: at most max_tokens events pile up, and a client
    // that reads slowly must not hold the model while others wait.
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel::<Event>();
    tokio::task::spawn_blocking(move || chat_stream(session, prompt, request, sender));
    let stream = UnboundedReceiverStream::new(receiver).map(Ok::<Event, Infallible>);
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}

fn chat_complete(
    state: ApiState,
    request: ChatCompletionRequest,
    cancelled: impl FnMut() -> bool,
) -> Result<ChatCompletionResponse, ApiError> {
    let session = state.session(&request.model)?;
    let prompt = session
        .chat_prompt(&request.chat_messages())
        .map_err(api_error)?;
    let (config, stop) = request.sampling.into_config();
    let output = session
        .generate(&prompt, &config, &stop, cancelled, |_| true)
        .map_err(api_error)?;
    Ok(ChatCompletionResponse {
        id: request_id("chatcmpl"),
        object: "chat.completion",
        created: unix_timestamp(),
        model: request.model,
        usage: Usage::from(&output),
        choices: vec![ChatChoice {
            index: 0,
            finish_reason: output.finish_reason.as_str(),
            message: ChatMessageBody {
                role: "assistant".to_owned(),
                content: output.text,
            },
        }],
    })
}

/// Runs one streaming chat generation, pushing OpenAI-style chunks into the
/// SSE channel. A closed channel (client disconnect) cancels it, also while
/// it waits for its turn or evaluates the prompt.
fn chat_stream(
    session: Arc<ModelSession>,
    prompt: Vec<u32>,
    request: ChatCompletionRequest,
    sender: tokio::sync::mpsc::UnboundedSender<Event>,
) {
    let model = request.model;
    let created = unix_timestamp();
    let id = request_id("chatcmpl");
    let chunk = |delta: serde_json::Value, finish_reason: Option<&str>| {
        Event::default().data(
            serde_json::json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }],
            })
            .to_string(),
        )
    };

    // A failed send means the client is gone; there is no one left to tell.
    let _ = sender.send(chunk(serde_json::json!({ "role": "assistant" }), None));
    let (config, stop) = request.sampling.into_config();
    let output = session.generate(
        &prompt,
        &config,
        &stop,
        || sender.is_closed(),
        |delta| {
            sender
                .send(chunk(serde_json::json!({ "content": delta }), None))
                .is_ok()
        },
    );
    let last = match output {
        Ok(output) => chunk(serde_json::json!({}), Some(output.finish_reason.as_str())),
        Err(error) => {
            let error = api_error(error);
            Event::default().data(
                serde_json::json!({
                    "error": { "message": error.message, "type": error.kind() }
                })
                .to_string(),
            )
        }
    };
    let _ = sender.send(last);
    let _ = sender.send(Event::default().data("[DONE]"));
}

/// Builds a response id that is unique per request, as OpenAI clients and
/// log correlation expect.
fn request_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let sequence = COUNTER.fetch_add(1, Ordering::Relaxed) & 0xffff;
    format!("{prefix}-{nanos:x}{sequence:04x}")
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

type ApiResult<T> = Result<Json<T>, ApiError>;

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }
    fn not_implemented(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_IMPLEMENTED,
            message: message.into(),
        }
    }
    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = self.kind();
        (
            self.status,
            Json(ErrorResponse {
                error: ErrorBody {
                    message: self.message,
                    kind,
                },
            }),
        )
            .into_response()
    }
}

impl ApiError {
    fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: message.into(),
        }
    }

    /// OpenAI-style error type derived from the HTTP status.
    fn kind(&self) -> &'static str {
        match self.status {
            StatusCode::NOT_FOUND => "not_found_error",
            status if status.is_client_error() => "invalid_request_error",
            _ => "server_error",
        }
    }
}

/// Maps engine failures to HTTP statuses: an unknown model is 404, a request
/// the caller can fix is 400, and everything else is a server-side 500.
fn api_error(error: EngineError) -> ApiError {
    let message = error.to_string();
    match error {
        EngineError::ModelNotFound(_) => ApiError::not_found(message),
        EngineError::InvalidModelId(_)
        | EngineError::InvalidGenerationConfig(_)
        | EngineError::ContextLengthExceeded { .. }
        | EngineError::UnsupportedFormat(_)
        | EngineError::UnsupportedArchitecture(_) => ApiError::bad_request(message),
        _ => ApiError::internal(message),
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}
#[derive(Serialize)]
struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelResponse>,
}
#[derive(Serialize)]
struct ModelResponse {
    id: String,
    object: &'static str,
}

/// OpenAI's `stop` accepts either one string or a list of strings.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum StopField {
    One(String),
    Many(Vec<String>),
}

impl StopField {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(stop) => vec![stop],
            Self::Many(stops) => stops,
        }
    }
}

/// Generation parameters shared by both completion endpoints. `top_k`,
/// `min_p` and `repetition_penalty` extend the OpenAI set.
#[derive(Default, Deserialize)]
struct SamplingFields {
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    seed: Option<u64>,
    stop: Option<StopField>,
}

impl SamplingFields {
    /// Fills in defaults; returns the config and the stop strings.
    fn into_config(self) -> (GenerationConfig, Vec<String>) {
        let defaults = GenerationConfig::default();
        let config = GenerationConfig {
            max_tokens: self.max_tokens.unwrap_or(defaults.max_tokens),
            temperature: self.temperature.unwrap_or(defaults.temperature),
            top_k: self.top_k.or(defaults.top_k),
            top_p: self.top_p,
            min_p: self.min_p,
            repetition_penalty: self
                .repetition_penalty
                .unwrap_or(defaults.repetition_penalty),
            presence_penalty: self.presence_penalty.unwrap_or(defaults.presence_penalty),
            frequency_penalty: self.frequency_penalty.unwrap_or(defaults.frequency_penalty),
            seed: self.seed.unwrap_or_else(random_seed),
            stop_tokens: Vec::new(),
        };
        let stop = self.stop.map(StopField::into_vec).unwrap_or_default();
        (config, stop)
    }
}

#[derive(Deserialize)]
struct CompletionRequest {
    model: String,
    prompt: String,
    #[serde(flatten)]
    sampling: SamplingFields,
    stream: Option<bool>,
}
#[derive(Serialize)]
struct CompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<CompletionChoice>,
    usage: Usage,
}
#[derive(Serialize)]
struct CompletionChoice {
    text: String,
    index: usize,
    finish_reason: &'static str,
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessageBody>,
    #[serde(flatten)]
    sampling: SamplingFields,
    stream: Option<bool>,
}

impl ChatCompletionRequest {
    fn chat_messages(&self) -> Vec<ChatMessage> {
        self.messages
            .iter()
            .map(|message| ChatMessage {
                role: message.role.clone(),
                content: message.content.clone(),
            })
            .collect()
    }
}
#[derive(Clone, Deserialize, Serialize)]
struct ChatMessageBody {
    role: String,
    content: String,
}
#[derive(Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
}
#[derive(Serialize)]
struct ChatChoice {
    index: usize,
    message: ChatMessageBody,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetails,
}
#[derive(Serialize)]
struct PromptTokensDetails {
    /// Prompt tokens reused from an earlier request or a snapshot.
    cached_tokens: usize,
}

impl From<&GenerationOutput> for Usage {
    fn from(output: &GenerationOutput) -> Self {
        Self {
            prompt_tokens: output.prompt_tokens,
            completion_tokens: output.completion_tokens,
            total_tokens: output.prompt_tokens + output.completion_tokens,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: output.cached_tokens,
            },
        }
    }
}
#[derive(Serialize)]
struct ErrorResponse {
    error: ErrorBody,
}
#[derive(Serialize)]
struct ErrorBody {
    message: String,
    #[serde(rename = "type")]
    kind: &'static str,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_field_accepts_string_or_list() {
        let one: StopField = serde_json::from_str("\"END\"").unwrap();
        assert_eq!(one.into_vec(), vec!["END".to_owned()]);
        let many: StopField = serde_json::from_str("[\"a\", \"b\"]").unwrap();
        assert_eq!(many.into_vec(), vec!["a".to_owned(), "b".to_owned()]);
    }

    #[test]
    fn sampling_fields_reach_the_generation_config() {
        let request: ChatCompletionRequest = serde_json::from_str(
            r#"{"model": "m", "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 18446744073709551615, "temperature": 0.2, "top_p": 0.9,
                "min_p": 0.05, "repetition_penalty": 1.1, "presence_penalty": 0.5,
                "frequency_penalty": -0.5, "seed": 7, "stop": ["a"], "stream": true,
                "user": "ignored"}"#,
        )
        .unwrap();
        assert_eq!(request.stream, Some(true));
        let (config, stop) = request.sampling.into_config();
        assert_eq!(stop, ["a"]);
        assert_eq!(
            config,
            GenerationConfig {
                max_tokens: usize::MAX,
                temperature: 0.2,
                top_k: Some(40),
                top_p: Some(0.9),
                min_p: Some(0.05),
                repetition_penalty: 1.1,
                presence_penalty: 0.5,
                frequency_penalty: -0.5,
                seed: 7,
                stop_tokens: Vec::new(),
            }
        );
    }

    #[test]
    fn dropping_a_request_raises_its_cancel_flag() {
        let cancel = CancelOnDrop::default();
        let mut cancelled = cancel.flag();
        assert!(!cancelled());
        drop(cancel);
        assert!(cancelled());
    }
}
