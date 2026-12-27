use clap::{Args, Parser, Subcommand, ValueEnum};
use rust_ai_serving_engine_api::{ApiState, init_decode_thread_default, serve};
use rust_ai_serving_engine_core::{
    DevicePreference, HuggingFaceHub, ModelKind, ModelRegistry, RuntimeDevice, TokenDecoder,
};
use rust_ai_serving_engine_models::{ChatMessage, SessionCache, SnapshotInfo, gpu, profiling};
use std::{path::PathBuf, process::ExitCode, time::Instant};

#[derive(Debug, Parser)]
#[command(
    name = "rust-ai-serving-engine",
    version,
    about = "Rust local model runtime registry"
)]
struct Cli {
    #[arg(long, global = true, default_value = ".rust_ai_serving_engine")]
    store: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Model {
        #[command(subcommand)]
        command: ModelCommand,
    },
    Runtime {
        #[command(subcommand)]
        command: RuntimeCommand,
    },
    Serve(ServeArgs),
    /// Evaluates a long prompt beginning once and stores the result, so that
    /// later prompts starting with it answer without re-reading it.
    Snapshot(SnapshotArgs),
    /// Measures load time, prefill and decode throughput and prints JSON.
    Bench(BenchArgs),
}

#[derive(Debug, Args)]
#[command(group = clap::ArgGroup::new("source").required(true))]
struct SnapshotArgs {
    /// Registered model id.
    #[arg(long)]
    id: String,
    /// Name to store the snapshot under; an existing one is replaced.
    #[arg(long)]
    name: String,
    /// Text file used as the system message of later chats.
    #[arg(long, group = "source")]
    system_file: Option<PathBuf>,
    /// Text file later completion prompts start with.
    #[arg(long, group = "source")]
    prompt_file: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = CliDevicePreference::Auto)]
    device: CliDevicePreference,
}

#[derive(Debug, Args)]
struct BenchArgs {
    /// Registered model id.
    #[arg(long)]
    id: String,
    /// Prompt lengths in tokens, comma separated.
    #[arg(long, value_delimiter = ',', default_value = "64,256,1024")]
    prompt_tokens: Vec<usize>,
    /// Tokens decoded greedily after each prefill.
    #[arg(long, default_value_t = 32)]
    gen_tokens: usize,
    /// Runs per prompt length; the median is reported.
    #[arg(long, default_value_t = 3)]
    repeats: usize,
    #[arg(long, value_enum, default_value_t = CliDevicePreference::Auto)]
    device: CliDevicePreference,
}

#[derive(Debug, Args)]
struct ServeArgs {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(long, value_enum, default_value_t = CliDevicePreference::Auto)]
    device: CliDevicePreference,
}

#[derive(Debug, Subcommand)]
enum ModelCommand {
    Import(ImportArgs),
    Pull(PullArgs),
    AttachTokenizer(AttachTokenizerArgs),
    List,
    Inspect { id: String },
    Verify { id: String },
}

#[derive(Debug, Args)]
struct PullArgs {
    #[arg(long)]
    repo: String,
    #[arg(long)]
    file: String,
    #[arg(long)]
    id: String,
    #[arg(long, value_enum, default_value_t = CliModelKind::Generator)]
    kind: CliModelKind,
    #[arg(long)]
    architecture: Option<String>,
    #[arg(long)]
    context_length: Option<u32>,
    #[arg(long)]
    chat_template: Option<String>,
    /// Repository to fetch tokenizer.json from (defaults to --repo when
    /// --tokenizer-file is given).
    #[arg(long)]
    tokenizer_repo: Option<String>,
    /// tokenizer.json artifact to download and attach after registration.
    #[arg(long)]
    tokenizer_file: Option<String>,
}

#[derive(Debug, Args)]
struct AttachTokenizerArgs {
    id: String,
    #[arg(long)]
    tokenizer: PathBuf,
}

#[derive(Debug, Subcommand)]
enum RuntimeCommand {
    Probe {
        #[arg(long, value_enum, default_value_t = CliDevicePreference::Auto)]
        device: CliDevicePreference,
    },
}

#[derive(Debug, Args)]
struct ImportArgs {
    path: PathBuf,
    #[arg(long)]
    id: String,
    #[arg(long, value_enum, default_value_t = CliModelKind::Generator)]
    kind: CliModelKind,
    #[arg(long)]
    architecture: Option<String>,
    #[arg(long)]
    context_length: Option<u32>,
    #[arg(long)]
    chat_template: Option<String>,
}

#[derive(Clone, Debug, ValueEnum)]
enum CliModelKind {
    Generator,
    Embedding,
}

#[derive(Clone, Debug, ValueEnum)]
enum CliDevicePreference {
    Auto,
    Cpu,
    Cuda,
    Metal,
}

impl From<CliModelKind> for ModelKind {
    fn from(value: CliModelKind) -> Self {
        match value {
            CliModelKind::Generator => Self::Generator,
            CliModelKind::Embedding => Self::Embedding,
        }
    }
}

impl From<CliDevicePreference> for DevicePreference {
    fn from(value: CliDevicePreference) -> Self {
        match value {
            CliDevicePreference::Auto => Self::Auto,
            CliDevicePreference::Cpu => Self::Cpu,
            CliDevicePreference::Cuda => Self::Cuda,
            CliDevicePreference::Metal => Self::Metal,
        }
    }
}

fn main() -> ExitCode {
    // A copy of this program tests the GPU; it ends here.
    gpu::probe_hook();
    let cli = Cli::parse();
    // SAFETY: this is the only thread; the async runtime is built below.
    unsafe { init_decode_thread_default() };
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run(cli)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let registry = ModelRegistry::open(cli.store)?;
    match cli.command {
        Command::Model { command } => match command {
            ModelCommand::Import(args) => {
                let imported = registry.import_local(
                    args.id,
                    args.path,
                    args.kind.into(),
                    args.architecture,
                    args.context_length,
                    args.chat_template,
                )?;
                println!("registered {}", imported.manifest.id);
                println!("manifest: {}", imported.manifest_path.display());
                println!("sha256: {}", imported.manifest.sha256);
            }
            ModelCommand::Pull(args) => {
                let weights = HuggingFaceHub.download(&args.repo, &args.file)?;
                let imported = registry.import_local(
                    &args.id,
                    weights,
                    args.kind.into(),
                    args.architecture,
                    args.context_length,
                    args.chat_template,
                )?;
                println!("downloaded and registered {}", imported.manifest.id);
                println!("manifest: {}", imported.manifest_path.display());
                if let Some(tokenizer_file) = args.tokenizer_file {
                    let tokenizer_repo = args.tokenizer_repo.as_deref().unwrap_or(&args.repo);
                    let tokenizer = HuggingFaceHub.download(tokenizer_repo, &tokenizer_file)?;
                    registry.attach_tokenizer(&args.id, tokenizer)?;
                    println!("attached tokenizer from {tokenizer_repo}/{tokenizer_file}");
                }
            }
            ModelCommand::AttachTokenizer(args) => {
                let manifest = registry.attach_tokenizer(&args.id, &args.tokenizer)?;
                println!("attached tokenizer to {}", manifest.id);
            }
            ModelCommand::List => {
                for model in registry.list()? {
                    println!(
                        "{}\t{:?}\t{:?}\t{}",
                        model.id, model.kind, model.format, model.weights
                    );
                }
            }
            ModelCommand::Inspect { id } => {
                println!("{}", toml::to_string_pretty(&registry.get(&id)?)?);
            }
            ModelCommand::Verify { id } => {
                let model = registry.verify(&id)?;
                println!("verified {} ({})", model.id, model.sha256);
            }
        },
        Command::Runtime { command } => match command {
            RuntimeCommand::Probe { device } => {
                let runtime = RuntimeDevice::select(device.into())?;
                runtime.smoke_test()?;
                println!("backend: {:?}", runtime.kind());
                println!("accelerated: {}", runtime.is_accelerated());
                println!("tensor_smoke_test: passed");
                if !runtime.is_cpu_only() && !runtime.is_accelerated() {
                    println!("prompt_gpu: {}", gpu::status());
                }
            }
        },
        Command::Serve(args) => {
            let address = format!("{}:{}", args.host, args.port).parse()?;
            println!("serving OpenAI-compatible endpoints on http://{address}");
            serve(
                address,
                ApiState::new(registry.root().to_owned(), args.device.into()),
            )
            .await?;
        }
        Command::Snapshot(args) => {
            let saved = tokio::task::spawn_blocking(move || snapshot(&registry, args))
                .await?
                .map_err(|error| error.to_string())?;
            println!(
                "stored {} tokens ({} MiB) in {}",
                saved.tokens,
                saved.bytes >> 20,
                saved.path.display()
            );
        }
        Command::Bench(args) => {
            let report = tokio::task::spawn_blocking(move || bench(&registry, args))
                .await?
                .map_err(|error| error.to_string())?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}

/// Text tokenized and cycled to build prompts of an exact token length.
/// Mixed English and Korean so the token mix resembles real prompts.
const BENCH_TEXT: &str = "Local inference keeps data on the device and works offline. \
    로컬 추론은 데이터를 기기 안에 두고 인터넷 없이도 동작한다. \
    A serving engine loads quantized weights once, evaluates the prompt, and then \
    decodes one token at a time. 서빙 엔진은 양자화된 가중치를 한 번 올리고, \
    프롬프트를 계산한 뒤, 토큰을 하나씩 만들어 낸다. ";

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index as u32)
        .unwrap_or(0)
}

/// Highest logits after prefill, recorded so two builds (or another engine)
/// can be compared on the same prompt.
fn top_logits(logits: &[f32], count: usize) -> Vec<serde_json::Value> {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    let count = count.min(indexed.len());
    if count == 0 {
        return Vec::new();
    }
    indexed.select_nth_unstable_by(count - 1, |left, right| right.1.total_cmp(&left.1));
    indexed.truncate(count);
    indexed.sort_by(|left, right| right.1.total_cmp(&left.1));
    indexed
        .into_iter()
        .map(|(token, logit)| serde_json::json!({ "token": token, "logit": logit }))
        .collect()
}

fn snapshot(
    registry: &ModelRegistry,
    args: SnapshotArgs,
) -> Result<SnapshotInfo, Box<dyn std::error::Error + Send + Sync>> {
    let session =
        SessionCache::new().get_or_load(registry, &args.id, args.device.clone().into())?;
    let prefix = if let Some(path) = args.system_file {
        session.chat_prefix(&[ChatMessage {
            role: "system".to_owned(),
            content: std::fs::read_to_string(path)?,
        }])?
    } else {
        let path = args.prompt_file.expect("clap requires one source");
        session
            .tokenizer
            .encode(&std::fs::read_to_string(path)?, true)?
    };
    Ok(session.save_snapshot(&args.name, &prefix)?)
}

fn bench(
    registry: &ModelRegistry,
    args: BenchArgs,
) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
    if args.repeats == 0 || args.gen_tokens == 0 {
        return Err("--repeats and --gen-tokens must be greater than zero".into());
    }
    let manifest = registry.get(&args.id)?;
    let cache = SessionCache::new();
    let load_started = Instant::now();
    let session = cache.get_or_load(registry, &args.id, args.device.clone().into())?;
    let load_seconds = load_started.elapsed().as_secs_f64();

    let base = session.tokenizer.encode(BENCH_TEXT, false)?;
    if base.is_empty() {
        return Err("the tokenizer produced no tokens for the benchmark text".into());
    }
    let context_length = session.context_length();
    let results = session
        .with_decoder(&[], &mut || false, |decoder, _| {
            args.prompt_tokens
                .iter()
                .filter(|&&tokens| tokens > 0)
                .map(|&tokens| match context_length {
                    Some(context) if tokens + args.gen_tokens + BENCH_FOLLOW_UP > context => {
                        Ok(serde_json::json!({
                            "prompt_tokens": tokens,
                            "skipped": format!("does not fit the context of {context} tokens"),
                        }))
                    }
                    _ => bench_prompt(decoder, &base, tokens, &args),
                })
                .collect::<rust_ai_serving_engine_core::Result<Vec<_>>>()
        })?
        .expect("never cancelled");

    // All zero unless the process runs with RASE_PROFILE=1.
    let profile: serde_json::Value = serde_json::from_str(&profiling::snapshot(true))?;
    Ok(serde_json::json!({
        "engine_version": env!("CARGO_PKG_VERSION"),
        "model": args.id,
        "architecture": manifest.architecture,
        "weights_sha256": manifest.sha256,
        "context_length": context_length,
        "candle_num_threads": std::env::var("CANDLE_NUM_THREADS").ok(),
        "load_seconds": load_seconds,
        "gpu": session.gpu_status(),
        "profile": profiling::enabled().then_some(profile),
        "results": results,
    }))
}

/// New tokens in the follow-up prompt that measures prefix reuse.
const BENCH_FOLLOW_UP: usize = 32;

fn bench_prompt(
    decoder: &mut dyn TokenDecoder,
    base: &[u32],
    prompt_tokens: usize,
    args: &BenchArgs,
) -> rust_ai_serving_engine_core::Result<serde_json::Value> {
    let prompt: Vec<u32> = base.iter().copied().cycle().take(prompt_tokens).collect();
    // The same beginning followed by something else, as in a second question
    // about one document.
    let mut follow_up = prompt.clone();
    follow_up.extend(base.iter().rev().cycle().take(BENCH_FOLLOW_UP));

    let mut prefill_seconds = Vec::new();
    let mut decode_seconds = Vec::new();
    let mut follow_up_seconds = Vec::new();
    let mut follow_up_cached = 0;
    let mut top = Vec::new();
    let mut generated = Vec::new();
    for run in 0..args.repeats {
        // Prefix reuse would turn every run after the first into a no-op.
        decoder.reset();
        let started = Instant::now();
        let mut logits = decoder.prefill(&prompt)?;
        prefill_seconds.push(started.elapsed().as_secs_f64());
        if run == 0 {
            top = top_logits(&logits, 5);
        }
        let mut tokens = Vec::with_capacity(args.gen_tokens);
        let started = Instant::now();
        for _ in 0..args.gen_tokens {
            let token = argmax(&logits);
            tokens.push(token);
            logits = decoder.decode(token)?;
        }
        decode_seconds.push(started.elapsed().as_secs_f64());
        if run == 0 {
            generated = tokens;
        }
        let started = Instant::now();
        decoder.prefill(&follow_up)?;
        follow_up_seconds.push(started.elapsed().as_secs_f64());
        follow_up_cached = decoder.cached_prompt_tokens();
    }
    let prefill = median(prefill_seconds);
    let decode = median(decode_seconds);
    Ok(serde_json::json!({
        "prompt_tokens": prompt_tokens,
        "gen_tokens": args.gen_tokens,
        "repeats": args.repeats,
        "prefill_seconds": prefill,
        "prefill_tokens_per_second": prompt_tokens as f64 / prefill,
        "decode_seconds": decode,
        "decode_tokens_per_second": args.gen_tokens as f64 / decode,
        "follow_up_prefill_seconds": median(follow_up_seconds),
        "follow_up_cached_tokens": follow_up_cached,
        "top_logits_after_prefill": top,
        "greedy_tokens": generated,
    }))
}
