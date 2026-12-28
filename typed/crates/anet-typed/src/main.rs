//! `anet-typed`: run open decision models locally.
//!
//! One binary is the CLI, the daemon (`anet-typed serve`) and the per-model runner the daemon spawns
//! (`anet-typed runner`, hidden). The CLI and the daemon never load ONNX Runtime themselves: only
//! runner processes do, so a GPU provider is never registered in-process here.

#[cfg(feature = "dev")]
mod commands;
#[cfg(feature = "dev")]
mod daemon;
#[cfg(feature = "dev")]
mod development;
#[cfg(feature = "dev")]
mod mcp;
#[cfg(feature = "dev")]
use anet_typed_api::presets;
#[cfg(feature = "dev")]
mod modelfile;
#[cfg(feature = "dev")]
mod render;
#[cfg(feature = "dev")]
mod run;
#[cfg(feature = "dev")]
mod update;

use std::io::IsTerminal;
#[cfg(feature = "dev")]
use std::path::PathBuf;

#[cfg(feature = "dev")]
use anet_typed_server::config::VERSION;
use anyhow::{Context, Result};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "anet-typed",
    about = "Run open decision models locally",
    disable_version_flag = true,
    arg_required_else_help = true
)]
struct Cli {
    /// Show version information
    #[arg(short = 'v', long = "version")]
    version: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Start anet-typed
    #[cfg(feature = "dev")]
    Serve,
    /// Run a model: answer questions about a state, or start a REPL
    #[cfg(feature = "dev")]
    Run(run::RunArgs),
    /// Pull a model from a registry
    ///
    /// With a digest, the manifest is fetched by that digest and checked against it before
    /// anything is stored: `laya:en@sha256:<hex>` stores that exact version under `laya:en`
    /// even after the tag has moved, and `laya@sha256:<hex>` stores it as `laya@sha256:<hex>`
    /// (the tag `sha256-<hex>`). A registry serves the manifests it keeps by digest; the public
    /// one keeps every manifest published under a tag.
    #[cfg(feature = "dev")]
    Pull {
        /// [host/][namespace/]model[:tag][@sha256:<hex>]
        model: String,
        /// Accepted for Ollama compatibility; use an http:// host in the name for dev registries
        #[arg(long)]
        insecure: bool,
    },
    /// List models
    #[cfg(feature = "dev")]
    #[command(visible_alias = "ls")]
    List,
    /// List running models
    #[cfg(feature = "dev")]
    Ps,
    /// Show information for a model
    #[cfg(feature = "dev")]
    Show {
        model: String,
        /// Show the model's built-in questions
        #[arg(long)]
        questions: bool,
        /// Show the license
        #[arg(long)]
        license: bool,
        /// Show a Modelfile that recreates the model
        #[arg(long)]
        modelfile: bool,
        /// Show the parameters
        #[arg(long)]
        parameters: bool,
    },
    /// Remove a model
    #[cfg(feature = "dev")]
    Rm {
        #[arg(required = true)]
        models: Vec<String>,
    },
    /// Copy a model
    #[cfg(feature = "dev")]
    Cp { source: String, destination: String },
    /// Stop a running model, or without one the server (which unloads every model)
    #[cfg(feature = "dev")]
    Stop { model: Option<String> },
    /// Serve the local models to AI agents over the Model Context Protocol
    #[cfg(feature = "dev")]
    Mcp {
        /// Serve streamable HTTP at ADDR/mcp instead of stdio (default address 127.0.0.1:11436)
        #[arg(long, value_name = "ADDR", num_args = 0..=1, default_missing_value = "127.0.0.1:11436")]
        http: Option<String>,
    },
    /// Manage presets: named question sets for `run --preset` and `/api/decide`
    #[cfg(feature = "dev")]
    #[command(subcommand)]
    Preset(PresetCommand),
    /// Update anet-typed to the latest release
    #[cfg(feature = "dev")]
    Update {
        /// Only say whether a newer release exists
        #[arg(long)]
        check: bool,
    },
    /// Create a model from a Modelfile
    #[cfg(feature = "dev")]
    Create {
        name: String,
        /// Name of the Modelfile
        #[arg(short = 'f', long = "file", default_value = "Modelfile")]
        file: PathBuf,
    },
    /// Internal: the GGUF runtime build this installation loads for GGUF models, and the devices it
    /// finds (JSON).
    #[cfg(feature = "dev")]
    #[command(hide = true)]
    LlamaDevices,
    /// Internal: serve one loaded model for the daemon.
    #[cfg(feature = "dev")]
    #[command(hide = true)]
    Runner {
        /// Serve the anet service over the private channel on standard input, loading the
        /// files it hands over (specs/0047); takes no other argument.
        #[arg(long, conflicts_with_all = ["graph_fp32", "graph_fp16", "vision_graph", "tokenizer", "gguf", "mmproj", "llama_dir", "decision", "arch", "weights", "threads"])]
        channel: bool,
        #[arg(long)]
        graph_fp32: Option<PathBuf>,
        #[arg(long)]
        graph_fp16: Option<PathBuf>,
        /// A vision model's image graph
        #[arg(long)]
        vision_graph: Option<PathBuf>,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// A GGUF model (the GGUF runtime) instead of an ONNX graph
        #[arg(long)]
        gguf: Option<PathBuf>,
        /// Matching multimodal projector for a Winnow GGUF model
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// The GGUF runtime's libraries, for a GGUF model
        #[arg(long)]
        llama_dir: Option<PathBuf>,
        #[arg(long, required_unless_present = "channel")]
        decision: Option<PathBuf>,
        /// The arch layer, for the MLX engine
        #[arg(long)]
        arch: Option<PathBuf>,
        /// The weights files, for the MLX engine (one `--weights` per file, in the arch layer's order)
        #[arg(long)]
        weights: Vec<PathBuf>,
        /// auto, cpu, cuda, cuda:<n>, rocm, rocm:<n>, vulkan, vulkan:<n> or metal
        #[arg(long, default_value = "auto")]
        device: anet_typed_runner::server::DeviceRequest,
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Internal: serve the anet service over the private channel on standard input (specs/0047).
    #[cfg(not(feature = "dev"))]
    #[command(hide = true)]
    Runner {
        #[arg(long, required = true)]
        channel: bool,
    },
}

/// Logs at the levels in `ANET_TYPED_LOG` (else `default`) to stderr, or to `<log_dir>/server.log`.
fn logging(default: &str, log_dir: Option<&std::path::Path>) -> Result<()> {
    let builder = tracing_subscriber::fmt().with_env_filter(
        tracing_subscriber::EnvFilter::try_from_env("ANET_TYPED_LOG")
            .unwrap_or_else(|_| default.into()),
    );
    match log_dir {
        Some(dir) => {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
            let path = dir.join("server.log");
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .with_context(|| format!("opening {}", path.display()))?;
            builder.with_ansi(false).with_writer(file).init();
        }
        // No colour codes when stderr is a pipe: a runner's stderr is read by the daemon, and the
        // daemon's by systemd's journal or a log file.
        None => builder
            .with_ansi(std::io::stderr().is_terminal())
            .with_writer(std::io::stderr)
            .init(),
    }
    Ok(())
}

/// `anet-typed -v`: the server's version, and the client's when they differ (as Ollama prints it).
#[cfg(feature = "dev")]
async fn version() {
    let server = match anet_typed_api::Client::from_env() {
        Ok(c) => c.version().await.ok().map(|v| v.version),
        Err(error) => {
            eprintln!("Warning: {error}");
            None
        }
    };
    match server {
        Some(v) => {
            println!("anet-typed version is {v}");
            if v != VERSION {
                eprintln!("Warning: client version is {VERSION}");
            }
        }
        None => {
            eprintln!("Warning: could not connect to a running anet-typed instance");
            eprintln!("Warning: client version is {VERSION}");
        }
    }
}

/// `Cli::parse`, plus the questions of `run --ask`, which need the flags' order.
fn parse_cli<I, T>(args: I) -> Result<Cli, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let matches = Cli::command().try_get_matches_from(args)?;
    #[cfg(feature = "dev")]
    let mut cli = Cli::from_arg_matches(&matches)?;
    #[cfg(not(feature = "dev"))]
    let cli = Cli::from_arg_matches(&matches)?;
    #[cfg(feature = "dev")]
    if let (Some(Command::Run(r)), Some(("run", m))) = (&mut cli.command, matches.subcommand()) {
        r.asked = run::asked_questions(m).map_err(|e| {
            Cli::command().error(clap::error::ErrorKind::ValueValidation, e.to_string())
        })?;
    }
    Ok(cli)
}

#[cfg(feature = "dev")]
fn main() -> Result<()> {
    // SAFETY: the first statement of `main`; no other thread exists yet.
    unsafe { anet_typed_runner::prepare_process() };
    let cli = parse_cli(std::env::args_os()).unwrap_or_else(|e| e.exit());
    let rt = tokio::runtime::Runtime::new()?;
    if cli.version {
        rt.block_on(version());
        return Ok(());
    }
    let Some(command) = cli.command else {
        return Ok(());
    };
    match command {
        Command::Runner { channel: true, .. } => {
            logging("info,ort=warn", None)?;
            anet_typed_runner::channel::run_channel()?;
        }
        Command::Runner {
            channel: false,
            graph_fp32,
            graph_fp16,
            vision_graph,
            tokenizer,
            gguf,
            mmproj,
            llama_dir,
            decision,
            arch,
            weights,
            device,
            threads,
        } => {
            development::require_development_switch("running the HTTP runner")?;
            logging("info,ort=warn", None)?;
            let decision = decision.context("the runner needs --decision")?;
            rt.block_on(anet_typed_runner::server::run(
                anet_typed_runner::server::RunnerConfig {
                    graph_fp32: graph_fp32.map(Into::into),
                    graph_fp16: graph_fp16.map(Into::into),
                    vision_graph: vision_graph.map(Into::into),
                    tokenizer,
                    gguf,
                    mmproj,
                    llama_dir,
                    ort_runtime_dir: None,
                    decision,
                    arch,
                    weights,
                    device,
                    threads,
                },
            ))?;
        }
        Command::LlamaDevices => {
            logging("warn", None)?;
            // Found the way the daemon finds them: the libraries next to this executable (or in
            // $ANET_TYPED_LIBRARY_PATH), the CUDA backend in the CUDA pack.
            let exe = std::env::current_exe()?;
            let dir = anet_typed_server::launch::llama_dir(&exe).ok_or_else(|| {
                anyhow::anyhow!(
                    "this installation of anet-typed has no GGUF runtime libraries (lib/anet-typed/llama)"
                )
            })?;
            let cuda = anet_typed_server::launch::cuda_dir(&exe)
                .map(|d| d.join(anet_typed_runner::llama::CUDA_BACKEND))
                .filter(|p| p.is_file());
            let rocm = anet_typed_server::launch::rocm_dir(&exe)
                .map(|d| d.join(anet_typed_runner::llama::ROCM_BACKEND))
                .filter(|p| p.is_file());
            let found = anet_typed_runner::llama::probe(&anet_typed_runner::llama::Libraries {
                dir,
                cuda,
                rocm,
            })?;
            println!("{}", serde_json::to_string_pretty(&found)?);
        }
        Command::Serve => {
            let config = anet_typed_server::config::ServerConfig::from_env()?;
            logging("info", config.log_dir.as_deref())?;
            rt.block_on(daemon::serve(config))?;
        }
        Command::Mcp { http } => {
            // stdout is the MCP channel over stdio: logs go to stderr, and only warnings.
            logging("warn", None)?;
            match http {
                Some(addr) => rt.block_on(mcp::serve_http(&addr))?,
                None => rt.block_on(mcp::serve_stdio())?,
            }
        }
        // Without a model, `stop` must not start a server just to stop it.
        Command::Stop { model: None } => rt.block_on(daemon::stop_server())?,
        Command::Run(args) => run::run(&rt, args)?,
        // Updating needs no server.
        Command::Update { check } => rt.block_on(update::update(check))?,
        command => rt.block_on(client_command(command))?,
    }
    Ok(())
}

#[cfg(not(feature = "dev"))]
fn main() -> Result<()> {
    // SAFETY: the first statement of `main`; no other thread exists yet.
    unsafe { anet_typed_runner::prepare_process() };
    let cli = parse_cli(std::env::args_os()).unwrap_or_else(|e| e.exit());
    if cli.version {
        println!("anet-typed version is {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let Some(command) = cli.command else {
        return Ok(());
    };
    match command {
        Command::Runner { channel: true } => {
            logging("info,ort=warn", None)?;
            anet_typed_runner::channel::run_channel()?;
        }
        Command::Runner { channel: false } => {
            anyhow::bail!("the production runner only supports `runner --channel`");
        }
    }
    Ok(())
}

#[cfg(feature = "dev")]
async fn client_command(command: Command) -> Result<()> {
    let client = daemon::client().await?;
    match command {
        Command::Pull { model, insecure } => commands::pull(&client, &model, insecure).await,
        Command::List => commands::list(&client).await,
        Command::Ps => commands::ps(&client).await,
        Command::Show {
            model,
            questions,
            license,
            modelfile,
            parameters,
        } => {
            let only = commands::ShowOnly {
                questions,
                license,
                modelfile,
                parameters,
            };
            commands::show(&client, &model, only).await
        }
        Command::Rm { models } => commands::rm(&client, &models).await,
        Command::Cp {
            source,
            destination,
        } => commands::cp(&client, &source, &destination).await,
        Command::Stop { model: Some(model) } => commands::stop(&client, &model).await,
        Command::Create { name, file } => commands::create(&client, &name, &file).await,
        Command::Preset(cmd) => match cmd {
            PresetCommand::List => commands::preset_list(&client).await,
            PresetCommand::Show { name } => commands::preset_show(&client, &name).await,
            PresetCommand::Create {
                name,
                questions,
                description,
            } => commands::preset_create(&client, &name, &questions, description).await,
            PresetCommand::Rm { names } => commands::preset_rm(&client, &names).await,
        },
        Command::Serve
        | Command::Run(_)
        | Command::Runner { .. }
        | Command::LlamaDevices
        | Command::Mcp { .. }
        | Command::Update { .. }
        | Command::Stop { model: None } => {
            unreachable!("handled in main")
        }
    }
}

#[cfg(feature = "dev")]
#[derive(Subcommand)]
enum PresetCommand {
    /// List built-in and custom presets
    #[command(visible_alias = "ls")]
    List,
    /// Print a preset's questions (JSON)
    Show { name: String },
    /// Create or replace a custom preset
    Create {
        name: String,
        /// The questions: a JSON file, `@file` (`@-` for stdin), or inline JSON starting with `{`
        #[arg(long, value_name = "FILE|JSON")]
        questions: String,
        /// One line on what the preset decides
        #[arg(long)]
        description: Option<String>,
    },
    /// Delete custom presets (built-in ones cannot be deleted)
    Rm {
        #[arg(required = true)]
        names: Vec<String>,
    },
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "dev")]
    use std::path::Path;

    use super::*;

    fn parse(args: &[&str]) -> Cli {
        parse_cli(std::iter::once("anet-typed").chain(args.iter().copied()))
            .unwrap_or_else(|e| panic!("{args:?}: {e}"))
    }

    #[cfg(not(feature = "dev"))]
    #[test]
    fn production_build_only_accepts_runner_channel() {
        assert!(matches!(
            parse(&["runner", "--channel"]).command,
            Some(Command::Runner { channel: true })
        ));
        for rejected in [
            &["runner"][..],
            &["serve"][..],
            &["pull", "laya"][..],
            &["mcp"][..],
            &["update"][..],
        ] {
            assert!(
                parse_cli(std::iter::once("anet-typed").chain(rejected.iter().copied())).is_err(),
                "{rejected:?}"
            );
        }
    }

    #[cfg(feature = "dev")]
    #[test]
    fn run_arguments() {
        let Some(Command::Run(r)) = parse(&[
            "run",
            "laya",
            "--preset",
            "triage",
            "--format",
            "json",
            "--keepalive",
            "10m",
            "--verbose",
            "I",
            "was",
            "charged",
            "twice",
        ])
        .command
        else {
            panic!()
        };
        assert_eq!(r.model, "laya");
        assert_eq!(r.state.join(" "), "I was charged twice");
        assert_eq!(r.preset.as_deref(), Some("triage"));
        assert_eq!(r.format, run::Format::Json);
        assert_eq!(
            r.keepalive,
            Some(anet_typed_api::KeepAlive::For(
                std::time::Duration::from_secs(600)
            ))
        );
        assert!(r.verbose && !r.state_json);
        let Some(Command::Run(r)) = parse(&[
            "run",
            "laya",
            "--questions",
            "q.json",
            "--state-json",
            "--keepalive",
            "-1",
        ])
        .command
        else {
            panic!()
        };
        assert_eq!(r.questions.as_deref(), Some("q.json"));
        assert_eq!(r.keepalive, Some(anet_typed_api::KeepAlive::Forever));
        assert!(r.state.is_empty() && r.state_json);

        let Some(Command::Run(r)) =
            parse(&["run", "laya", "--questions", r#"{"a":{"type":"noul"}}"#]).command
        else {
            panic!()
        };
        assert_eq!(r.questions.as_deref(), Some(r#"{"a":{"type":"noul"}}"#));
    }

    #[cfg(feature = "dev")]
    #[test]
    fn other_subcommands() {
        assert!(matches!(parse(&["ls"]).command, Some(Command::List)));
        assert!(matches!(parse(&["list"]).command, Some(Command::List)));
        assert!(matches!(parse(&["ps"]).command, Some(Command::Ps)));
        assert!(matches!(parse(&["serve"]).command, Some(Command::Serve)));
        assert!(matches!(
            parse(&["pull", "laya"]).command,
            Some(Command::Pull { .. })
        ));
        let pinned = format!("laya:en@sha256:{}", "a".repeat(64));
        assert!(matches!(
            parse(&["pull", &pinned]).command,
            Some(Command::Pull { model, .. }) if model == pinned
        ));
        assert!(
            matches!(parse(&["rm", "a", "b"]).command, Some(Command::Rm { models }) if models.len() == 2)
        );
        assert!(matches!(
            parse(&["cp", "a", "b"]).command,
            Some(Command::Cp { .. })
        ));
        assert!(matches!(
            parse(&["stop", "laya"]).command,
            Some(Command::Stop { model: Some(m) }) if m == "laya"
        ));
        assert!(matches!(
            parse(&["stop"]).command,
            Some(Command::Stop { model: None })
        ));
        assert!(matches!(
            parse(&["show", "laya", "--license"]).command,
            Some(Command::Show { license: true, .. })
        ));
        assert!(matches!(
            parse(&["create", "triage", "-f", "M"]).command,
            Some(Command::Create { file, .. }) if file == Path::new("M")
        ));
        assert!(matches!(
            parse(&["create", "triage"]).command,
            Some(Command::Create { file, .. }) if file == Path::new("Modelfile")
        ));
        assert!(parse(&["-v"]).version);
    }

    #[cfg(feature = "dev")]
    #[test]
    fn ask_builds_questions_in_command_line_order() {
        let Some(Command::Run(r)) = parse(&[
            "run",
            "kev",
            "--ask",
            "Refund?",
            "--ask",
            "Which team?",
            "--choice",
            "billing=charges",
            "--choice",
            "tech",
            "--ask",
            "How upset?",
            "--level",
            "calm",
            "--level",
            "angry",
            "I was charged twice",
        ])
        .command
        else {
            panic!()
        };
        assert_eq!(r.state.join(" "), "I was charged twice");
        let asked = serde_json::to_string(&r.asked.unwrap()).unwrap();
        let want = serde_json::json!({
            "q1": {"type": "noul", "instructions": "Refund?"},
            "q2": {"type": "choice", "instructions": "Which team?",
                   "criteria": {"billing": "charges", "tech": null}},
            "q3": {"type": "score", "instructions": "How upset?", "criteria": ["calm", "angry"]},
        });
        let want: anet_typed_api::Questions = serde_json::from_value(want).unwrap();
        assert_eq!(asked, serde_json::to_string(&want).unwrap());

        let bad = |args: &[&str]| {
            parse_cli(std::iter::once("anet-typed").chain(args.iter().copied())).is_err()
        };
        assert!(bad(&["run", "kev", "--choice", "a", "--ask", "Q?"]));
        assert!(bad(&[
            "run", "kev", "--ask", "Q?", "--choice", "a", "--level", "b"
        ]));
        assert!(bad(&[
            "run", "kev", "--ask", "Q?", "--choice", "a", "--choice", "a"
        ]));
        assert!(bad(&["run", "kev", "--ask", "Q?", "--preset", "triage"]));
        assert!(bad(&["run", "kev", "--level", "low"]));
    }

    #[cfg(feature = "dev")]
    #[test]
    fn rejects_bad_arguments() {
        let bad = |args: &[&str]| {
            parse_cli(std::iter::once("anet-typed").chain(args.iter().copied())).is_err()
        };
        assert!(bad(&["run"]));
        // Any preset name parses: custom presets are resolved by the daemon at run time.
        assert!(!bad(&["run", "laya", "--preset", "my-preset"]));
        assert!(bad(&["preset", "rm"]));
        assert!(bad(&["preset", "create", "x"]));
        assert!(bad(&["run", "laya", "--keepalive", "soon"]));
        assert!(bad(&["run", "laya", "--format", "yaml"]));
        assert!(bad(&["rm"]));
        assert!(bad(&["frobnicate"]));
    }
}
