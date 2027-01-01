//! The everyday commands on the store's models and the service (specs/0156,
//! CMD-6 to CMD-10, CMD-16): `list`, `show`, `ps`, `rm`, `stop` and
//! `status`.

use crate::chat::commands::is_for_completion_only;
use crate::output::{file_size, memory_size, print_line, time_span};
use crate::screen::printable;
use crate::service_control::{
    ensure_own_service, own_service_is_stopped, requests_in_progress, stop_service,
};
use crate::{CliError, Options, connect, local_name};
use antinet::AntinetError;
use serde_json::Value;
use std::time::Duration;

const GAP: &str = "   ";

/// What `anet ps` and `anet status` say of a personal site whose service is
/// not running, which they do not start (CMD-12).
const NOT_RUNNING: &str = "the service is not running; it starts with the next command that needs it, such as `anet chat <model>`";

/// A model's role in the words of the person who uses it.
pub(crate) fn kind(model: &Value) -> &str {
    match model["role"].as_str() {
        Some("explanation") if is_for_completion_only(model) => "code",
        Some("explanation") => "chat",
        Some("reranking") => "reranker",
        Some("micro-chat") => "board chat",
        Some("transcription") => "speech",
        Some(role) => role,
        None => "",
    }
}

/// Whether the model can be asked for the text between two others, as code
/// editors do (specs/0172, FIM-22).
fn fill_in_line(text_completion: &Value) -> Option<String> {
    match text_completion["infill_format"].as_str() {
        Some(format) => Some(format!("yes, in the {format} format")),
        None => text_completion["cannot_fill_in"]
            .as_str()
            .map(|reason| format!("no: {reason}")),
    }
}

/// The values a question that names none is answered with, and where each
/// comes from (specs/0202, SMP-19).
fn sampling_line(set: &Value) -> Option<String> {
    /// Each value, and the number at which its step changes nothing.
    const VALUES: [(&str, Option<f64>); 7] = [
        ("temperature", None),
        ("top_p", Some(1.0)),
        ("top_k", Some(0.0)),
        ("min_p", Some(0.0)),
        ("repeat_penalty", Some(1.0)),
        ("repeat_last_n", Some(0.0)),
        ("presence_penalty", Some(0.0)),
    ];
    const WHOLE_CONTEXT: f64 = -1.0;
    let mut by_place: Vec<(&str, Vec<String>)> = Vec::new();
    for (name, switched_off) in VALUES {
        let value = &set[name]["value"];
        let number = value.as_f64()?;
        let from = match set[name]["from"].as_str()? {
            "site" => "set by this site",
            "catalog" => "advised by its maker",
            "file" => "stated in its file",
            _ => "Antinet's own",
        };
        let stated = if switched_off == Some(number) {
            format!("{name} off")
        } else if name == "repeat_last_n" && number == WHOLE_CONTEXT {
            format!("{name} all")
        } else {
            format!("{name} {value}")
        };
        match by_place.iter_mut().find(|(place, _)| *place == from) {
            Some((_, values)) => values.push(stated),
            None => by_place.push((from, vec![stated])),
        }
    }
    Some(
        by_place
            .into_iter()
            .map(|(place, values)| format!("{} ({place})", values.join(", ")))
            .collect::<Vec<_>>()
            .join("; "),
    )
}

/// What of the model's own sampling values is not used, and why (specs/0202,
/// SMP-8, SMP-20 and SMP-23).
fn sampling_left_out(sampling: &Value) -> Option<String> {
    let names = |list: &Value| -> Vec<String> {
        list.as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(|name| printable(name).into_owned())
            .collect()
    };
    let out_of_bounds: Vec<String> = sampling["file_values_left_out"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|left_out| {
            let key = printable(left_out["key"].as_str()?).into_owned();
            Some(match &left_out["held"] {
                Value::Number(held) => format!("{key} is {held}"),
                _ => format!("{key} is no number"),
            })
        })
        .collect();
    let mut said = Vec::new();
    if !out_of_bounds.is_empty() {
        said.push(format!(
            "in its file {}, which is not used",
            out_of_bounds.join(" and ")
        ));
    }
    let keys = names(&sampling["file_keys_not_applied"]);
    if !keys.is_empty() {
        said.push(format!(
            "its file states {}, which Antinet does not apply",
            keys.join(", ")
        ));
    }
    let values = names(&sampling["not_applied_by_its_runtime"]);
    if !values.is_empty() {
        said.push(format!(
            "{} cannot be applied where this model runs",
            values.join(", ")
        ));
    }
    (!said.is_empty()).then(|| said.join("; "))
}

fn bytes(model: &Value, field: &str) -> u64 {
    model[field].as_u64().unwrap_or(0)
}

/// Rows under a heading, each column as wide as its widest cell.
pub(crate) fn table(heading: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<usize> = heading.iter().map(|title| title.chars().count()).collect();
    for row in rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count());
        }
    }
    let titles: Vec<String> = heading.iter().map(|title| title.to_string()).collect();
    std::iter::once(&titles)
        .chain(rows)
        .map(|row| {
            let cells: Vec<String> = row
                .iter()
                .zip(&widths)
                .map(|(cell, width)| format!("{cell:<width$}"))
                .collect();
            cells.join(GAP).trim_end().to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The one model a command was given, by the name the store holds it under.
fn one_model(options: &Options, command: &str) -> Result<String, CliError> {
    match options.positional.as_slice() {
        [model] => Ok(local_name(model)),
        [] => Err(CliError::Usage(format!("anet {command} needs a model"))),
        _ => Err(CliError::Usage(format!("anet {command} takes one model"))),
    }
}

fn takes_no_arguments(options: &Options, command: &str) -> Result<(), CliError> {
    match options.positional.first() {
        None => Ok(()),
        Some(extra) => Err(CliError::Usage(format!(
            "anet {command} takes no argument {extra:?}"
        ))),
    }
}

fn find<'a>(models: &'a [Value], name: &str) -> Result<&'a Value, CliError> {
    models
        .iter()
        .find(|model| model["id"] == name)
        .ok_or_else(|| not_here(name))
}

fn not_here(name: &str) -> CliError {
    CliError::Failed(format!(
        "{name} is not on this machine; `anet list` shows what is"
    ))
}

pub async fn list(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    takes_no_arguments(&options, "list")?;
    ensure_own_service(&options).await?;
    let models = connect(&options).await?.models().await?;
    if models.is_empty() {
        return print_line(
            "no models on this machine yet; `anet pull qwen3:4b` downloads one, and `anet import <file>` adds one you have",
        );
    }
    print_line(listing(&models))
}

fn listing(models: &[Value]) -> String {
    let rows: Vec<Vec<String>> = models
        .iter()
        .map(|model| {
            vec![
                printable(model["id"].as_str().unwrap_or("?")).into_owned(),
                kind(model).to_string(),
                file_size(bytes(model, "bytes")),
                match model["estimated_bytes"].as_u64() {
                    None => "measuring".to_string(),
                    // A model on a board takes none of this machine's memory.
                    Some(0) => "-".to_string(),
                    Some(reserved) => memory_size(reserved),
                },
                if model["loaded"] == true {
                    "loaded".to_string()
                } else {
                    String::new()
                },
            ]
        })
        .collect();
    table(&["NAME", "KIND", "SIZE", "MEMORY", ""], &rows)
}

pub async fn show(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let name = one_model(&options, "show")?;
    ensure_own_service(&options).await?;
    let models = connect(&options)
        .await?
        .models_with_figures(|model| model["id"] == name)
        .await?;
    print_line(description(find(&models, &name)?))
}

/// The service's sentence on a loaded model whose cache is kept in eight
/// bits (specs/0173, KVC-11).
pub(crate) fn cache_notice(model: Option<&Value>) -> Option<String> {
    let notice = model?["cache"]["notice"].as_str()?;
    Some(printable(notice).into_owned())
}

fn cache_line(cache: &Value) -> Option<String> {
    let full = memory_size(cache["needed_bytes_in_full"].as_u64()?);
    let needs = match cache["needed_bytes_in_eight_bits"].as_u64() {
        Some(bytes) => format!(
            "{full} in full precision, {} in eight bits",
            memory_size(bytes)
        ),
        None => format!("{full} in full precision"),
    };
    let precision = match cache["precision"].as_str() {
        Some("eight_bit") => "in eight bits",
        Some("full") => "in full precision",
        _ => {
            return Some(format!(
                "its precision is chosen at the load, which takes {needs}"
            ));
        }
    };
    let kept = if cache["made"].is_object() {
        "kept"
    } else {
        "to be kept"
    };
    let reason = cache["reason_in_words"]
        .as_str()
        .map(|reason| format!(", because {}", printable(reason)))
        .unwrap_or_default();
    Some(format!("{kept} {precision}{reason}; a load takes {needs}"))
}

/// Everything the service states about one model, leaving out what its file
/// does not say (CMD-8).
fn description(model: &Value) -> String {
    let text = |field: &str| {
        model[field]
            .as_str()
            .map(|value| printable(value).into_owned())
    };
    let media = model["media"]
        .as_array()
        .filter(|media| !media.is_empty())
        .map(|media| {
            media
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        });
    let facts = [
        ("name", text("id")),
        ("kind", Some(kind(model).to_string())),
        ("also reads", media),
        ("family", text("family")),
        ("parameters", text("parameter_size")),
        ("quantization", text("quantization")),
        (
            "context",
            model["context_length"]
                .as_u64()
                .map(|tokens| format!("{tokens} tokens")),
        ),
        (
            "tool calls",
            model["has_own_tool_format"].as_bool().map(|is_own| {
                if is_own {
                    "in the model's own format"
                } else {
                    "in a format Antinet gives it, so it cannot look into connections"
                }
                .to_string()
            }),
        ),
        ("fills in", fill_in_line(&model["text_completion"])),
        ("answers with", sampling_line(&model["sampling"]["values"])),
        (
            "not thinking",
            sampling_line(&model["sampling"]["without_thinking"]),
        ),
        ("left out", sampling_left_out(&model["sampling"])),
        (
            "served with",
            model["limits"]["context_tokens"].as_u64().map(|context| {
                format!(
                    "a context of {context} tokens and answers of at most {}",
                    model["limits"]["max_response_tokens"]
                )
            }),
        ),
        (
            "next load",
            model["limits_when_loaded_again"]["context_tokens"]
                .as_u64()
                .map(|context| format!("a context of {context} tokens")),
        ),
        ("size", Some(file_size(bytes(model, "bytes")))),
        (
            "memory",
            Some(bytes(model, "estimated_bytes"))
                .filter(|reserved| *reserved > 0)
                .map(|reserved| format!("{} when loaded", memory_size(reserved))),
        ),
        ("cache", cache_line(&model["cache"])),
        (
            "version",
            model["version"].as_u64().map(|version| version.to_string()),
        ),
        ("signed by", text("owned_by")),
        ("digest", text("digest")),
    ];
    let stated: Vec<String> = facts
        .into_iter()
        .filter_map(|(fact, value)| value.map(|value| format!("{fact:<12} {value}")))
        .collect();
    stated.join("\n")
}

pub async fn ps(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    takes_no_arguments(&options, "ps")?;
    if own_service_is_stopped(&options)? {
        return Err(CliError::Failed(NOT_RUNNING.to_string()));
    }
    let mut client = connect(&options).await?;
    let status = client.status().await?;
    let models = client.models().await?;
    match status["loaded"].as_array() {
        Some(loaded) if !loaded.is_empty() => print_line(loaded_listing(loaded, &models)),
        _ => print_line("no model is loaded"),
    }
}

fn loaded_listing(loaded: &[Value], models: &[Value]) -> String {
    let rows: Vec<Vec<String>> = loaded
        .iter()
        .map(|running| {
            let reserved = models
                .iter()
                .find(|model| model["id"] == running["name"])
                .map_or(0, |model| bytes(model, "estimated_bytes"));
            let answering = running["in_flight"].as_u64().unwrap_or(0);
            vec![
                printable(running["name"].as_str().unwrap_or("?")).into_owned(),
                match reserved {
                    0 => "-".to_string(),
                    reserved => memory_size(reserved),
                },
                if answering > 0 {
                    "-".to_string()
                } else {
                    idle_time(running)
                },
                answering.to_string(),
            ]
        })
        .collect();
    table(&["NAME", "MEMORY", "IDLE", "REQUESTS"], &rows)
}

fn idle_time(running: &Value) -> String {
    time_span(Duration::from_secs(
        running["idle_seconds"].as_u64().unwrap_or(0),
    ))
}

/// `anet rm <model>...`: every name is looked up before any is removed. The
/// list leaves out a model whose memory cannot be estimated, so names it
/// lacks go to the service first, which knows them all (CMD-6).
pub async fn rm(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    if options.positional.is_empty() {
        return Err(CliError::Usage("anet rm needs a model".to_string()));
    }
    let mut names: Vec<String> = Vec::new();
    for model in &options.positional {
        let name = local_name(model);
        if !names.contains(&name) {
            names.push(name);
        }
    }
    ensure_own_service(&options).await?;
    let mut client = connect(&options).await?;
    let models = client.models().await?;
    let is_listed = |name: &String| models.iter().any(|model| model["id"] == name.as_str());
    let (listed, unlisted): (Vec<String>, Vec<String>) = names.into_iter().partition(is_listed);
    for name in unlisted.iter().chain(&listed) {
        let answer = match client.remove_model(name).await {
            Err(error) if error.status() == Some(404) => return Err(not_here(name)),
            answer => answer?,
        };
        let versions = answer["removed"].as_array().map(Vec::len).ok_or_else(|| {
            AntinetError::Answer(format!("the removal names no removed versions: {answer}"))
        })?;
        print_line(match versions {
            1 => format!("removed {name}"),
            several => format!("removed {name}, {several} versions"),
        })?;
    }
    Ok(())
}

/// `anet load <model>` loads a model of the store without a message
/// (specs/0199, TSC-43). The listing is read first, since the load's answer
/// does not say whether the model was loaded before.
pub async fn load(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let name = one_model(&options, "load")?;
    ensure_own_service(&options).await?;
    let mut client = connect(&options).await?;
    let models = client.models().await?;
    if find(&models, &name)?["loaded"] == true {
        return print_line(format!("{name} is loaded already"));
    }
    client.load_model(&name).await?;
    print_line(format!("loaded {name}"))
}

/// `anet stop <model>` unloads it; `anet stop` ends a personal site's
/// service (CMD-10).
pub async fn stop(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    if options.positional.is_empty() {
        return if stop_service(&options).await? {
            print_line("the service is stopped")
        } else {
            print_line("the service is not running")
        };
    }
    let name = one_model(&options, "stop")?;
    if own_service_is_stopped(&options)? {
        return print_line(format!("{name} is not loaded"));
    }
    let mut client = connect(&options).await?;
    find(&client.models().await?, &name)?;
    let answer = client.unload_model(&name).await?;
    if answer["unloaded"] == true {
        print_line(format!("unloaded {name}"))
    } else {
        print_line(format!("{name} is not loaded"))
    }
}

pub async fn status(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    takes_no_arguments(&options, "status")?;
    if own_service_is_stopped(&options)? {
        return Err(CliError::Failed(NOT_RUNNING.to_string()));
    }
    let status = connect(&options).await?.status().await?;
    print_line(service_status(&status))
}

/// Where apps reach the site, or why they do not (specs/0196, LAM-6).
pub fn apps_line(status: &Value) -> Option<String> {
    let address = printable(status["apps"]["address"].as_str()?).into_owned();
    if status["apps"]["open"] != true {
        return Some(format!(
            "another program holds {address}, so an app sent there reaches that program and not anet; end it and run `anet stop`, and the next command opens the address"
        ));
    }
    Some(if status["apps"]["read_connections"] == true {
        format!("{address}, answers read what is connected")
    } else {
        address
    })
}

fn service_status(status: &Value) -> String {
    let release = match (status["release"].as_u64(), status["build"].as_str()) {
        (Some(release), _) => format!("release {release}"),
        (None, Some(_)) => "development build".to_string(),
        (None, None) => "older release".to_string(),
    };
    let up = Duration::from_secs(status["uptime_seconds"].as_u64().unwrap_or(0));
    let mut lines = vec![format!("service: anet {release}, up {}", time_span(up))];
    if let Some(profile) = status["profile"].as_str() {
        lines.push(format!("site: {profile}"));
    }
    if let Some(port) = status["editor"]["port"].as_u64() {
        lines.push(if status["editor"]["open"] == true {
            format!("editors: http://127.0.0.1:{port}")
        } else {
            format!(
                "editors: port {port} could not be opened; `anet editor` tries again, and `anet editor --new-key --port <port>` moves the address and ends the key, which a program holding the port may have received"
            )
        });
    }
    if let Some(apps) = apps_line(status) {
        lines.push(format!("apps: {apps}"));
    }
    lines.extend([
        format!(
            "memory: {} of {} reserved",
            memory_size(bytes(status, "reserved_bytes")),
            memory_size(bytes(status, "budget_bytes"))
        ),
        format!("threads: {}", status["threads"]),
        format!(
            "requests: {} in progress or waiting",
            requests_in_progress(status)
        ),
    ]);
    for running in status["loaded"].as_array().into_iter().flatten() {
        let name = printable(running["name"].as_str().unwrap_or("?")).into_owned();
        lines.push(match running["in_flight"].as_u64().unwrap_or(0) {
            0 => format!("loaded: {name}, idle {}", idle_time(running)),
            answering => format!("loaded: {name}, answering {answering}"),
        });
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn model() -> Value {
        json!({
            "id": "qwen3-4b", "role": "explanation", "bytes": 2_497_280_960u64,
            "estimated_bytes": 3_865_470_566u64, "loaded": true, "version": 1,
            "owned_by": "site", "digest": "ab12", "media": [],
            "family": "qwen3", "parameters": 4_022_468_096u64, "parameter_size": "4B",
            "quantization": "Q4_K_M", "context_length": 40960,
            "has_own_tool_format": true,
            "limits": { "context_tokens": 4096, "max_response_tokens": 1024,
                "max_messages": 64, "max_tools": 16 },
            "limits_when_loaded_again": { "context_tokens": 32768,
                "max_response_tokens": 4096, "max_messages": 4096, "max_tools": 128 }
        })
    }

    fn sampling_set(temperature: f64, from: &str) -> Value {
        let value = |value: Value, from: &str| json!({ "value": value, "from": from });
        json!({
            "temperature": value(json!(temperature), from),
            "top_p": value(json!(0.95), from),
            "top_k": value(json!(0), from),
            "min_p": value(json!(0.0), "engine"),
            "repeat_penalty": value(json!(1.05), "file"),
            "repeat_last_n": value(json!(-1), "engine"),
            "presence_penalty": value(json!(0.0), "engine")
        })
    }

    /// specs/0202, SMP-19.
    #[test]
    fn show_states_each_sampling_value_and_its_place() {
        let mut shown = model();
        shown["sampling"] = json!({
            "values": sampling_set(0.6, "catalog"),
            "without_thinking": sampling_set(0.7, "site")
        });
        let shown = description(&shown);
        assert!(
            shown.contains(
                "answers with temperature 0.6, top_p 0.95, top_k off (advised by its maker); min_p off, repeat_last_n all, presence_penalty off (Antinet's own); repeat_penalty 1.05 (stated in its file)"
            ),
            "{shown}"
        );
        assert!(
            shown
                .contains("not thinking temperature 0.7, top_p 0.95, top_k off (set by this site)"),
            "{shown}"
        );
        assert!(!shown.contains("left out"), "{shown}");
        assert!(!description(&model()).contains("answers with"));
    }

    /// specs/0202, SMP-8, SMP-20 and SMP-23.
    #[test]
    fn show_says_which_sampling_values_are_not_used() {
        let mut shown = model();
        shown["sampling"] = json!({
            "values": sampling_set(0.6, "catalog"),
            "file_values_left_out": [
                { "key": "general.sampling.temp", "held": 50.0 },
                { "key": "general.sampling.top_p" }
            ],
            "file_keys_not_applied": ["general.sampling.mirostat"],
            "not_applied_by_its_runtime": ["min_p", "repeat_penalty"]
        });
        let shown = description(&shown);
        assert!(
            shown.contains(
                "left out     in its file general.sampling.temp is 50.0 and general.sampling.top_p is no number, which is not used; its file states general.sampling.mirostat, which Antinet does not apply; min_p, repeat_penalty cannot be applied where this model runs"
            ),
            "{shown}"
        );
    }

    #[test]
    fn the_list_lines_up_under_its_heading() {
        let board = json!({
            "id": "codon", "role": "micro-chat", "bytes": 14_000_000,
            "estimated_bytes": 0, "loaded": false
        });
        assert_eq!(
            listing(&[model(), board]),
            "NAME       KIND         SIZE     MEMORY\n\
             qwen3-4b   chat         2.4 GB   3.6 GB   loaded\n\
             codon      board chat   14 MB    -"
        );
    }

    /// specs/0191, MSR-12: a model that is not measured yet is listed.
    #[test]
    fn a_model_without_figures_is_shown_as_being_measured() {
        let mut unmeasured = model();
        for figure in ["estimated_bytes", "limits", "cache"] {
            unmeasured.as_object_mut().unwrap().remove(figure);
        }
        unmeasured["loaded"] = json!(false);
        assert!(listing(&[unmeasured.clone()]).ends_with("2.4 GB   measuring"));
        assert!(!description(&unmeasured).contains("memory"));
    }

    #[test]
    fn a_model_is_shown_by_what_its_file_states() {
        assert_eq!(
            description(&model()),
            "name         qwen3-4b\n\
             kind         chat\n\
             family       qwen3\n\
             parameters   4B\n\
             quantization Q4_K_M\n\
             context      40960 tokens\n\
             tool calls   in the model's own format\n\
             served with  a context of 4096 tokens and answers of at most 1024\n\
             next load    a context of 32768 tokens\n\
             size         2.4 GB\n\
             memory       3.6 GB when loaded\n\
             version      1\n\
             signed by    site\n\
             digest       ab12"
        );
        let bare = json!({ "id": "m", "role": "transcription", "bytes": 10, "media": ["audio"] });
        assert_eq!(
            description(&bare),
            "name         m\nkind         speech\nalso reads   audio\nsize         10 B"
        );
    }

    /// specs/0173 KVC-11.
    #[test]
    fn a_cache_is_described_and_eight_bits_are_said_once_loaded() {
        let mut model = model();
        assert_eq!(cache_notice(Some(&model)), None);
        assert_eq!(cache_line(&model["cache"]), None);
        model["cache"] = json!({
            "decided_by_the_load": true,
            "needed_bytes_in_full": 4u64 << 30,
            "needed_bytes_in_eight_bits": 3u64 << 30,
        });
        assert_eq!(
            cache_line(&model["cache"]).unwrap(),
            "its precision is chosen at the load, which takes 4 GB in full precision, 3 GB in eight bits"
        );
        model["cache"]["precision"] = json!("eight_bit");
        model["cache"]["notice"] = json!("answers may\u{1b}[31m differ slightly");
        model["cache"]["reason_in_words"] = json!("the setting asks for it");
        let needs = "a load takes 4 GB in full precision, 3 GB in eight bits";
        assert_eq!(
            cache_line(&model["cache"]).unwrap(),
            format!("to be kept in eight bits, because the setting asks for it; {needs}")
        );
        model["cache"]["made"] = json!({ "bytes": 1 });
        assert_eq!(
            cache_line(&model["cache"]).unwrap(),
            format!("kept in eight bits, because the setting asks for it; {needs}")
        );
        let notice = cache_notice(Some(&model)).unwrap();
        assert!(notice.contains("differ slightly") && !notice.contains('\u{1b}'));
    }

    #[test]
    fn what_is_loaded_shows_its_memory_and_what_it_does() {
        let loaded = [json!({ "name": "qwen3-4b", "in_flight": 0, "idle_seconds": 190 })];
        assert_eq!(
            loaded_listing(&loaded, &[model()]),
            "NAME       MEMORY   IDLE    REQUESTS\nqwen3-4b   3.6 GB   3 min   0"
        );
        let status = json!({
            "release": 14, "profile": "personal", "uptime_seconds": 7300,
            "reserved_bytes": 3u64 << 30, "budget_bytes": 12u64 << 30, "threads": 9,
            "waiting": 1, "loaded": [{ "name": "qwen3-4b", "in_flight": 2, "idle_seconds": 0 }]
        });
        assert_eq!(
            service_status(&status),
            "service: anet release 14, up 2 h\n\
             site: personal\n\
             memory: 3 GB of 12 GB reserved\n\
             threads: 9\n\
             requests: 3 in progress or waiting\n\
             loaded: qwen3-4b, answering 2"
        );
    }
}
