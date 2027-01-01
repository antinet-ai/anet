//! `anet connect`, `anet connections` and `anet disconnect` (specs/0170, CNX-1): the folders,
//! databases and programs the site's models answer from.

use crate::connected_programs;
use crate::models::table;
use crate::output::print_line;
use crate::screen::printable;
use crate::service_control::ensure_own_service;
use crate::{CliError, Options, connect as connect_to_service};
use anet_connections::{HelperProgram, ProgramCap};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const CONNECT_USAGE: &str = "anet connect takes one folder or database file: `anet connect <path> [--name <name>] [--for <who>]... [--may-change]`; a program follows `--`: `anet connect <name> -- <program> [arguments]`";
const EVERYONE: &str = "everyone";
/// The role this executable starts itself in to read a connected database.
/// It is not for people, so no help names it.
pub const READ_DATABASE_COMMAND: &str = "read-database";
/// The role in which it reads one document of a connected folder, which is
/// not for people either.
pub const READ_DOCUMENT_COMMAND: &str = "read-document";

/// The role in which it keeps a connected program, which is not for people
/// either.
pub const KEEP_PROGRAM_COMMAND: &str = "keep-program";
/// The part of the engine's memory, and of the machine's cores, one
/// connected program may use, and the least of each (specs/0182, RFW-12).
const PROGRAM_PART: u64 = 4;
const LEAST_PROGRAM_BYTES: u64 = 256 << 20;
const PERCENT_OF_ONE_CORE: u32 = 100;

pub fn database_reader() -> Result<HelperProgram, CliError> {
    this_executable_as(READ_DATABASE_COMMAND)
}

pub fn document_reader() -> Result<HelperProgram, CliError> {
    this_executable_as(READ_DOCUMENT_COMMAND)
}

pub fn program_keeper() -> Result<HelperProgram, CliError> {
    this_executable_as(KEEP_PROGRAM_COMMAND)
}

/// The cap of each connected program on a personal site, whose service runs
/// under no cap of its own (CNX-15).
pub fn program_cap(engine_memory_bytes: u64) -> Option<ProgramCap> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let cap = ProgramCap {
        memory_bytes: program_memory_bytes(engine_memory_bytes),
        cpu_percent: program_cpu_percent(
            std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
        ),
    };
    if cap.is_possible() {
        return Some(cap);
    }
    tracing::warn!(
        "connected programs run without a cap on memory and processor time, because this account \
         has no service manager that can set one"
    );
    None
}

fn program_memory_bytes(engine_memory_bytes: u64) -> u64 {
    (engine_memory_bytes / PROGRAM_PART).max(LEAST_PROGRAM_BYTES)
}

fn program_cpu_percent(cores: usize) -> u32 {
    let cores = u32::try_from(cores).unwrap_or(1);
    (cores.saturating_mul(PERCENT_OF_ONE_CORE) / PROGRAM_PART as u32).max(PERCENT_OF_ONE_CORE)
}

fn this_executable_as(role: &str) -> Result<HelperProgram, CliError> {
    let executable = std::env::current_exe().map_err(|error| {
        CliError::Failed(format!("could not find this program's own file: {error}"))
    })?;
    Ok(HelperProgram {
        executable,
        arguments: vec![role.into()],
    })
}

pub async fn connect(arguments: &[String]) -> Result<(), CliError> {
    if let Some(end) = arguments.iter().position(|argument| argument == "--") {
        let options = Options::parse(&arguments[..end])?;
        return connected_programs::connect(&options, &arguments[end + 1..]).await;
    }
    let options = Options::parse(arguments)?;
    let [path] = options.positional.as_slice() else {
        return Err(CliError::Usage(CONNECT_USAGE.to_string()));
    };
    let users = wanted_users(&options.users)?;
    let path = whole_path(Path::new(path))?;
    let name = match &options.name {
        Some(name) => name.clone(),
        None => name_for(&path).ok_or_else(|| {
            CliError::Usage(format!(
                "{} gives no name for the connection; add --name <name>",
                path.display()
            ))
        })?,
    };
    ensure_own_service(&options).await?;
    let connected = connect_to_service(&options)
        .await?
        .put_connection(
            &name,
            &json!({ "path": path, "users": users, "may_change": options.may_change }),
        )
        .await?;
    print_line(connected_text(
        &connected,
        options.personal_home()?.is_some(),
    ))
}

pub async fn connections(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    if !options.positional.is_empty() {
        return Err(CliError::Usage(
            "anet connections takes no name; `--for-apps on` or `off` sets whether apps read them"
                .to_string(),
        ));
    }
    ensure_own_service(&options).await?;
    if let Some(may_read) = options.for_apps {
        return let_apps_read(&options, may_read).await;
    }
    let connections = connect_to_service(&options).await?.connections().await?;
    if connections.is_empty() {
        return print_line("no connections yet; `anet connect <folder or database file>` adds one");
    }
    let rows: Vec<Vec<String>> = connections
        .iter()
        .map(|connection| {
            vec![
                text_of(connection, "name"),
                text_of(connection, "kind"),
                users_of(connection),
                tools_of(connection),
                if connection["may_change"] == true {
                    "with a yes".to_string()
                } else {
                    "never".to_string()
                },
                if connection["command"].is_array() {
                    connected_programs::command_of(connection)
                } else {
                    text_of(connection, "path")
                },
            ]
        })
        .collect();
    print_line(table(
        &["NAME", "KIND", "FOR", "TOOLS", "CHANGES", "WHERE"],
        &rows,
    ))?;
    for connection in &connections {
        if let Some(line) = documents_line(connection) {
            print_line(line)?;
        }
        if connection["problem"].is_string() {
            print_line(format!(
                "{} cannot be used now. {}",
                text_of(connection, "name"),
                text_of(connection, "problem")
            ))?;
        }
    }
    Ok(())
}

pub async fn disconnect(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let [name] = options.positional.as_slice() else {
        return Err(CliError::Usage(
            "anet disconnect takes the name of one connection; `anet connections` lists them"
                .to_string(),
        ));
    };
    ensure_own_service(&options).await?;
    connect_to_service(&options)
        .await?
        .remove_connection(name)
        .await?;
    print_line(format!(
        "disconnected {}; nothing in it was changed",
        printable(name)
    ))
}

/// What `--for` asks for: `"everyone"`, or the names given.
pub(super) fn wanted_users(names: &[String]) -> Result<Option<Value>, CliError> {
    match names {
        [] => Ok(None),
        [name] if name == EVERYONE => Ok(Some(json!(EVERYONE))),
        names if names.iter().any(|name| name == EVERYONE) => Err(CliError::Usage(
            "--for everyone already includes every other name; give it alone".to_string(),
        )),
        names => Ok(Some(json!(names))),
    }
}

/// The path from the root, since the service has a working folder of its own.
pub(super) fn whole_path(path: &Path) -> Result<PathBuf, CliError> {
    if let Ok(false) = path.try_exists() {
        return Err(CliError::Failed(format!(
            "there is no folder or file at {}",
            path.display()
        )));
    }
    std::path::absolute(path)
        .map_err(|error| CliError::Failed(format!("could not read {}: {error}", path.display())))
}

/// `My Notes` gives `my-notes`, and `shop.db` gives `shop`.
fn name_for(path: &Path) -> Option<String> {
    let resolved = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let own_name = if resolved.is_dir() {
        resolved.file_name()?
    } else {
        resolved.file_stem()?
    };
    let words: Vec<String> = own_name
        .to_str()?
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    (!words.is_empty()).then(|| words.join("-"))
}

/// Switches whether answers on the address for local apps read what is
/// connected (specs/0196, LAM-10).
async fn let_apps_read(options: &Options, may_read: bool) -> Result<(), CliError> {
    if options.personal_home()?.is_none() {
        return Err(CliError::Usage(
            "--for-apps is for a personal site; an enterprise site has no address for local apps"
                .to_string(),
        ));
    }
    let mut client = connect_to_service(options).await?;
    let mut settings = client.request_json("GET", "/v1/settings", None).await?;
    let serve = settings["serve"].as_object_mut().ok_or_else(|| {
        CliError::Failed("the service's settings have no `serve` part".to_string())
    })?;
    serve.insert("apps_read_connections".to_string(), Value::Bool(may_read));
    client
        .request_json("PUT", "/v1/settings", Some(&settings))
        .await?;
    print_line(if may_read {
        "apps at http://127.0.0.1:11434 now get answers from what you connected. Programs in a sandbox or a container count as yours there, so they can ask about those files too; `anet connections --for-apps off` ends it"
    } else {
        "apps at http://127.0.0.1:11434 no longer get answers from what you connected; `anet` and programs with an antinet library still do"
    })
}

fn connected_text(connected: &Value, is_personal: bool) -> String {
    let name = text_of(connected, "name");
    let mut lines = vec![format!(
        "connected {name}, the {} {}",
        text_of(connected, "kind"),
        text_of(connected, "path")
    )];
    if let Some(files) = connected["files"].as_object() {
        let count = |kind: &str| files.get(kind).and_then(Value::as_u64).unwrap_or(0);
        let at_least = if files.get("all_counted") == Some(&Value::Bool(false)) {
            "at least "
        } else {
            ""
        };
        lines.push(format!(
            "{at_least}{} can be read",
            counted_files(count("text"))
        ));
        if count("documents") > 0 && files.get("documents_are_read") == Some(&Value::Bool(false)) {
            lines.push(format!(
                "{} left out, since this system cannot confine the program that reads PDFs",
                counted_files(count("documents"))
            ));
        } else if count("documents") > 0 {
            lines.push(format!(
                "{} being read now, one after another; `anet connections` shows how far",
                counted_documents(count("documents"))
            ));
        }
        if count("other") > 0 {
            lines.push(format!(
                "{} left out, since text, code and PDFs are read so far and not Office files or \
                 images",
                counted_files(count("other"))
            ));
        }
        if count("ignored_files") > 0 || count("ignored_folders") > 0 {
            lines.push(format!(
                "{} and {} passed over, as the checkout's ignore rules say; a file among them \
                 is still read when it is named",
                counted_files(count("ignored_files")),
                counted_folders(count("ignored_folders"))
            ));
        }
        if count("rule_files_not_applied") > 0 {
            lines.push(format!(
                "the rules of {} could not be read and were not applied",
                counted_ignore_files(count("rule_files_not_applied"))
            ));
        }
        if files.get("rules_above_not_read") == Some(&Value::Bool(true)) {
            lines.push(
                "the folders above could not be looked at, so ignore rules there, if any, were \
                 not applied"
                    .to_string(),
            );
        }
    }
    lines.push(users_line(connected, is_personal));
    if connected["may_change"] == true {
        let who = if is_personal {
            "you say"
        } else {
            "the person who asked for it says"
        };
        lines.push(format!(
            "models may prepare changes to it, and a change is made only when {who} yes to it in \
             `anet changes`"
        ));
    }
    lines.join("\n")
}

pub(super) fn users_line(connected: &Value, is_personal: bool) -> String {
    match users_of(connected).as_str() {
        EVERYONE => "everyone on this site may use it".to_string(),
        _ if is_personal => {
            "you may use it with `anet` and with programs that use an antinet library; `anet connections --for-apps on` lets the apps at http://127.0.0.1:11434 use it too".to_string()
        }
        users => format!("only {users} may use it; --for names others"),
    }
}

/// How far the documents of a connected folder are read, where it holds
/// any (specs/0200, FIL-12).
fn documents_line(connection: &Value) -> Option<String> {
    let documents = connection["documents"].as_object()?;
    let count = |name: &str| documents.get(name).and_then(Value::as_u64).unwrap_or(0);
    let left_out: Vec<(&str, u64)> = documents
        .get("left_out")
        .and_then(Value::as_object)
        .map(|reasons| {
            reasons
                .iter()
                .filter_map(|(reason, count)| Some((reason.as_str(), count.as_u64()?)))
                .collect()
        })
        .unwrap_or_default();
    let left_out_count: u64 = left_out.iter().map(|(_, count)| count).sum();
    if count("read") + count("waiting") + left_out_count == 0 {
        return None;
    }
    let mut parts = vec![format!("{} read", count("read"))];
    if count("waiting") > 0 {
        parts.push(format!("{} not read yet", count("waiting")));
    }
    for (reason, count) in left_out {
        parts.push(format!("{count} left out, {}", why_left_out(reason)));
    }
    Some(format!(
        "{}: documents: {}",
        text_of(connection, "name"),
        parts.join("; ")
    ))
}

/// Why documents were left out, as the service names the reasons.
fn why_left_out(reason: &str) -> &'static str {
    match reason {
        "no_text" => "holding no text, only pictures",
        "locked" => "locked with a password",
        "damaged" => "damaged",
        "beyond_a_limit" => "beyond what a document may take to read",
        "no_room" => "not fitting in the memory kept for documents",
        "reader_not_started" => "since the reader did not start",
        "not_confined_here" => "since this system cannot confine the reader",
        _ => "for a reason this version of the command does not know",
    }
}

fn counted_documents(count: u64) -> String {
    match count {
        1 => "1 document is".to_string(),
        count => format!("{count} documents are"),
    }
}

fn counted_files(count: u64) -> String {
    match count {
        1 => "1 file".to_string(),
        count => format!("{count} files"),
    }
}

fn counted_folders(count: u64) -> String {
    match count {
        1 => "1 folder".to_string(),
        count => format!("{count} folders"),
    }
}

fn counted_ignore_files(count: u64) -> String {
    match count {
        1 => "1 ignore file".to_string(),
        count => format!("{count} ignore files"),
    }
}

pub(super) fn text_of(connection: &Value, field: &str) -> String {
    printable(connection[field].as_str().unwrap_or("?")).into_owned()
}

fn users_of(connection: &Value) -> String {
    match &connection["users"] {
        Value::Array(names) => {
            let names: Vec<&str> = names.iter().filter_map(Value::as_str).collect();
            if names.is_empty() {
                "nobody".to_string()
            } else {
                printable(&names.join(", ")).into_owned()
            }
        }
        _ => EVERYONE.to_string(),
    }
}

fn tools_of(connection: &Value) -> String {
    let names: Vec<&str> = connection["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|tool| !tool["unavailable"].is_string())
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    printable(&names.join(", ")).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_connection_takes_its_name_from_the_folder_or_file() {
        let place = tempfile::tempdir().unwrap();
        let folder = place.path().join("My Notes (2026)");
        std::fs::create_dir(&folder).unwrap();
        let file = place.path().join("Shop.Orders.db");
        std::fs::write(&file, "").unwrap();
        assert_eq!(name_for(&folder).as_deref(), Some("my-notes-2026"));
        assert_eq!(name_for(&file).as_deref(), Some("shop-orders"));
        assert_eq!(name_for(Path::new("/")), None);
    }

    #[test]
    fn the_documents_of_a_folder_are_told_with_the_reasons() {
        let shown = json!({
            "name": "flat",
            "documents": {
                "read": 3, "waiting": 2, "all_looked_at": true,
                "left_out": { "damaged": 1, "locked": 2 },
            },
        });
        assert_eq!(
            documents_line(&shown).unwrap(),
            "flat: documents: 3 read; 2 not read yet; 1 left out, damaged; 2 left out, \
             locked with a password"
        );
        let none = json!({ "documents": { "read": 0, "waiting": 0, "left_out": {} } });
        assert_eq!(documents_line(&none), None);
        assert_eq!(documents_line(&json!({ "name": "shop" })), None);

        let connected = |is_read: bool| {
            let connection = json!({
                "name": "flat", "kind": "folder", "path": "/flat", "users": ["ada"],
                "files": { "text": 1, "documents": 2, "documents_are_read": is_read },
            });
            connected_text(&connection, true)
        };
        assert!(connected(true).contains("2 documents are being read now"));
        assert!(connected(false).contains("2 files left out, since this system cannot confine"));
    }

    #[test]
    fn everyone_is_asked_for_alone() {
        let names = |names: &[&str]| names.iter().map(ToString::to_string).collect::<Vec<_>>();
        assert_eq!(wanted_users(&[]).unwrap(), None);
        assert_eq!(
            wanted_users(&names(&["everyone"])).unwrap(),
            Some(json!("everyone"))
        );
        assert_eq!(
            wanted_users(&names(&["mira", "tablet"])).unwrap(),
            Some(json!(["mira", "tablet"]))
        );
        assert!(wanted_users(&names(&["mira", "everyone"])).is_err());
    }

    /// RFW-12 (specs/0182).
    #[test]
    fn a_connected_program_has_a_quarter_of_the_machine_and_no_less_than_it_needs() {
        assert_eq!(program_memory_bytes(96 << 30), 24 << 30);
        assert_eq!(program_memory_bytes(512 << 20), 256 << 20);
        assert_eq!(program_cpu_percent(32), 800);
        assert_eq!(program_cpu_percent(6), 150);
        assert_eq!(program_cpu_percent(2), 100);
    }
}
