//! `anet person` and `anet program` (specs/0165, OWN-4 to OWN-6): who may
//! use an enterprise site, changed while its service runs.

use crate::models::table;
use crate::output::print_line;
use crate::screen::printable;
use crate::service_control::ensure_own_service;
use crate::{CliError, Options, connect};
use anet_access::terminal;
use anet_trust::{AccessLevel, PeerAccount, roles_named};
use serde_json::{Value, json};

const PERSON_USAGE: &str = "anet person takes `add <name> [role]...`, `role <name> <role>...`, `list` or `remove <name>`; a role is operator, engineer or admin";
const PROGRAM_USAGE: &str =
    "anet program takes `add <name> [--account <computer account>]`, `list` or `remove <name>`";

pub async fn person(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let words: Vec<&str> = options.positional.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["add", name, roles @ ..] => add_person(&options, name, roles).await,
        ["role", name, roles @ ..] if !roles.is_empty() => set_roles(&options, name, roles).await,
        ["list"] => list_people(&options).await,
        ["remove", name] => remove_person(&options, name).await,
        _ => Err(CliError::Usage(PERSON_USAGE.to_string())),
    }
}

pub async fn program(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let words: Vec<&str> = options.positional.iter().map(String::as_str).collect();
    if options.account.is_some() && words.first() != Some(&"add") {
        return Err(CliError::Usage(
            "--account goes with `anet program add`".to_string(),
        ));
    }
    match words.as_slice() {
        ["add", name] => add_program(&options, name).await,
        ["list"] => list_programs(&options).await,
        ["remove", name] => remove_program(&options, name).await,
        _ => Err(CliError::Usage(PROGRAM_USAGE.to_string())),
    }
}

/// A mistyped role is refused before any password is asked for.
fn check_roles(words: &[&str]) -> Result<(), CliError> {
    match words.iter().find(|word| roles_named(word).is_none()) {
        None => Ok(()),
        Some(unknown) => Err(CliError::Usage(format!(
            "{unknown:?} is not a role; the roles are operator, engineer and admin, or, to separate duties, Observer, Supervisor, ConfigureAdmin and SecurityAdmin"
        ))),
    }
}

async fn add_person(options: &Options, name: &str, roles: &[&str]) -> Result<(), CliError> {
    check_roles(roles)?;
    let roles = if roles.is_empty() {
        vec![AccessLevel::Operator.name()]
    } else {
        roles.to_vec()
    };
    ensure_own_service(options).await?;
    let mut client = connect(options).await?;
    // Asked first, so a refusal comes before a password is typed twice.
    client.people().await?;
    let password = terminal::read_new_password(&format!("New password for {name}"))?;
    client.add_person(name, password.as_str(), &roles).await?;
    print_line(format!(
        "added {name} as {}; they sign in with `--as {name}`",
        roles.join(", ")
    ))
}

async fn set_roles(options: &Options, name: &str, roles: &[&str]) -> Result<(), CliError> {
    check_roles(roles)?;
    ensure_own_service(options).await?;
    connect(options)
        .await?
        .set_person_roles(name, roles)
        .await?;
    print_line(format!("{name} is now {}", roles.join(", ")))
}

async fn remove_person(options: &Options, name: &str) -> Result<(), CliError> {
    ensure_own_service(options).await?;
    connect(options).await?.remove_person(name).await?;
    print_line(format!("removed {name}"))
}

async fn list_people(options: &Options) -> Result<(), CliError> {
    ensure_own_service(options).await?;
    let people = connect(options).await?.people().await?;
    let rows: Vec<Vec<String>> = people
        .iter()
        .map(|person| {
            let state = if person["enabled"] == false {
                "disabled"
            } else if person["locked_until"].is_string() {
                "locked after failed logins"
            } else {
                ""
            };
            vec![
                name_of(person),
                words_of(&person["roles"]),
                state.to_string(),
            ]
        })
        .collect();
    print_line(table(&["NAME", "ROLE", ""], &rows))
}

async fn add_program(options: &Options, name: &str) -> Result<(), CliError> {
    let account = match &options.account {
        None => PeerAccount::current().map_err(|error| {
            CliError::Failed(format!("could not read this process's account: {error}"))
        })?,
        Some(account) => computer_account(account)?,
    };
    ensure_own_service(options).await?;
    connect(options)
        .await?
        .add_program(name, &json!(account))
        .await?;
    let who = options.account.as_deref().unwrap_or("this account");
    print_line(format!(
        "added {name}; whatever runs as {who} now signs in as it, with no key or password"
    ))
}

async fn remove_program(options: &Options, name: &str) -> Result<(), CliError> {
    ensure_own_service(options).await?;
    connect(options).await?.remove_program(name).await?;
    print_line(format!("removed {name}"))
}

async fn list_programs(options: &Options) -> Result<(), CliError> {
    ensure_own_service(options).await?;
    let programs = connect(options).await?.programs().await?;
    if programs.is_empty() {
        return print_line("no programs yet; `anet program add <name>` adds one");
    }
    let rows: Vec<Vec<String>> = programs
        .iter()
        .map(|program| {
            vec![
                name_of(program),
                program["purpose"].as_str().unwrap_or("").to_string(),
                match words_of(&program["accounts"]) {
                    accounts if accounts.is_empty() => "signs in with its key".to_string(),
                    accounts => accounts,
                },
                if program["enabled"] == false {
                    "disabled".to_string()
                } else {
                    String::new()
                },
            ]
        })
        .collect();
    print_line(table(&["NAME", "PURPOSE", "ACCOUNT", ""], &rows))
}

fn name_of(principal: &Value) -> String {
    printable(principal["name"].as_str().unwrap_or("?")).into_owned()
}

fn words_of(list: &Value) -> String {
    let words: Vec<&str> = list
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    words.join(", ")
}

#[cfg(unix)]
fn computer_account(name: &str) -> Result<PeerAccount, CliError> {
    let (uid, _) = anet_host_helper::server::account(name)
        .map_err(|_| CliError::Failed(format!("this machine has no account named {name:?}")))?;
    Ok(PeerAccount::Unix { uid })
}

#[cfg(windows)]
fn computer_account(name: &str) -> Result<PeerAccount, CliError> {
    let sid = crate::service::windows::account_sid(name).map_err(|error| {
        CliError::Failed(format!(
            "this machine has no account named {name:?}: {error}"
        ))
    })?;
    Ok(PeerAccount::Windows { sid })
}
