//! `/v1/people` and `/v1/programs` (specs/0165, OWN-4 to OWN-9): the site's
//! accounts, changed while the service runs. They answer on this machine's
//! own socket or pipe only.

use super::{ApiError, AppState, parse_body};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::errors::AccessError;
use anet_trust::{
    Action, Password, PeerAccount, PrincipalKind, ProgramPurpose, Role, Session, SiteProfile,
    role_words, roles_named,
};
use axum::Json;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{HeaderMap, StatusCode};
use bytes::Bytes;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use zeroize::Zeroizing;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NewPerson {
    name: String,
    password: String,
    roles: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PersonRoles {
    roles: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NewProgram {
    name: String,
    account: PeerAccount,
}

/// The caller's session, where accounts may be managed at all (OWN-8).
fn manager(
    state: &AppState,
    connection: &ConnectionInfo,
    headers: &HeaderMap,
    action: Action,
) -> Result<Session, ServeError> {
    if !connection.is_over_own_socket() {
        return Err(ServeError::AccountsOverNetwork);
    }
    let session = state.authorized_session(connection, headers, action)?;
    if state.access.settings().profile == SiteProfile::Personal {
        return Err(ServeError::AccountsOnPersonalSite);
    }
    Ok(session)
}

/// Runs an account change off the async threads: it hashes a password or
/// waits for the disk.
async fn change(
    state: &AppState,
    connection: &ConnectionInfo,
    work: impl FnOnce(&anet_trust::AccessControl) -> Result<(), AccessError> + Send + 'static,
) -> Result<(), ApiError> {
    let access = std::sync::Arc::clone(&state.access);
    tokio::task::spawn_blocking(move || work(&access))
        .await
        .map_err(|error| ServeError::Engine(format!("the account task failed: {error}")))?
        .map_err(|error| state.settle(connection, error.into()))?;
    Ok(())
}

fn roles(words: &[String]) -> Result<BTreeSet<Role>, ServeError> {
    if words.is_empty() {
        return Err(ServeError::Bound {
            field: "roles",
            reason: "a person needs at least one role: operator, engineer or admin".to_string(),
        });
    }
    let mut roles = BTreeSet::new();
    for word in words {
        roles.extend(roles_named(word).ok_or_else(|| AccessError::UnknownRole(word.clone()))?);
    }
    Ok(roles)
}

pub(super) async fn people(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let session = manager(&state, &connection, &headers, Action::ManagePrincipals)?;
    let people: Vec<Value> = state
        .access
        .principals(&session)
        .map_err(ServeError::from)?
        .into_iter()
        .filter(|principal| principal.kind == PrincipalKind::Person)
        .map(|person| {
            json!({
                "name": person.name,
                "roles": role_words(&person.roles),
                "enabled": person.enabled,
                "locked_until": person.locked_until,
            })
        })
        .collect();
    Ok(Json(json!({ "object": "list", "data": people })))
}

pub(super) async fn add_person(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<StatusCode, ApiError> {
    let session = manager(&state, &connection, &headers, Action::ManagePrincipals)?;
    let person: NewPerson = parse_body(&body, &state.settings())?;
    let password = Zeroizing::new(person.password);
    let roles = roles(&person.roles)?;
    change(&state, &connection, move |access| {
        access.add_person(
            &session,
            &person.name,
            &Password::new(password.as_str()),
            &roles,
        )
    })
    .await?;
    Ok(StatusCode::CREATED)
}

pub(super) async fn set_person_roles(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<StatusCode, ApiError> {
    let session = manager(&state, &connection, &headers, Action::ManageRoles)?;
    let wanted: PersonRoles = parse_body(&body, &state.settings())?;
    let roles = roles(&wanted.roles)?;
    change(&state, &connection, move |access| {
        access.set_roles(&session, &name, &roles)
    })
    .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub(super) async fn remove_person(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
) -> Result<StatusCode, ApiError> {
    remove(&state, &connection, &headers, name, PrincipalKind::Person).await
}

pub(super) async fn programs(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let session = manager(&state, &connection, &headers, Action::ManagePrincipals)?;
    let bindings = state.access.bindings(&session).map_err(ServeError::from)?;
    let programs: Vec<Value> = state
        .access
        .principals(&session)
        .map_err(ServeError::from)?
        .into_iter()
        .filter(|principal| principal.kind == PrincipalKind::Program)
        .map(|program| {
            let accounts: Vec<String> = bindings
                .iter()
                .filter(|binding| binding.principal == program.name)
                .map(|binding| binding.account.to_string())
                .collect();
            json!({
                "name": program.name,
                "purpose": program.purpose.map(ProgramPurpose::name),
                "accounts": accounts,
                "enabled": program.enabled,
            })
        })
        .collect();
    Ok(Json(json!({ "object": "list", "data": programs })))
}

pub(super) async fn add_program(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<StatusCode, ApiError> {
    let session = manager(&state, &connection, &headers, Action::ManagePrincipals)?;
    let program: NewProgram = parse_body(&body, &state.settings())?;
    change(&state, &connection, move |access| {
        access.add_local_program(
            &session,
            &program.name,
            ProgramPurpose::Product,
            &program.account,
        )
    })
    .await?;
    Ok(StatusCode::CREATED)
}

pub(super) async fn remove_program(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(name): Path<String>,
    headers: HeaderMap,
) -> Result<StatusCode, ApiError> {
    remove(&state, &connection, &headers, name, PrincipalKind::Program).await
}

async fn remove(
    state: &AppState,
    connection: &ConnectionInfo,
    headers: &HeaderMap,
    name: String,
    kind: PrincipalKind,
) -> Result<StatusCode, ApiError> {
    let session = manager(state, connection, headers, Action::ManagePrincipals)?;
    change(state, connection, move |access| {
        let named = access
            .principals(&session)?
            .into_iter()
            .find(|principal| principal.name == name)
            .ok_or_else(|| AccessError::UnknownPrincipal(name.clone()))?;
        if named.kind != kind {
            return Err(match kind {
                PrincipalKind::Person => AccessError::NotAPerson(name),
                PrincipalKind::Program => AccessError::NotAProgram(name),
            });
        }
        access.remove_principal(&session, &name)
    })
    .await?;
    state
        .tidy_changes()
        .await
        .map_err(|error| state.settle(connection, error))?;
    Ok(StatusCode::NO_CONTENT)
}
