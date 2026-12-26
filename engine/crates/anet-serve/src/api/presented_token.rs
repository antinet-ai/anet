//! The session token a request presents, in a header or as the console's
//! cookie (specs/0020 MSG-6, specs/0042 CON-2, specs/0180 CAR-1 to CAR-4).

use crate::errors::ServeError;
use crate::peer::{ConnectionInfo, Entry};
use crate::sessions::can_be_session_token;
use axum::http::{HeaderMap, HeaderValue, header};

/// The browser session's cookie (specs/0042, CON-2).
pub(crate) const SESSION_COOKIE: &str = "anet_session";

const API_KEY_HEADER: &str = "x-api-key";
const BEARER_SCHEME: &str = "Bearer";

/// The token a request presents: its header, or on the network listener the
/// browser session's cookie (CON-2).
pub(super) fn session_token(
    connection: &ConnectionInfo,
    headers: &HeaderMap,
) -> Result<Option<String>, ServeError> {
    let from_header = match connection.entry {
        Entry::OwnSocket | Entry::LocalPort => token_beside_placeholders(headers)?,
        Entry::EditorPort | Entry::Network => token_in_headers(headers)?,
    };
    if from_header.is_some() || crate::sessions::network_address(connection).is_none() {
        return Ok(from_header);
    }
    Ok(session_cookie(headers))
}

pub(crate) fn session_cookie(headers: &HeaderMap) -> Option<String> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|text| text.split(';'))
        .filter_map(|pair| pair.trim().split_once('='))
        .find(|(name, _)| *name == SESSION_COOKIE)
        .map(|(_, value)| value.to_string())
        .filter(|value| !value.is_empty())
}

fn token_in_headers(headers: &HeaderMap) -> Result<Option<String>, ServeError> {
    let bearer = headers
        .get(header::AUTHORIZATION)
        .map(bearer_token)
        .transpose()?;
    let api_key = headers.get(API_KEY_HEADER).map(api_key).transpose()?;
    one_token(bearer, api_key.filter(|key| !key.is_empty()))
}

/// The token of a request on a way in where the operating system names the
/// account that asks. Many apps send a made-up key because they insist on
/// one. It is passed over here, since its sender could as well leave it out.
/// What can be a token never is: a person whose session has ended would
/// otherwise act as the account's program (CAR-2).
fn token_beside_placeholders(headers: &HeaderMap) -> Result<Option<String>, ServeError> {
    let bearer = match only_value(headers, header::AUTHORIZATION.as_str())? {
        Some(value) if value.as_bytes() == BEARER_SCHEME.as_bytes() => None,
        Some(value) => Some(bearer_token(value)?),
        None => None,
    };
    let api_key = only_value(headers, API_KEY_HEADER)?
        .map(api_key)
        .transpose()?;
    one_token(
        bearer.filter(|token| can_be_session_token(token)),
        api_key.filter(|key| can_be_session_token(key)),
    )
}

fn only_value<'headers>(
    headers: &'headers HeaderMap,
    name: &str,
) -> Result<Option<&'headers HeaderValue>, ServeError> {
    let mut values = headers.get_all(name).iter();
    let first = values.next();
    if values.next().is_some() {
        return Err(ServeError::Unauthenticated(
            "a header that carries a key is sent more than once",
        ));
    }
    Ok(first)
}

fn bearer_token(value: &HeaderValue) -> Result<String, ServeError> {
    let text = value
        .to_str()
        .map_err(|_| ServeError::Unauthenticated("the Authorization header is not text"))?;
    text.strip_prefix(BEARER_SCHEME)
        .and_then(|rest| rest.strip_prefix(' '))
        .map(str::to_string)
        .ok_or(ServeError::Unauthenticated(
            "the Authorization header must be a bearer token",
        ))
}

fn api_key(value: &HeaderValue) -> Result<String, ServeError> {
    value
        .to_str()
        .map(str::to_string)
        .map_err(|_| ServeError::Unauthenticated("the x-api-key header is not text"))
}

fn one_token(
    bearer: Option<String>,
    api_key: Option<String>,
) -> Result<Option<String>, ServeError> {
    match (bearer, api_key) {
        (Some(bearer), Some(api_key)) if bearer != api_key => Err(ServeError::Unauthenticated(
            "the Authorization and x-api-key headers carry different tokens",
        )),
        (Some(token), _) | (None, Some(token)) => Ok(Some(token)),
        (None, None) => Ok(None),
    }
}

#[cfg(test)]
#[path = "presented_token_tests.rs"]
mod tests;
