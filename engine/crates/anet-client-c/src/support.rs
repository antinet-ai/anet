//! What every export of the C interface shares (specs/0059, CPP-1): the
//! failure handed to C, the panic guard, and the readers of C text and JSON.

use crate::{AnetClient, AnetError};
use anet_client::{AnetError as ClientError, Client};
use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Why a call failed, before it is handed to C.
pub(crate) struct Failure {
    pub(crate) status: c_int,
    pub(crate) code: Option<String>,
    pub(crate) message: String,
}

impl From<ClientError> for Failure {
    fn from(error: ClientError) -> Self {
        Self {
            status: error.status().map_or(0, c_int::from),
            code: error.code().map(str::to_string),
            message: error.to_string(),
        }
    }
}

pub(crate) fn argument(message: impl Into<String>) -> Failure {
    Failure {
        status: 0,
        code: None,
        message: message.into(),
    }
}

/// C text without its interior NUL bytes, which JSON and the service's
/// messages never hold but a C string cannot carry.
pub(crate) fn c_text(text: String) -> CString {
    CString::new(text.replace('\0', "")).expect("NUL bytes were removed")
}

/// Runs `call`, turning a panic into a failure, and writes the outcome to
/// `error`.
pub(crate) unsafe fn guarded<T>(
    error: *mut *mut AnetError,
    failed: T,
    call: impl FnOnce() -> Result<T, Failure>,
) -> T {
    let outcome = catch_unwind(AssertUnwindSafe(call)).unwrap_or_else(|_| {
        Err(argument(
            "an internal failure stopped the call; the client may be unusable",
        ))
    });
    let (value, failure) = match outcome {
        Ok(value) => (value, None),
        Err(failure) => (failed, Some(failure)),
    };
    if !error.is_null() {
        let written = failure.map_or(std::ptr::null_mut(), |failure| {
            Box::into_raw(Box::new(AnetError::new(
                failure.status,
                failure.code.map(c_text),
                c_text(failure.message),
            )))
        });
        // SAFETY: the caller passes a pointer it may write, or null (checked).
        unsafe { *error = written };
    }
    value
}

/// Borrowed UTF-8 text from C; `name` says which argument was wrong.
pub(crate) unsafe fn text<'a>(pointer: *const c_char, name: &str) -> Result<&'a str, Failure> {
    if pointer.is_null() {
        return Err(argument(format!("{name} is null")));
    }
    // SAFETY: the caller passes a NUL-terminated string that outlives the call.
    unsafe { CStr::from_ptr(pointer) }
        .to_str()
        .map_err(|_| argument(format!("{name} is not UTF-8")))
}

pub(crate) unsafe fn optional_text<'a>(
    pointer: *const c_char,
    name: &str,
) -> Result<Option<&'a str>, Failure> {
    if pointer.is_null() {
        Ok(None)
    } else {
        // SAFETY: as for `text`.
        unsafe { text(pointer, name) }.map(Some)
    }
}

pub(crate) fn json(text: &str, name: &str) -> Result<serde_json::Value, Failure> {
    serde_json::from_str(text).map_err(|error| argument(format!("{name} is not JSON: {error}")))
}

pub(crate) fn answer(value: &impl serde::Serialize) -> Result<*mut c_char, Failure> {
    let text = serde_json::to_string(value)
        .map_err(|error| argument(format!("the answer could not be written: {error}")))?;
    Ok(c_text(text).into_raw())
}

/// Runs an async call on the client's runtime, holding its connection.
pub(crate) unsafe fn with_client<T>(
    client: *mut AnetClient,
    call: impl AsyncFnOnce(&mut Client) -> Result<T, Failure>,
) -> Result<T, Failure> {
    if client.is_null() {
        return Err(argument("client is null"));
    }
    // SAFETY: a non-null client came from `anet_client_connect` and is not freed.
    let client = unsafe { &*client };
    let mut connection = client
        .client
        .lock()
        .map_err(|_| argument("the client is unusable after an internal failure"))?;
    client.runtime.block_on(call(&mut connection))
}
