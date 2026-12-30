//! What every export of the C interface shares (specs/0059, CPP-1): the
//! failure handed to C, the panic guard, and the readers of C text and JSON.

use crate::{AntinetClient, AntinetError};
use antinet::{AntinetError as ClientError, Client};
use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Why a call failed, before it is handed to C.
#[derive(Debug)]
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
    error: *mut *mut AntinetError,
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
            Box::into_raw(Box::new(AntinetError::new(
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

thread_local! {
    /// Whether this thread is inside a stream's chunk callback.
    static IN_STREAM_CALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the thread for as long as a chunk callback runs.
pub(crate) struct StreamCallback;

impl StreamCallback {
    pub(crate) fn begin() -> Self {
        IN_STREAM_CALLBACK.set(true);
        Self
    }
}

impl Drop for StreamCallback {
    fn drop(&mut self) {
        IN_STREAM_CALLBACK.set(false);
    }
}

/// Refuses a call made from inside a chunk callback. The stream holds its
/// client and the thread's runtime until it returns: a call on the same
/// client would wait for itself, and one on another client would start a
/// runtime inside a runtime (specs/0120, LCS-20).
pub(crate) fn refuse_inside_stream_callback() -> Result<(), Failure> {
    if IN_STREAM_CALLBACK.get() {
        return Err(argument(
            "a client function was called from inside a stream callback; return from the callback first",
        ));
    }
    Ok(())
}

/// Runs an async call on the client's runtime, holding its connection.
pub(crate) unsafe fn with_client<T>(
    client: *mut AntinetClient,
    call: impl AsyncFnOnce(&mut Client) -> Result<T, Failure>,
) -> Result<T, Failure> {
    refuse_inside_stream_callback()?;
    if client.is_null() {
        return Err(argument("client is null"));
    }
    // SAFETY: a non-null client came from `antinet_connect` and is not freed.
    let client = unsafe { &*client };
    let mut connection = client
        .client
        .lock()
        .map_err(|_| argument("the client is unusable after an internal failure"))?;
    client.runtime.block_on(call(&mut connection))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message_of(failure: Result<(), Failure>) -> String {
        match failure {
            Err(failure) => failure.message,
            Ok(()) => panic!("the call was not refused"),
        }
    }

    #[test]
    fn a_call_from_inside_a_stream_callback_is_refused_until_the_callback_returns() {
        assert!(refuse_inside_stream_callback().is_ok());
        {
            let _callback = StreamCallback::begin();
            assert!(message_of(refuse_inside_stream_callback()).contains("stream callback"));
            // SAFETY: a null client is refused before it is read.
            let on_a_client = unsafe { with_client(std::ptr::null_mut(), async |_client| Ok(())) };
            assert!(message_of(on_a_client).contains("stream callback"));
        }
        assert!(refuse_inside_stream_callback().is_ok());
    }
}
