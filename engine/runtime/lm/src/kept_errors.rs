//! Why the runtime refused something, in its own words: it says so only in
//! its log.

use std::ffi::CStr;

/// Stops keeping the lines when it goes, also where the act panics.
struct Keeping;

impl Drop for Keeping {
    fn drop(&mut self) {
        // SAFETY: the call changes only a value of this thread.
        unsafe { anet_lm_sys::lm_ext_errors_keep(false) };
    }
}

/// Runs `act` and returns what it does with the error lines the runtime
/// logged on this thread meanwhile, one refusal to a line.
pub fn errors_logged_while<T>(act: impl FnOnce() -> T) -> (T, Vec<String>) {
    // SAFETY: the call changes only a value of this thread.
    unsafe { anet_lm_sys::lm_ext_errors_keep(true) };
    let keeping = Keeping;
    let done = act();
    // SAFETY: the runtime hands over a text it allocated, or null.
    let taken = unsafe { anet_lm_sys::lm_ext_errors_take() };
    drop(keeping);
    if taken.is_null() {
        return (done, Vec::new());
    }
    // SAFETY: the text ends with a zero byte and is freed once, below.
    let text = unsafe { CStr::from_ptr(taken) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: it came from the runtime's allocator a few lines above.
    unsafe { anet_lm_sys::lm_ext_string_free(taken) };
    let lines = text
        .lines()
        .map(without_its_function)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect();
    (done, lines)
}

/// The runtime starts a line with the name of the function that logged it.
fn without_its_function(line: &str) -> &str {
    let line = line.trim();
    match line.split_once(": ") {
        Some((function, rest))
            if !function.is_empty()
                && function
                    .chars()
                    .all(|letter| letter.is_ascii_alphanumeric() || letter == '_') =>
        {
            rest.trim()
        }
        _ => line,
    }
}

#[cfg(test)]
mod tests {
    use super::without_its_function;

    #[test]
    fn a_line_is_kept_without_the_function_that_logged_it() {
        assert_eq!(
            without_its_function(
                "lm_model_load: error loading model: unknown model architecture: 'x'\n"
            ),
            "error loading model: unknown model architecture: 'x'"
        );
        assert_eq!(without_its_function("no function here"), "no function here");
        assert_eq!(
            without_its_function("a sentence: with a colon"),
            "a sentence: with a colon"
        );
    }
}
