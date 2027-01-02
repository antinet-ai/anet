//! An arbitrary search over arbitrary text (specs/0207, FND-1 to FND-6, FND-11). Whatever the two
//! hold, every word of the search is compared within its limits, and a word always finds itself.

#![no_main]

use anet_connections::halves_found;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|input: (&str, &str)| {
    let (query, text) = input;
    let apart = halves_found(query, text);
    let with_itself = halves_found(query, &format!("{text} {query}"));
    assert_eq!(apart.len(), with_itself.len());
    for (apart, with_itself) in apart.iter().zip(&with_itself) {
        assert!(
            with_itself >= &(apart + 2),
            "{query:?} does not find itself"
        );
    }
});
