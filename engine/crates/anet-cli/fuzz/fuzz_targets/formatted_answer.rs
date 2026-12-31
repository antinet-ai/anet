//! Any text as a model's answer, in any pieces and at any width, written to
//! a terminal as the chat writes it (specs/0199, TSC-28 to TSC-30): the
//! writer ends, the streamed answer stands as the same answer given whole,
//! nothing that steers a terminal is shown, and every letter of the answer
//! is.

#![no_main]
#![allow(dead_code, unused_imports)]

mod chat;
mod home;
mod screen;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|input: (&str, Vec<u8>, u8)| {
    let (answer, piece_sizes, columns) = input;
    chat::formatted::fuzzing::streamed_answer(answer, &piece_sizes, columns);
});
