#![no_main]

mod fuzzer_entry;

use anet_serve::api::fuzzing::{
    administration_bodies, chat_body, completion_bodies, embeddings_body, import_descriptions,
    messages_body, rerank_body, responses_body, task_bodies, typed_bodies,
};
use libfuzzer_sys::fuzz_target;

// Every route that takes JSON reads it from any program or person that may
// connect, before anything about the caller is trusted beyond its login
// (specs/0067, TMF-13). The first byte picks the route, so the fuzzer can
// learn each route's shape on its own.
fuzz_target!(|data: &[u8]| {
    let Some((route, body)) = data.split_first() else {
        return;
    };
    match route % 10 {
        0 => chat_body(body),
        1 => messages_body(body),
        2 => responses_body(body),
        3 => embeddings_body(body),
        4 => task_bodies(body),
        5 => typed_bodies(body),
        6 => import_descriptions(body),
        7 => rerank_body(body),
        8 => completion_bodies(body),
        _ => administration_bodies(body),
    }
});
