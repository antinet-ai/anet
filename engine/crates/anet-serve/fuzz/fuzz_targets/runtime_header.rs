#![no_main]

mod fuzzer_entry;

use std::num::NonZeroU32;

use anet_explain::llm::FlashAttention;
use anet_explain::measure::{ContextPair, MeasuredModel, Question, WeightsPlace, measure};
use anet_explain::memory::ContextLayout;
use anet_gguf::HeaderFile;
use libfuzzer_sys::fuzz_target;

/// The file goes on past the header, so that weights may lie anywhere in it.
const FILE_BYTES: u64 = 64 << 20;

// The header of a model file comes from outside (specs/0192, FAM-5), and the
// runtime measures from it what a load takes (specs/0191, MSR-8). A process
// of its own does that in the service, so an abort of the runtime is one
// refused model; a fault in memory is what this looks for.
fuzz_target!(|header: &[u8]| {
    let contexts = [64, 1_024]
        .map(|tokens| ContextLayout::chat(tokens, NonZeroU32::MIN, FlashAttention::On))
        .map(ContextPair::alone);
    // A refusal is as good an answer as a figure.
    drop(measure(&Question {
        model: MeasuredModel {
            files: vec![HeaderFile::new(header.to_vec(), FILE_BYTES)],
            place: WeightsPlace::Cpu { repack: true },
        },
        drafter: None,
        contexts: contexts.to_vec(),
        threads: 2,
    }));
});
