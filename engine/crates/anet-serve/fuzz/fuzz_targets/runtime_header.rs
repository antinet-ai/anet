#![no_main]

mod fuzzer_entry;

use std::io::{Seek, SeekFrom, Write};
use std::num::NonZeroU32;
use std::sync::OnceLock;

use anet_lm::context::params::LmContextParams;
use anet_lm::backend::LmBackend;
use anet_lm::model::LmModel;
use anet_lm::model::params::LmModelParams;
use libfuzzer_sys::fuzz_target;

/// The file goes on past the header, so that weights may lie anywhere in it.
const FILE_BYTES: u64 = 64 << 20;

static BACKEND: OnceLock<LmBackend> = OnceLock::new();

// The header of a model file comes from outside (specs/0192, FAM-5). The
// runtime sets the model and a context up from it without its weights, as it
// does to measure what a load takes. A process of its own does that in the
// engine, so an abort of the runtime is one failed load; a fault in memory is
// what this looks for.
fuzz_target!(|header: &[u8]| {
    let backend = BACKEND.get_or_init(|| {
        let mut backend = LmBackend::init().expect("the runtime starts");
        backend.void_logs();
        backend
    });
    let mut file = tempfile::NamedTempFile::new().expect("a file");
    file.write_all(header).expect("the header is written");
    file.as_file_mut().set_len(FILE_BYTES).expect("the length is set");
    file.seek(SeekFrom::Start(0)).expect("the file's start");
    let without_weights = LmModelParams::default()
        .with_devices(&[])
        .expect("no devices")
        .with_n_gpu_layers(0)
        .with_no_alloc(true);
    if let Ok(model) = LmModel::load_from_file(backend, file.path(), &without_weights) {
        let small = LmContextParams::default().with_n_ctx(NonZeroU32::new(64));
        // A refusal is as good an answer as a context.
        drop(model.new_context(backend, small));
    }
});
