//! One runtime per fuzzing process, packaged from `ANET_TEST_OPENVINO_DIR`
//! into a directory of its own under the system temporary directory. The
//! harness holds OpenVINO handles, which are not `Sync`, and libFuzzer
//! drives the target from one thread, so it lives in that thread's storage.

use anet_decide::harness::ReaderHarness;
use std::cell::LazyCell;

thread_local! {
    pub static HARNESS: LazyCell<ReaderHarness> = LazyCell::new(|| {
        let archive = std::env::var_os("ANET_TEST_OPENVINO_DIR").expect(
            "Set ANET_TEST_OPENVINO_DIR to the root of an unpacked OpenVINO 2026.4.1 archive",
        );
        let bundle =
            std::env::temp_dir().join(format!("anet-decide-fuzz-{}", std::process::id()));
        ReaderHarness::from_archive(std::path::Path::new(&archive), &bundle)
            .expect("Failed to load the runtime for fuzzing")
    });
}
