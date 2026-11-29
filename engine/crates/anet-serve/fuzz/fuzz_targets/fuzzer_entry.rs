use std::ffi::{c_char, c_int};

unsafe extern "C" {
    fn LLVMFuzzerRunDriver(
        argument_count: *mut c_int,
        arguments: *mut *mut *mut c_char,
        test_one_input: unsafe extern "C" fn(*const u8, usize) -> c_int,
    ) -> c_int;

    fn LLVMFuzzerTestOneInput(data: *const u8, size: usize) -> c_int;
}

// The language-model library's multimodal archive carries a debug tool's
// `main`. A fuzz target has no `main` of its own, and that archive comes
// before the fuzzer's on the link line, so the linker took the debug tool as
// the entry point: the build then failed on the tool's download code, and
// had it linked, the binary would have run the tool and never the fuzzer.
// Defining `main` in the target's own object leaves both archives' `main`
// unloaded. It does what the fuzzer's own `main` does.
#[unsafe(no_mangle)]
pub extern "C" fn main(mut argument_count: c_int, mut arguments: *mut *mut c_char) -> c_int {
    unsafe { LLVMFuzzerRunDriver(&mut argument_count, &mut arguments, LLVMFuzzerTestOneInput) }
}
