#![no_main]

use anet_trust::access::fuzzing::site_policies;
use libfuzzer_sys::fuzz_target;

// A SecurityAdmin writes the site policies, and the store reads them back
// on every start (specs/0067, TMF-13).
fuzz_target!(|data: &[u8]| {
    site_policies(data);
});
