#![no_main]

mod fuzzer_entry;

use std::num::NonZeroU32;
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::time::Duration;

use anet_explain::EngineBudget;
use anet_explain::measure::{
    MeasureError, Measurer, ProjectorQuestion, ProjectorRefusal, write_projector_question,
};
use anet_gguf::HeaderFile;
use anet_serve::measuring::{
    MEASURE_COMMAND, MeasuringLimits, MeasuringProcess, PROJECTOR_COMMAND, run_projector_process,
};
use libfuzzer_sys::fuzz_target;

/// The files go on past their headers, the projector's further than any that
/// is published, so that it is not refused for weights beyond its end.
const MODEL_FILE_BYTES: u64 = 64 << 20;
const PROJECTOR_FILE_BYTES: u64 = 64 << 30;
/// The sanitizer's own memory comes on top of what the service allows.
const MOST_BYTES: u64 = 3 << 30;
/// A small model for every projector to stand beside.
const MODEL: &[u8] = include_bytes!("../seeds/runtime_header/window");

static MEASURER: LazyLock<MeasuringProcess> = LazyLock::new(|| {
    MeasuringProcess::new(
        std::env::current_exe().expect("this program has a path"),
        vec![MEASURE_COMMAND.into()],
        EngineBudget::new(4 * MOST_BYTES, NonZeroU32::MIN).expect("a budget"),
    )
    .with_limits(MeasuringLimits {
        most_bytes: MOST_BYTES,
        longest_run: Duration::from_secs(30),
        ..MeasuringLimits::default()
    })
});

// The header of a projector comes from outside (specs/0203, PRJ-14). This
// program starts itself again for each, as the service does, with the
// sanitizer in it: a stop of the runtime ends that process and is one refused
// projector, and only a fault in its memory is a finding. What the target says
// is worth something only while its seeds reach the runtime's graphs.
fuzz_target!(
    init: {
        if std::env::args().any(|argument| argument == PROJECTOR_COMMAND) {
            let _ = run_projector_process();
            std::process::exit(0);
        }
    },
    |header: &[u8]| {
        // The service reads every header itself before the runtime does.
        if anet_gguf::read_reader(header, PROJECTOR_FILE_BYTES).is_err() {
            return;
        }
        let question = ProjectorQuestion {
            model: vec![HeaderFile::new(MODEL.to_vec(), MODEL_FILE_BYTES)],
            projector: HeaderFile::new(header.to_vec(), PROJECTOR_FILE_BYTES),
            threads: 2,
        };
        match MEASURER.set_up_projector(&question) {
            Err(MeasureError::Ended(_)) => {
                let report = what_the_process_says(&question);
                assert!(!is_a_fault_in_memory(&report), "{report}");
            }
            Err(MeasureError::Process(reason)) => panic!("no process: {reason}"),
            // Nothing would be asked about the projector then.
            Ok(Err(ProjectorRefusal::Model)) => panic!("the runtime refused the seed model"),
            _ => {}
        }
    }
);

/// Everything a process that ended says, of which the service keeps one line.
fn what_the_process_says(question: &ProjectorQuestion) -> String {
    let mut process = Command::new(std::env::current_exe().expect("this program has a path"))
        .arg(PROJECTOR_COMMAND)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the process starts again");
    let mut input = process.stdin.take().expect("its input is piped");
    // One that ends early closes its input, and what it says is wanted.
    let _ = write_projector_question(&mut input, question);
    drop(input);
    let output = process.wait_with_output().expect("the process ends again");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// A tensor the file lacks is a null pointer to the runtime, and following it
/// is a stop like any other. Everything else the sanitizer reports is not.
fn is_a_fault_in_memory(report: &str) -> bool {
    report.contains("ERROR: AddressSanitizer")
        && !(report.contains("SEGV on unknown address") && report.contains("zero page"))
}
