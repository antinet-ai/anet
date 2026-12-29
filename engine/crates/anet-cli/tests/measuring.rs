//! specs/0191, MSR-8 to MSR-10: a model measured in a process of its own,
//! which gets the header and nothing else, is held to its limits, and whose
//! end is one refusal and no more. The figures come from the headers in
//! `ANET_TEST_HEADERS` where it is set, and from the test model otherwise.

use anet_explain::EngineBudget;
use anet_explain::llm::FlashAttention;
use anet_explain::measure::{
    ContextPair, MeasureError, MeasuredModel, Measurer, Question, WeightsPlace, for_a_stored_model,
    measure,
};
use anet_explain::memory::ContextLayout;
use anet_serve::measuring::{MEASURE_COMMAND, MeasuringLimits, MeasuringProcess};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const BUDGET_BYTES: u64 = 2 << 30;

fn budget() -> Arc<EngineBudget> {
    EngineBudget::new(BUDGET_BYTES, NonZeroU32::MIN).unwrap()
}

fn anet(budget: &Arc<EngineBudget>) -> MeasuringProcess {
    MeasuringProcess::new(
        PathBuf::from(env!("CARGO_BIN_EXE_anet")),
        vec![MEASURE_COMMAND.into()],
        Arc::clone(budget),
    )
}

fn question(path: &Path) -> Question {
    let header = anet_gguf::read(path).unwrap();
    let contexts = [4_096, 32_768]
        .map(|tokens| ContextLayout::chat(tokens, NonZeroU32::MIN, FlashAttention::On))
        .map(ContextPair::alone);
    Question {
        model: MeasuredModel {
            files: header.files,
            place: WeightsPlace::Cpu { repack: true },
        },
        drafter: None,
        contexts: contexts.to_vec(),
        threads: 4,
    }
}

fn test_model() -> PathBuf {
    PathBuf::from(std::env::var_os("TEST_MODEL").expect("TEST_MODEL names a model file"))
}

#[test]
fn the_process_answers_as_a_measurement_here_does() {
    let question = question(&test_model());
    let budget = budget();
    let started = Instant::now();
    let answer = anet(&budget).measure(&question).unwrap();
    println!("answered in {:?}", started.elapsed());
    assert_eq!(answer, measure(&question).unwrap());
    assert_eq!(budget.reserved_bytes(), 0);
}

#[test]
fn a_header_the_runtime_refuses_is_refused_with_its_reason() {
    let mut question = question(&test_model());
    let file = &question.model.files[0];
    let mut bytes = file.bytes().to_vec();
    let name = b"qwen3";
    let at = bytes
        .windows(name.len())
        .position(|window| window == name)
        .expect("the architecture's name");
    bytes[at..at + name.len()].copy_from_slice(b"qwenX");
    question.model.files = vec![anet_gguf::HeaderFile::new(bytes, file.file_bytes())];
    let refused = anet(&budget()).measure(&question).unwrap_err();
    let MeasureError::Refused { reason, .. } = &refused else {
        panic!("{refused:?}");
    };
    assert!(reason.contains("qwenX"), "{reason}");
}

#[test]
fn a_process_that_holds_or_takes_too_much_is_ended() {
    let question = question(&test_model());
    let limited = |limits| anet(&budget()).with_limits(limits).measure(&question);
    let small = limited(MeasuringLimits {
        most_bytes: 16 << 20,
        ..MeasuringLimits::default()
    });
    #[cfg(not(windows))]
    assert_eq!(small, Err(MeasureError::HeldTooMuch(16 << 20)));
    #[cfg(windows)]
    assert!(
        matches!(
            small,
            Err(MeasureError::HeldTooMuch(_) | MeasureError::Ended(_))
        ),
        "{small:?}"
    );
    let short = limited(MeasuringLimits {
        longest_run: Duration::from_millis(1),
        ..MeasuringLimits::default()
    });
    assert_eq!(short, Err(MeasureError::TookTooLong(0)));
}

/// On a card a stored model is measured in the service, whose driver runs
/// already. A header that somebody sent never is, whatever it costs. Runs
/// only where `ANET_TEST_GPU` is set.
#[test]
fn only_a_stored_model_is_measured_beside_the_service_s_driver() {
    if std::env::var_os("ANET_TEST_GPU").is_none() {
        return;
    }
    let mut question = question(&test_model());
    question.model.place = anet_explain::memory::whole_card().unwrap();
    let without_a_program =
        MeasuringProcess::new(PathBuf::from("no-such-program"), Vec::new(), budget());
    let started = Instant::now();
    let stored = for_a_stored_model(|| without_a_program.measure(&question)).unwrap();
    println!("measured in {:?}", started.elapsed());
    let sent = without_a_program.measure(&question);
    assert!(matches!(sent, Err(MeasureError::Process(_))), "{sent:?}");
    let started = Instant::now();
    assert_eq!(anet(&budget()).measure(&question).unwrap(), stored);
    println!("answered by a process in {:?}", started.elapsed());

    question.model.place = WeightsPlace::Cpu { repack: true };
    let on_the_processor = for_a_stored_model(|| without_a_program.measure(&question));
    assert!(matches!(on_the_processor, Err(MeasureError::Process(_))));
}

/// MSR-9: a measurement waits for room, takes it from no model and is told
/// that there is none.
#[test]
fn a_full_budget_is_not_measured_in() {
    let budget = budget();
    let _model = budget.reserve(BUDGET_BYTES, "a model").unwrap();
    let refused = anet(&budget)
        .with_limits(MeasuringLimits {
            patience: Duration::from_millis(50),
            ..MeasuringLimits::default()
        })
        .measure(&question(&test_model()));
    assert!(
        matches!(refused, Err(MeasureError::NoRoom { .. })),
        "{refused:?}"
    );
}

/// A program that is no `anet` answers nothing that is taken for a figure.
#[cfg(unix)]
#[test]
fn an_answer_that_is_none_is_no_measurement() {
    for (program, argument) in [
        ("/usr/bin/true", ""),
        ("/usr/bin/false", ""),
        ("/bin/echo", "{}"),
    ] {
        let process =
            MeasuringProcess::new(PathBuf::from(program), vec![argument.into()], budget());
        let answer = process.measure(&question(&test_model()));
        assert!(matches!(answer, Err(MeasureError::Ended(_))), "{answer:?}");
    }
}
