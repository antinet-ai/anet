use super::verdict::tests::{dense_record, measured};
use super::*;

const SETTINGS: TaskSettings = TaskSettings {
    difficulty: 1,
    longest_answer: 256,
    thinking: settings::Thinking::Off,
};

/// A record with one retrieval test, asked under `plan`.
fn begun_under(plan: &str) -> Record {
    let mut record = dense_record();
    let mut test = record.tasks.swap_remove(0);
    assert_eq!(test.figures.task, Task::Retrieval);
    assert!(test.figures.has_eight_bit_answers());
    test.figures.settings = SETTINGS;
    test.figures.plan_sha256 = Some(plan.to_string());
    record.tasks = vec![test];
    record
}

fn begin(record: &mut Record, plan: &str, with: &Setting) -> Result<usize, CoverageError> {
    begun_test(record, Task::Retrieval, SETTINGS, plan, with)
}

#[test]
fn a_test_goes_on_with_the_same_plan_and_setting_on_another_day() {
    let mut record = begun_under("plan");
    let another_day = Setting {
        date: "2026-12-26".to_string(),
        ..measured(()).with
    };
    assert_eq!(begin(&mut record, "plan", &another_day).unwrap(), 0);
    assert_eq!(record.tasks.len(), 1);
}

#[test]
fn a_test_does_not_go_on_with_another_program_or_placement() {
    let begun = measured(()).with;
    let another_program = Setting {
        engine_commit: "0173ef01".to_string(),
        ..begun.clone()
    };
    let another_placement = Setting {
        host_expert_layers: Some(20),
        ..begun.clone()
    };
    let other_threads = Setting {
        threads: begun.threads + 1,
        ..begun
    };
    for with in [another_program, another_placement, other_threads] {
        let refusal = begin(&mut begun_under("plan"), "plan", &with).unwrap_err();
        assert!(
            refusal.to_string().contains("cannot be continued"),
            "{refusal}"
        );
    }
}

#[test]
fn eight_bit_answers_under_another_plan_end_the_run() {
    let refusal = begin(&mut begun_under("plan"), "new plan", &measured(()).with).unwrap_err();
    assert!(refusal.to_string().contains("another plan"), "{refusal}");
}
