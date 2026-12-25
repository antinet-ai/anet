use super::plan::Plan;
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
fn a_test_does_not_go_on_with_another_program_placement_or_time() {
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
        ..begun.clone()
    };
    let another_time = Setting {
        prompt_time: None,
        ..begun
    };
    for with in [
        another_program,
        another_placement,
        other_threads,
        another_time,
    ] {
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

fn plan_of(record: &Record) -> Result<Plan, CoverageError> {
    match plan::step(record)? {
        Step::Done(plan) => Ok(plan),
        Step::Trial(task, settings) => panic!("{task:?} with {settings:?} is missing"),
    }
}

/// Without the time each trial was asked at.
fn as_before_the_fixed_time(mut record: Record) -> Record {
    for trial in &mut record.trials {
        trial.with.prompt_time = None;
    }
    record
}

#[test]
fn a_plan_has_the_one_time_of_its_trials() {
    let mut record = dense_record();
    let with = measured(()).with;
    let plan = plan_of(&record).unwrap();
    assert!(with.prompt_time.is_some());
    assert_eq!(plan.prompt_time, with.prompt_time);

    record.trials[0].with.prompt_time = None;
    let refusal = plan_of(&record).unwrap_err();
    assert!(refusal.to_string().contains("different times"), "{refusal}");
}

#[test]
fn trials_of_another_time_do_not_go_on() {
    let with = measured(()).with;
    ensure_trials_go_on(&dense_record(), &with).unwrap();
    let earlier = as_before_the_fixed_time(dense_record());
    let refusal = ensure_trials_go_on(&earlier, &with).unwrap_err();
    assert!(refusal.to_string().contains("another time"), "{refusal}");
}

#[test]
fn no_test_is_asked_under_a_plan_of_another_time() {
    let with = measured(()).with;
    let folder = anet_test_support::private_temp_dir();
    let path = folder.path().join("model.cache-precision.json");
    let write_plan_of = |record: &Record| {
        plan_of(record)
            .unwrap()
            .write(&plan::plan_path(&path))
            .unwrap();
    };
    write_plan_of(&dense_record());
    let (plan, time) = plan_to_ask(&dense_record(), &with, &path).unwrap();
    assert_eq!(plan.prompt_time, with.prompt_time);
    assert_eq!(time, with.rendering_time().unwrap());

    let earlier = as_before_the_fixed_time(dense_record());
    write_plan_of(&earlier);
    let refusal = plan_to_ask(&earlier, &with, &path).unwrap_err();
    assert!(refusal.to_string().contains("another time"), "{refusal}");
}

/// A trial as the program without a fixed time wrote it.
const EARLIER_TRIAL: &str = r#"{"with":{"engine_commit":"aa6032fd","runtime":"anet-lm-sys 0.1.0","machine":"linux x86_64","device":"Gpu { device_index: 0 }","host_expert_layers":15,"threads":6,"date":"2026-12-25"},"figures":{"task":"retrieval","settings":{"difficulty":1,"longest_answer":2048,"thinking":"closed_block"},"plan_sha256":null,"is_valid":false,"documents":[{"tokens":8140,"full":[true,false],"full_tokens":[14,2048],"full_unreadable":0,"eight_bit":null,"eight_bit_unreadable":0}]}}"#;
/// The digests that program gives the plan of [`dense_record`].
const EARLIER_TRIALS_SHA256: &str =
    "ee36785c3f94687b8b7d7b7edb1428a3a4efa726809ee4ca7cfb4b1951fed4c0";
const EARLIER_PLAN_SHA256: &str =
    "07ef6f1d9250fe1735b8f9bdbf033d401cedc4471f068cc43a4677f3039b43ec";

/// The digest of a plan stands in the tests asked under it, and each of the
/// two programs has to find the one the other wrote.
#[test]
fn records_and_digests_are_the_same_as_before_the_fixed_time() {
    let trial: Measured<TaskResult> = serde_json::from_str(EARLIER_TRIAL).unwrap();
    assert_eq!(serde_json::to_string(&trial).unwrap(), EARLIER_TRIAL);

    let record = dense_record();
    let plan = plan_of(&record).unwrap();
    let earlier_plan = plan_of(&as_before_the_fixed_time(record)).unwrap();
    assert!(earlier_plan.prompt_time.is_none());
    for plan in [plan, earlier_plan] {
        assert_eq!(plan.trials_sha256, EARLIER_TRIALS_SHA256);
        assert_eq!(plan.sha256().unwrap(), EARLIER_PLAN_SHA256);
    }
}

#[test]
fn a_record_with_a_field_that_is_gone_is_read() {
    let mut written = serde_json::to_value(dense_record()).unwrap();
    written["prompt_tells_the_time"] = false.into();
    let bytes = serde_json::to_vec(&written).unwrap();
    Record::from_bytes(&bytes, Path::new("record")).unwrap();
}
