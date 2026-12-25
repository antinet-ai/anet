use super::figures::first_answers;
use super::needed::NEEDED_MODELS;
use super::page::page_of;
use super::*;
use crate::cache_precision::divergence::{Compared, DepthFigure, DivergenceFigure};
use crate::cache_precision::documents::{
    QUESTIONS_OF_A_DOCUMENT, TEST_DOCUMENTS, TEST_PROBLEMS, first_documents,
};
use crate::cache_precision::plan::{self, Plan, Step};
use crate::cache_precision::prompt_time::PromptTime;
use crate::cache_precision::record::{Measured, Record, Setting};
use crate::cache_precision::settings::Thinking;
use crate::cache_precision::tasks::TaskResult;
use anet_explain::memory::precision::AttentionKind;

/// Documents of which full precision answers three items in five right, and
/// eight bits one less in the first `lost` of them.
pub(super) fn answered(count: usize, questions: usize, lost: usize) -> Vec<DocumentResult> {
    (0..count)
        .map(|number| {
            let full: Vec<bool> = (0..questions).map(|item| (item + number) % 5 < 3).collect();
            let mut eight_bit = full.clone();
            if number < lost
                && let Some(right) = eight_bit.iter_mut().find(|is_right| **is_right)
            {
                *right = false;
            }
            DocumentResult {
                tokens: 8_192,
                full_tokens: vec![40; questions],
                full_unreadable: 0,
                eight_bit_unreadable: 0,
                full,
                eight_bit: Some(eight_bit),
            }
        })
        .collect()
}

fn documents(task: Task, lost: usize) -> Vec<DocumentResult> {
    match task {
        Task::Reasoning => answered(TEST_PROBLEMS, 1, lost),
        Task::Retrieval | Task::Code => answered(TEST_DOCUMENTS, QUESTIONS_OF_A_DOCUMENT, lost),
    }
}

pub(in crate::cache_precision) fn measured<T>(figures: T) -> Measured<T> {
    Measured {
        with: Setting {
            engine_commit: "0173abcd".to_string(),
            runtime: "runtime".to_string(),
            machine: "machine".to_string(),
            device: "Cpu".to_string(),
            host_expert_layers: None,
            threads: 4,
            date: "2026-12-24".to_string(),
            prompt_time: Some(PromptTime::on_the_day("2026-12-24".to_string()).unwrap()),
        },
        figures,
    }
}

fn divergence(depth: u32, eight_bit: f64) -> Vec<DivergenceFigure> {
    [
        (Compared::FullInSmallSteps, 0.0),
        (Compared::EightBit, eight_bit),
    ]
    .map(|(compared, mean_divergence)| {
        let stretch = |from_tokens, to_tokens| DepthFigure {
            from_tokens,
            to_tokens,
            positions: 1,
            mean_divergence,
            same_first_token: 0.99,
        };
        DivergenceFigure {
            compared,
            micro_batch_tokens: Some(512),
            overall: stretch(0, depth),
            depths: [(0, 2_048), (2_048, 8_192), (8_192, 32_768)]
                .into_iter()
                .filter(|(from, _)| *from < depth)
                .map(|(from, to)| stretch(from, to))
                .collect(),
            texts: Vec::new(),
        }
    })
    .into()
}

/// Runs the trials the record asks for, with so many of five answers right
/// at each task and difficulty.
fn with_trials(record: &mut Record, right_of_five: fn(Task, usize) -> usize) -> Plan {
    loop {
        match plan::step(record).unwrap() {
            Step::Trial(task, settings) => {
                let right = right_of_five(task, settings.difficulty);
                let mut trial = TaskResult::new(task, settings);
                trial.is_valid = Some(true);
                trial.documents = answered(1, 50, 0);
                trial.documents[0].full = (0..50).map(|item| item % 5 < right).collect();
                trial.documents[0].eight_bit = None;
                record.trials.push(measured(trial));
            }
            Step::Done(plan) => return plan,
        }
    }
}

/// With its trials, and every planned test without a loss.
fn with_trials_and_tests(mut record: Record) -> Record {
    let plan = with_trials(&mut record, |_, _| 3);
    for of_task in &plan.tasks {
        let mut test = TaskResult::new(of_task.task, of_task.settings().next().unwrap());
        test.plan_sha256 = Some(plan.sha256().unwrap());
        test.is_valid = Some(true);
        test.documents = documents(of_task.task, 0);
        record.tasks.push(measured(test));
    }
    record
}

/// The record of a dense model that passed every task.
pub(in crate::cache_precision) fn dense_record() -> Record {
    stored("dense", AttentionKind::Dense, false, 4.0).record
}

/// The digest the spec names for the model of this name in the tests.
fn digest_of(name: &str) -> String {
    let place = match name {
        "dense" => 0,
        "window" => 1,
        "hybrid" => 2,
        "small" => 3,
        _ => return format!("model {name}"),
    };
    NEEDED_MODELS[place].sha256.to_string()
}

fn stored(name: &str, attention: AttentionKind, has_experts: bool, billions: f64) -> StoredRecord {
    StoredRecord {
        sha256: format!("record of {name}"),
        record: with_trials_and_tests(Record {
            model_file: name.to_string(),
            model_sha256: digest_of(name),
            architecture: "architecture".to_string(),
            kind: ModelKind {
                attention,
                has_experts,
            },
            parameters: Some((billions * 1e9) as u64),
            texts_sha256: "texts".to_string(),
            divergence: Some(measured(divergence(32_768, 0.001))),
            speed: None,
            ways_of_thinking: vec![Thinking::Off],
            trials: Vec::new(),
            tasks: Vec::new(),
            limits: Vec::new(),
        }),
    }
}

fn whole_set() -> Vec<StoredRecord> {
    vec![
        stored("small", AttentionKind::Dense, false, 0.6),
        stored("dense", AttentionKind::Dense, false, 4.0),
        stored("window", AttentionKind::SlidingWindow, true, 20.0),
        stored("hybrid", AttentionKind::Hybrid, true, 8.0),
    ]
}

fn verdict_after(change: impl FnOnce(&mut Vec<StoredRecord>)) -> Verdict {
    let mut records = whole_set();
    change(&mut records);
    verdict_of(&records).unwrap()
}

/// Turns so many right answers of every document wrong in eight bits.
fn lose(record: &mut StoredRecord, task: usize, items: usize) {
    for document in &mut record.record.tasks[task].figures.documents {
        document
            .eight_bit
            .as_mut()
            .unwrap()
            .iter_mut()
            .filter(|is_right| **is_right)
            .take(items)
            .for_each(|is_right| *is_right = false);
    }
}

#[test]
fn a_whole_set_without_a_loss_passes() {
    let verdict = verdict_after(|_| {});
    assert_eq!(verdict.default, Outcome::Passes, "{:?}", verdict.missing);
    assert_eq!(verdict.choice, Outcome::Passes);
    assert!(
        verdict
            .kinds
            .iter()
            .all(|kind| kind.may_be_automatic && !kind.is_to_be_excluded)
    );
    assert!(
        page_of(&verdict).contains("| hybrid with experts | hybrid | 8.0 billion | yes | no |")
    );
}

#[test]
fn nothing_passes_before_enough_models_were_measured() {
    let verdict = verdict_of(&[]).unwrap();
    assert_eq!(verdict.default, Outcome::NotJudged);
    assert_eq!(verdict.choice, Outcome::NotJudged);
    // Two models are asked to reason, and too few are valid for either.
    assert_eq!(verdict.missing.len(), 2 * NEEDED_MODELS.len() + 2 + 2);
    assert!(page_of(&verdict).contains("The default limit is not judged"));
}

#[test]
fn what_was_begun_and_not_finished_keeps_it_from_passing() {
    for change in [
        (|records| {
            let mut fifth = stored("fifth", AttentionKind::Dense, false, 4.0);
            fifth.record.tasks[0].figures.documents[14].eight_bit = None;
            records.push(fifth);
        }) as fn(&mut Vec<StoredRecord>),
        |records| records[0].record.tasks[1].figures.is_valid = None,
        |records| {
            records[0].record.tasks[1].with.engine_commit += crate::build_facts::UNCOMMITTED;
        },
        // The small model is dense too and does not stand in for it.
        |records| {
            for test in &mut records[1].record.tasks {
                test.figures.is_valid = Some(false);
            }
        },
        |records| records[1].record.divergence = None,
        |records| records[1].record.divergence = Some(measured(divergence(2_048, 0.001))),
        |records| records[1].record.divergence = Some(measured(divergence(16_384, 0.001))),
        |records| {
            records.remove(3);
        },
    ] {
        let verdict = verdict_after(change);
        assert_eq!(verdict.default, Outcome::NotJudged);
        assert_eq!(verdict.choice, Outcome::NotJudged);
        assert!(!verdict.missing.is_empty());
    }
}

#[test]
fn an_unfinished_task_tells_neither_a_figure_nor_a_direction() {
    let verdict = verdict_after(|records| {
        lose(&mut records[2], 0, 1);
        records[3].record.tasks[0].figures.documents[9].eight_bit = None;
    });
    assert!(verdict.failed_on_first_items.is_empty());
    assert!(
        verdict
            .tasks
            .iter()
            .all(|figure| figure.task != Task::Retrieval)
    );
    assert!(
        verdict
            .changed
            .iter()
            .all(|changed| changed.task != Task::Retrieval)
    );
    assert!(!page_of(&verdict).contains("| retrieval |"));
}

#[test]
fn many_changed_answers_ask_for_more_items_and_tell_nothing_else() {
    // One answer in twelve changes on each model, on two of them for the
    // better.
    let change = |records: &mut Vec<StoredRecord>| {
        for (number, stored) in records.iter_mut().enumerate() {
            if number % 2 == 0 {
                lose(stored, 0, 1);
            }
            for document in &mut stored.record.tasks[0].figures.documents {
                let better = if number % 2 == 0 { 1 } else { 2 };
                document
                    .eight_bit
                    .as_mut()
                    .unwrap()
                    .iter_mut()
                    .zip(&document.full)
                    .filter(|(_, full)| !**full)
                    .take(better)
                    .for_each(|(is_right, _)| *is_right = true);
            }
        }
    };
    let verdict = verdict_after(change);
    let changed = verdict.changed[0];
    assert_eq!((changed.changed, changed.answers), (120, 1_440));
    assert_eq!(changed.documents_needed, 25);
    assert_eq!(verdict.default, Outcome::NotJudged);
    assert!(
        verdict
            .tasks
            .iter()
            .all(|figure| figure.task != Task::Retrieval)
    );
    let verdict = verdict_after(|records| {
        change(records);
        for stored in records {
            let added = answered(10, QUESTIONS_OF_A_DOCUMENT, 0);
            stored.record.tasks[0].figures.documents.extend(added);
        }
    });
    assert_eq!(verdict.changed[0], changed);
    assert_eq!(verdict.default, Outcome::Passes, "{:?}", verdict.missing);
}

#[test]
fn items_added_later_do_not_undo_a_loss_on_the_first_ones() {
    let verdict = verdict_after(|records| {
        lose(&mut records[2], 0, 2);
        let added = answered(60, QUESTIONS_OF_A_DOCUMENT, 0);
        records[2].record.tasks[0].figures.documents.extend(added);
        records.truncate(3);
    });
    assert_eq!(verdict.failed_on_first_items, ["retrieval on window"]);
    assert_eq!(verdict.default, Outcome::Fails);
    assert_eq!(verdict.choice, Outcome::NotJudged);
}

#[test]
fn a_finished_task_excludes_a_kind_even_where_the_rest_is_left_out() {
    let verdict = verdict_after(|records| {
        lose(&mut records[2], 0, 3);
        records.drain(..2);
    });
    assert_eq!(verdict.default, Outcome::Fails);
    assert_eq!(verdict.choice, Outcome::NotJudged);
    let excluded: Vec<bool> = verdict
        .kinds
        .iter()
        .map(|kind| kind.is_to_be_excluded)
        .collect();
    assert_eq!(excluded, [true, false]);
}

#[test]
fn a_test_that_was_not_asked_as_planned_is_refused() {
    for change in [
        (|test: &mut TaskResult| test.plan_sha256 = None) as fn(&mut TaskResult),
        |test| test.plan_sha256 = Some("another plan".to_string()),
        |test| test.settings.difficulty += 1,
        |test| test.settings.longest_answer *= 2,
        |test| test.settings.thinking = Thinking::Template,
    ] {
        let mut records = whole_set();
        change(&mut records[0].record.tasks[0].figures);
        assert!(verdict_of(&records).is_err());
    }
    let mut records = whole_set();
    records[0].record.trials.pop();
    assert!(verdict_of(&records).is_err());
    let mut records = whole_set();
    records[0].record.tasks[0].with.prompt_time = None;
    assert!(verdict_of(&records).is_err());
}

#[test]
fn the_smallest_model_may_be_too_weak_for_a_task() {
    let mut records = whole_set();
    let test = &mut records[0].record.tasks[1].figures;
    test.is_valid = Some(false);
    assert!(first_answers(test.task, &test.documents[..first_documents(test.task)]).is_some());
    let verdict = verdict_of(&records).unwrap();
    assert_eq!(verdict.default, Outcome::Passes, "{:?}", verdict.missing);
    assert!(!verdict.kinds[0].may_be_automatic);
}

#[test]
fn a_model_on_two_devices_counts_once() {
    let mut records = whole_set();
    let mut on_a_card = stored("small", AttentionKind::Dense, false, 0.6);
    records.push(stored("small", AttentionKind::Dense, false, 0.6));
    assert!(verdict_of(&records).is_err());
    records.pop();
    on_a_card.record.tasks.clear();
    on_a_card.record.trials.clear();
    records.push(on_a_card);
    let verdict = verdict_of(&records).unwrap();
    assert_eq!(verdict.default, Outcome::Passes, "{:?}", verdict.missing);
    assert_eq!(verdict.kinds.len(), 4);
}

#[test]
fn two_files_of_one_name_are_told_apart() {
    let mut other = stored("small", AttentionKind::Dense, false, 0.6);
    other.record.model_sha256 = "another small model".to_string();
    for test in &mut other.record.trials {
        test.with.date = "2026-12-25".to_string();
    }
    let verdict = verdict_after(|records| {
        records.push(StoredRecord {
            record: with_trials_and_tests(Record {
                tasks: Vec::new(),
                ..other.record
            }),
            sha256: other.sha256,
        });
        lose(&mut records[4], 0, 3);
    });
    let excluded: Vec<&str> = verdict
        .kinds
        .iter()
        .filter(|kind| kind.is_to_be_excluded)
        .map(|kind| kind.model.as_str())
        .collect();
    assert_eq!(excluded, ["small (another smal)"]);
}

#[test]
fn the_limits_are_taken_from_the_figures() {
    let verdict = verdict_after(|records| {
        records[2].record.divergence = Some(measured(divergence(32_768, 0.01)));
    });
    assert_eq!(verdict.default, Outcome::Fails);
    assert_eq!(verdict.choice, Outcome::Passes);
    assert!(verdict.missing.is_empty());
}

#[test]
fn a_loss_of_all_models_ends_the_choice() {
    // Eight bits lose two items of 24 in the first documents and every item
    // of the added ones.
    let verdict = verdict_after(|records| {
        for stored in records {
            lose(stored, 0, 2);
            let added = answered(10, QUESTIONS_OF_A_DOCUMENT, 0);
            stored.record.tasks[0].figures.documents.extend(added);
            stored.record.tasks[0].figures.documents[15..]
                .iter_mut()
                .for_each(|document| document.eight_bit = Some(vec![false; 24]));
        }
    });
    assert_eq!(verdict.default, Outcome::Fails);
    assert_eq!(verdict.choice, Outcome::Fails);
    assert!(verdict.missing.is_empty(), "{:?}", verdict.missing);
}

#[test]
fn a_test_at_the_next_difficulty_takes_the_place_of_one_that_showed_no_loss() {
    let mut record = stored("dense", AttentionKind::Dense, false, 4.0).record;
    record.tasks.clear();
    record.trials.clear();
    // Four in five right ask for a harder neighbour, which is inside the
    // range as well.
    let plan = with_trials(&mut record, |task, difficulty| {
        if (task, difficulty) == (Task::Retrieval, 1) {
            4
        } else {
            3
        }
    });
    let settings: Vec<_> = plan.tasks[0].settings().collect();
    assert_eq!(settings.len(), 2);
    for (task, settings, is_valid) in [
        (Task::Retrieval, settings[0], false),
        (Task::Retrieval, settings[1], true),
        (Task::Code, plan.tasks[1].settings().next().unwrap(), true),
    ] {
        assert_eq!(
            plan::settings_now(&record, &plan, task).unwrap(),
            Some(settings)
        );
        let mut test = TaskResult::new(task, settings);
        test.plan_sha256 = Some(plan.sha256().unwrap());
        test.is_valid = Some(is_valid);
        test.documents = documents(task, 0);
        record.tasks.push(measured(test));
    }
    let verdict = verdict_after(|records| records[1].record = record);
    assert_eq!(verdict.default, Outcome::Passes, "{:?}", verdict.missing);
}

#[test]
fn added_problems_follow_the_changed_answers_of_both_models_that_reason() {
    let verdict = verdict_after(|records| {
        for stored in &mut records[2..] {
            for document in &mut stored.record.tasks[2].figures.documents[..60] {
                let changed = !document.full[0];
                document.eight_bit = Some(vec![changed]);
            }
        }
    });
    let changed = verdict.changed[2];
    assert_eq!((changed.changed, changed.answers), (120, 600));
    // One in five changed in place of 15 in 100.
    assert_eq!(changed.documents_needed, 400);
    assert_eq!(verdict.default, Outcome::NotJudged);
}
