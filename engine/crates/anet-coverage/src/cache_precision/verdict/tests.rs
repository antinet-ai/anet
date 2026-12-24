use super::needed::NEEDED_MODELS;
use super::page::page_of;
use super::*;
use crate::cache_precision::divergence::{Compared, DepthFigure, DivergenceFigure};
use crate::cache_precision::record::Measured;
use crate::cache_precision::tasks::TaskSettings;

fn documents(wrong_in_eight_bits: usize) -> Vec<DocumentResult> {
    (0..40)
        .map(|number| DocumentResult {
            tokens: 8_192,
            full: (0..15).map(|item| item < 9).collect(),
            eight_bit: Some(
                (0..15)
                    .map(|item| item < 9 && !(item == 0 && number < wrong_in_eight_bits))
                    .collect(),
            ),
        })
        .collect()
}

#[test]
fn the_interval_holds_the_difference_and_widens_with_it() {
    let same = documents(0);
    let figure = figure_of(Task::Code, None, &[&same]);
    assert_eq!(
        (figure.lowest, figure.difference, figure.highest),
        (0.0, 0.0, 0.0)
    );
    assert!((figure.full_right - 0.6).abs() < 1e-12);
    // Six of 600 items are lost, one in each of six documents.
    let worse = documents(6);
    let figure = figure_of(Task::Code, None, &[&worse]);
    assert!((figure.difference + 1.0).abs() < 1e-12);
    assert!(figure.lowest < -1.0 && figure.lowest > -2.2, "{figure:?}");
    assert!(figure.highest > -1.0 && figure.highest < 0.0, "{figure:?}");
    assert_eq!(figure, figure_of(Task::Code, None, &[&worse]));
}

fn measured<T>(figures: T) -> Measured<T> {
    Measured {
        with: Setting {
            engine_commit: "0173abcd".to_string(),
            runtime: "runtime".to_string(),
            machine: "machine".to_string(),
            device: "Cpu".to_string(),
            threads: 4,
            date: "2026-12-24".to_string(),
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

fn test_of(task: Task, wrong_in_eight_bits: usize) -> Measured<TaskResult> {
    let settings = TaskSettings {
        difficulty: 1,
        is_pilot: false,
        documents: None,
    };
    let mut result = TaskResult::new(task, settings);
    result.is_valid = Some(true);
    result.documents = documents(wrong_in_eight_bits);
    measured(result)
}

fn stored(name: &str, attention: AttentionKind, has_experts: bool, billions: f64) -> StoredRecord {
    StoredRecord {
        sha256: format!("record of {name}"),
        record: Record {
            model_file: name.to_string(),
            model_sha256: format!("model {name}"),
            architecture: "architecture".to_string(),
            kind: ModelKind {
                attention,
                has_experts,
            },
            parameters: Some((billions * 1e9) as u64),
            texts_sha256: "texts".to_string(),
            divergence: Some(measured(divergence(32_768, 0.001))),
            speed: None,
            pilots: Vec::new(),
            tasks: Task::ALL.map(|task| test_of(task, 0)).into(),
            limits: Vec::new(),
        },
    }
}

fn whole_set() -> Vec<StoredRecord> {
    vec![
        stored("small", AttentionKind::Dense, false, 0.6),
        stored("dense", AttentionKind::Dense, false, 8.0),
        stored("window", AttentionKind::SlidingWindow, true, 20.0),
        stored("hybrid", AttentionKind::Hybrid, true, 8.0),
    ]
}

fn verdict_after(change: impl FnOnce(&mut Vec<StoredRecord>)) -> Verdict {
    let mut records = whole_set();
    change(&mut records);
    verdict_of(&records).unwrap()
}

#[test]
fn a_whole_set_without_a_loss_passes() {
    let verdict = verdict_after(|_| {});
    assert!(verdict.default_passes, "{:?}", verdict.missing);
    assert!(verdict.choice_passes);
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
    assert!(!verdict.default_passes && !verdict.choice_passes);
    assert_eq!(verdict.missing.len(), 2 + NEEDED_MODELS.len());
    assert!(page_of(&verdict).contains("The default limit does not pass."));
}

#[test]
fn what_was_begun_and_not_finished_keeps_it_from_passing() {
    for change in [
        (|records| {
            let mut fifth = stored("fifth", AttentionKind::Dense, false, 4.0);
            let test = &mut fifth.record.tasks[0].figures;
            test.documents = documents(40);
            test.documents[39].eight_bit = None;
            records.push(fifth);
        }) as fn(&mut Vec<StoredRecord>),
        |records| records[0].record.tasks[1].figures.is_valid = None,
        |records| {
            records[0].record.tasks[2].with.engine_commit += crate::build_facts::UNCOMMITTED;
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
        assert!(!verdict.default_passes && !verdict.choice_passes);
        assert!(!verdict.missing.is_empty());
    }
}

#[test]
fn a_model_on_two_devices_counts_once() {
    let mut records = whole_set();
    let mut on_a_card = stored("small", AttentionKind::Dense, false, 0.6);
    records.push(stored("small", AttentionKind::Dense, false, 0.6));
    assert!(verdict_of(&records).is_err());
    records.pop();
    on_a_card.record.tasks.clear();
    records.push(on_a_card);
    let verdict = verdict_of(&records).unwrap();
    assert!(verdict.default_passes, "{:?}", verdict.missing);
    assert_eq!(verdict.kinds.len(), 4);
}

#[test]
fn two_files_of_one_name_are_told_apart() {
    let mut other = stored("small", AttentionKind::Dense, false, 0.6);
    other.record.model_sha256 = "another small model".to_string();
    for answers in &mut other.record.tasks[0].figures.documents {
        answers.eight_bit = Some(vec![false; answers.full.len()]);
    }
    let verdict = verdict_after(|records| records.push(other));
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
    assert!(!verdict.default_passes && verdict.choice_passes);
    assert!(verdict.missing.is_empty());
}

#[test]
fn a_loss_of_one_model_excludes_its_kind_and_one_of_all_ends_the_choice() {
    // One item in fifteen of every document is 6.7 points.
    let with_loss = |records: &mut Vec<StoredRecord>, models: usize, items: usize| {
        for stored in records.iter_mut().take(models) {
            for document in &mut stored.record.tasks[0].figures.documents {
                let answers = document.eight_bit.as_mut().unwrap();
                answers[..items].fill(false);
            }
        }
    };
    let verdict = verdict_after(|records| with_loss(records, 1, 2));
    assert!(!verdict.default_passes && verdict.choice_passes);
    let excluded: Vec<bool> = verdict
        .kinds
        .iter()
        .map(|kind| kind.is_to_be_excluded)
        .collect();
    assert_eq!(excluded, [true, false, false, false]);
    let verdict = verdict_after(|records| with_loss(records, 4, 1));
    assert!(!verdict.choice_passes && verdict.missing.is_empty());
}
