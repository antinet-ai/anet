//! When a model's drafter is loaded, left out or refused (specs/0174,
//! DRM-23 to DRM-25, DRM-27 and DRM-39).

use std::num::NonZeroU32;
use std::sync::Arc;

use super::drafter_harness::*;
use super::*;
use crate::budget::MemoryReservation;
use crate::drafter_plan::DrafterLeftOut;
use crate::drafter_slot::DrafterFreed;
use crate::drafter_slot::{DrafterReport, DrafterState};
use crate::engine_loop::{EngineSettings, ModelEngine};
use crate::errors::{BudgetError, InitWorkerError};
use crate::llm::Model;
use crate::memory::{CacheChoice, PrecisionReason};
use crate::small_models::{
    model_an_ordinary_drafter_fits, model_beside_block_drafter, model_beside_ordinary_drafter,
    model_with_tokens, Agreement, SMALL_BLOCK,
};
use crate::test_utils::ModelBesideDrafter;

/// Loads a model beside a drafter of one kind, and the model alone.
struct Pair {
    beside_drafter: fn() -> ModelBesideDrafter,
    alone: fn() -> Arc<Model>,
}

const PAIRS: [Pair; 2] = [
    Pair {
        beside_drafter: || model_beside_ordinary_drafter(Agreement::Always),
        alone: || model_an_ordinary_drafter_fits(Agreement::Always),
    },
    Pair {
        beside_drafter: model_beside_block_drafter,
        alone: || model_with_tokens(&[]),
    },
];

/// Holds all of the model's budget but `free_bytes`, as other models would.
fn leaving(model: &Model, free_bytes: u64) -> MemoryReservation {
    let budget = model.budget();
    budget
        .reserve(budget.free_bytes() - free_bytes, "other models")
        .expect("the budget has more left")
}

fn report(model: &Model) -> DrafterReport {
    model.drafter_slot().report().expect("the bundle has one")
}

/// What the context and the prefix store of `model` reserve.
fn bytes_beside_the_weights(model: &Arc<Model>) -> u64 {
    let weights = model.budget().reserved_bytes();
    let _engine = Stepped::new(model, 1);
    model.budget().reserved_bytes() - weights
}

/// DRM-23 and DRM-24: the drafter takes only what the model, its context and
/// its prefix store leave.
#[test]
fn the_drafter_is_loaded_only_where_all_three_fit() {
    for pair in PAIRS {
        let (left_out, alone) = ((pair.beside_drafter)(), (pair.alone)());
        let for_the_target = bytes_beside_the_weights(&alone);
        assert_eq!(report(&left_out).state, DrafterState::Waiting);
        let others = leaving(&left_out, for_the_target);
        let mut engine = Stepped::new(&left_out, 1);
        let DrafterState::LeftOut(DrafterLeftOut::NoRoom {
            needed_bytes,
            free_bytes,
        }) = report(&left_out).state
        else {
            panic!("{:?}", report(&left_out));
        };
        assert_eq!(free_bytes, 0);
        assert!(needed_bytes > 0);
        assert_eq!(left_out.budget().free_bytes(), 0);
        assert!(!engine.thread.context.has_drafter());
        let answer = engine.answer("a question");
        assert_eq!(answer, Stepped::new(&alone, 1).answer("a question"));
        drop((engine, others));

        for (short_by, is_loaded) in [(1, false), (0, true)] {
            let model = (pair.beside_drafter)();
            let _others = leaving(&model, for_the_target + needed_bytes - short_by);
            let engine = Stepped::new(&model, 1);
            assert_eq!(engine.thread.context.has_drafter(), is_loaded);
            assert_eq!(
                report(&model).state == DrafterState::Loaded,
                is_loaded,
                "{:?}",
                report(&model)
            );
        }
    }
}

/// DRM-24: no drafter is worth a model that does not load.
#[test]
fn without_room_for_the_context_the_model_is_refused_as_before() {
    for pair in PAIRS {
        let (model, alone) = ((pair.beside_drafter)(), (pair.alone)());
        let for_the_target = bytes_beside_the_weights(&alone);
        let _others = leaving(&model, for_the_target - 1);
        let (commands, _queue) = std::sync::mpsc::channel();
        let refused = EngineThread::new(&model, &settings(1), commands, None)
            .err()
            .expect("the context does not fit");
        assert!(
            matches!(
                refused,
                InitWorkerError::Budget(BudgetError::MemoryExceeded { .. })
            ),
            "{refused}"
        );
    }
}

/// DRM-27 and DRM-39: nothing of the drafter is read or held.
#[test]
fn a_site_that_drafts_nothing_or_caches_in_eight_bits_loads_no_drafter() {
    let without_drafts = EngineSettings {
        max_draft_tokens: 0,
        ..settings(1)
    };
    let eight_bit = EngineSettings {
        cache: CacheChoice::eight_bit(PrecisionReason::Setting),
        ..settings(1)
    };
    for (settings, reason) in [
        (without_drafts, DrafterLeftOut::DraftingIsOff),
        (eight_bit, DrafterLeftOut::EightBitCells),
    ] {
        for pair in PAIRS {
            let (model, alone) = ((pair.beside_drafter)(), (pair.alone)());
            let _engine = Stepped::with_settings(&model, &settings);
            let _plain = Stepped::with_settings(&alone, &settings);
            assert_eq!(report(&model).state, DrafterState::LeftOut(reason.clone()));
            assert_eq!(
                model.budget().reserved_bytes(),
                alone.budget().reserved_bytes()
            );
        }
    }
}

/// DRM-24: a load that lacks room gets the drafter's, and the model it was
/// taken from answers as before.
#[test]
fn another_load_gets_the_drafter_s_memory_and_the_model_goes_on() {
    use crate::test_utils::greedy_answer;

    for pair in PAIRS {
        let (model, alone) = ((pair.beside_drafter)(), (pair.alone)());
        let engine = ModelEngine::start(Arc::clone(&model), settings(1)).expect("it starts");
        let plain = ModelEngine::start(Arc::clone(&alone), settings(1)).expect("it starts");
        let expected = greedy_answer(&plain, "a question", NonZeroU32::new(32));
        assert_eq!(
            greedy_answer(&engine, "a question", NonZeroU32::new(32)),
            expected
        );
        assert_eq!(report(&model).state, DrafterState::Loaded);

        let budget = model.budget();
        let free_beside_the_drafter = budget.free_bytes();
        let fits = budget
            .reserve_making_room(free_beside_the_drafter, "a load that fits")
            .expect("it is free");
        assert_eq!(report(&model).state, DrafterState::Loaded);
        drop(fits);
        let _load = budget
            .reserve_making_room(free_beside_the_drafter + 1, "a load that lacks a byte")
            .expect("the drafter's memory is enough");
        assert_eq!(
            engine.drafter().map(|drafter| drafter.state),
            Some(DrafterState::Freed(DrafterFreed::RoomForAnotherModel))
        );
        assert!(!budget.free_spare(), "the drafter was freed already");
        assert_eq!(
            greedy_answer(&engine, "a question", NonZeroU32::new(32)),
            expected
        );
    }
}

#[test]
fn the_report_names_the_kind_and_the_blocks() {
    let [ordinary, block] = PAIRS.map(|pair| (pair.beside_drafter)());
    let ordinary = report(&ordinary);
    let block = report(&block);
    assert_eq!((ordinary.kind, ordinary.block_size), ("ordinary", None));
    assert_eq!((block.kind, block.block_size), ("block", Some(SMALL_BLOCK)));
    assert_ne!(ordinary.digest, block.digest);
}

/// The model answers even where the runtime cannot read the drafter. On
/// Linux the store hands a copy that no later change of the file reaches.
#[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
#[test]
fn a_drafter_the_runtime_cannot_load_is_left_out() {
    for pair in PAIRS {
        let (model, alone) = ((pair.beside_drafter)(), (pair.alone)());
        model.damage_drafter();
        let mut engine = Stepped::new(&model, 1);
        assert!(
            matches!(
                report(&model).state,
                DrafterState::LeftOut(DrafterLeftOut::NotStarted(_))
            ),
            "{:?}",
            report(&model)
        );
        let mut plain = Stepped::new(&alone, 1);
        // The target was opened with room for the rows of a whole block.
        let rows_of_a_block =
            u64::from(SMALL_BLOCK) * u64::from(model.language_model.n_vocab().unsigned_abs()) * 4;
        let held = model.budget().reserved_bytes() - alone.budget().reserved_bytes();
        assert!(
            held <= crate::memory::with_margin(rows_of_a_block),
            "{held}"
        );
        assert_eq!(engine.answer("a question"), plain.answer("a question"));
    }
}

/// DRM-25: the record of a load names the drafter and what became of it.
#[test]
fn the_load_record_says_what_became_of_the_drafter() {
    let recorded_with = |free_for_the_engine: Option<u64>| {
        let model = model_beside_block_drafter();
        let _others = free_for_the_engine.map(|free_bytes| leaving(&model, free_bytes));
        let _engine = Stepped::new(&model, 1);
        let facts = model.loaded_facts().with_drafter(Some(report(&model)));
        model
            .record
            .record_loaded(&facts, None)
            .expect("the load is recorded");
        let digest = report(&model).digest.to_string();
        let log = model.security_log();
        let line = log
            .lines()
            .find(|line| line.contains("drafter_state"))
            .expect("the load is in the log")
            .to_string();
        assert!(line.contains(&digest), "{line}");
        assert!(line.contains(r#""drafter_kind":"block""#), "{line}");
        line
    };
    let loaded = recorded_with(None);
    assert!(loaded.contains(r#""drafter_state":"loaded""#), "{loaded}");

    let for_the_target = bytes_beside_the_weights(&model_with_tokens(&[]));
    let left_out = recorded_with(Some(for_the_target));
    for part in [
        r#""drafter_state":"left_out""#,
        r#""drafter_reason":"no_room""#,
        r#""drafter_needs_bytes":"#,
        r#""drafter_free_bytes":0"#,
    ] {
        assert!(left_out.contains(part), "{part} in {left_out}");
    }
}

/// CVL-3: a drafter read in checked chunks answers as before, and one that
/// changed since it was verified stops the load and is recorded.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn a_drafter_that_changed_since_it_was_verified_is_refused_and_recorded() {
    use crate::errors::LoadModelError;

    for pair in PAIRS {
        let (model, alone) = ((pair.beside_drafter)().read_in_chunks(), (pair.alone)());
        let mut engine = Stepped::new(&model, 1);
        assert_eq!(report(&model).state, DrafterState::Loaded);
        assert_eq!(
            engine.answer("a question"),
            Stepped::new(&alone, 1).answer("a question")
        );

        let model = (pair.beside_drafter)().read_in_chunks();
        model.damage_drafter();
        let (commands, _queue) = std::sync::mpsc::channel();
        let refused = EngineThread::new(&model, &settings(1), commands, None)
            .err()
            .expect("the drafter is not what was verified");
        let refused = model.record.start_refusal_recorded(refused);
        assert!(
            matches!(
                &refused,
                InitWorkerError::DrafterRefused(refusal)
                    if matches!(**refusal, LoadModelError::DrafterChangedAfterVerification(_))
            ),
            "{refused}"
        );
        let log = model.security_log();
        let line = log
            .lines()
            .find(|line| line.contains("model_load_refused"))
            .expect("the refusal is in the security log");
        assert!(line.contains(anet_trust::DRAFTER_FILE_NAME), "{line}");
    }
}
