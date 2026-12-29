use super::*;
use crate::infill::holds_infill_marks;
use crate::measure::WeightsPlace;
use crate::small_models::{header_with, headers, CONTROL_TOKEN};

const ON_THE_PROCESSOR: WeightsPlace = WeightsPlace::Cpu { repack: true };

fn chat(tokens: u32, sequences: u32, draft_tokens: u32) -> ServingContext {
    ServingContext {
        tokens,
        context_use: ContextUse::Chat {
            sequences: NonZeroU32::new(sequences).expect("a sequence"),
            precision: CachePrecision::Full,
            draft_tokens,
        },
    }
}

/// POL-6: a pooled model never gets a context beyond its own, and its
/// micro-batch is the whole context.
#[test]
fn a_pooled_context_is_at_most_the_models_own() {
    let shape = ModelShape::of(&headers().dense, ON_THE_PROCESSOR).unwrap();
    let pooled = |tokens| ServingContext {
        tokens,
        context_use: ContextUse::Embedding,
    };
    let own = plan_serving_context(&shape, pooled(u32::MAX)).unwrap();
    assert_eq!(own.tokens, shape.context_length);
    assert_eq!(own.micro_batch, own.tokens);
    assert_eq!(
        own,
        plan_serving_context(&shape, pooled(shape.context_length)).unwrap()
    );
}

/// specs/0172, FIM-30: a model that holds infill marks has one sequence
/// more, which its sliding-window layers hold cells for.
#[test]
fn a_model_with_infill_marks_is_planned_with_one_sequence_more() {
    let marks = [
        ("<|fim_prefix|>", CONTROL_TOKEN),
        ("<|fim_suffix|>", CONTROL_TOKEN),
        ("<|fim_middle|>", CONTROL_TOKEN),
    ];
    let marked = header_with(&marks, Vec::new());
    assert!(holds_infill_marks(&marked));
    let marked = ModelShape::of(&marked, ON_THE_PROCESSOR).unwrap();
    assert_eq!(chat(4_096, 2, 0).layout(&marked).sequences.get(), 3);
    let plain = ModelShape::of(&headers().dense, ON_THE_PROCESSOR).unwrap();
    assert_eq!(chat(4_096, 2, 0).layout(&plain).sequences.get(), 2);
}

/// specs/0146, BDS-1: only a model whose state is restored exactly keeps
/// states to take drafts back, and every model has room to check them.
#[test]
fn drafts_take_rows_and_where_they_can_be_restored_states() {
    let headers = headers();
    let dense = ModelShape::of(&headers.dense, ON_THE_PROCESSOR).unwrap();
    let hybrid = ModelShape::of(&headers.hybrid, ON_THE_PROCESSOR).unwrap();
    let layout = chat(4_096, 2, 8).layout(&dense);
    assert_eq!((layout.output_rows, layout.rollback_tokens), (18, 0));
    let layout = chat(4_096, 2, 8).layout(&hybrid);
    assert_eq!((layout.output_rows, layout.rollback_tokens), (18, 8));
    let states = |draft_tokens| {
        plan_serving_context(&hybrid, chat(4_096, 2, draft_tokens))
            .unwrap()
            .memory
            .recurrent
    };
    assert_eq!(states(8), 9 * states(0));
}
