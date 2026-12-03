//! The widened multiply over repacked Q4_K weights (specs/0131, WWO-1 to
//! WWO-3): a step of many rows is multiplied against weights rounded to
//! signed bytes, and must agree with today's kernels within that rounding.

use super::expert_rows_tests::{
    expert_multiply, largest_difference_of, logits_in_one_step_and_token_by_token, most_likely,
    CpuBackend, NumberSource, RepackedExperts, EXPERTS, EXPERTS_USED, INPUT_WIDTH, OUTPUT_WIDTH,
    STEP_MEMORY_BYTES,
};
use llama_cpp_sys_2 as runtime;

const THREADS: i32 = 3;
/// The runtime's `fewest_input_rows`: a band is widened from this many rows.
const FEWEST_ROWS_WIDENED: i64 = 48;
/// Eight groups of eight, one group of four and two rows left over.
const ROWS_MANY: i64 = 70;
/// A widened weight is off by at most 0.625 of one step in 127 of its
/// block's largest value, about a quarter of a step on average, so a row of
/// the result moves by a fraction of a percent of its length. A row written
/// to the wrong place, or a wrong scale, moves it by its whole length.
const LARGEST_RELATIVE_DISTANCE_WIDENED: f32 = 0.02;
const LARGEST_RELATIVE_DISTANCE_EXACT: f32 = 1e-4;

fn relative_distance(one: &[f32], other: &[f32]) -> f32 {
    let distance: f32 = one.iter().zip(other).map(|(a, b)| (a - b) * (a - b)).sum();
    let length: f32 = one.iter().map(|a| a * a).sum();
    assert!(length > 0.0, "a row of the result is all zero");
    (distance / length).sqrt()
}

/// Rows of `INPUT_WIDTH` numbers against one repacked weight matrix.
fn dense_multiply(backend: &CpuBackend, weights: &RepackedExperts, input: &[f32]) -> Vec<f32> {
    let width = usize::try_from(INPUT_WIDTH).expect("a count");
    let rows = i64::try_from(input.len() / width).expect("a count");
    unsafe {
        let context = runtime::ggml_init(runtime::ggml_init_params {
            mem_size: STEP_MEMORY_BYTES,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: false,
        });
        assert!(!context.is_null());
        let input_tensor =
            runtime::ggml_new_tensor_2d(context, runtime::GGML_TYPE_F32, INPUT_WIDTH, rows);
        std::ptr::copy_nonoverlapping(input.as_ptr(), (*input_tensor).data.cast(), input.len());
        let output = runtime::ggml_mul_mat(context, weights.tensor, input_tensor);
        let graph = runtime::ggml_new_graph(context);
        runtime::ggml_build_forward_expand(graph, output);
        let status = runtime::ggml_backend_graph_compute(backend.0, graph);
        assert_eq!(status, runtime::GGML_STATUS_SUCCESS);
        let count = usize::try_from(OUTPUT_WIDTH * rows).expect("a count");
        let answer = std::slice::from_raw_parts((*output).data.cast::<f32>(), count).to_vec();
        runtime::ggml_free(context);
        answer
    }
}

fn repacked_q4_k(
    backend: &CpuBackend,
    matrices: i64,
    numbers: &mut NumberSource,
) -> Option<RepackedExperts> {
    backend.repack_buffer_type().and_then(|buffer_type| {
        RepackedExperts::of_type(buffer_type, runtime::GGML_TYPE_Q4_K, matrices, numbers)
    })
}

#[test]
fn many_rows_against_widened_weights_agree_with_rows_in_small_steps() {
    let backend = CpuBackend::with_threads(THREADS);
    let mut numbers = NumberSource(0x2545_F491_4F6C_DD1D);
    let Some(weights) = repacked_q4_k(&backend, 1, &mut numbers) else {
        println!("this build does not repack Q4_K");
        return;
    };
    let width = usize::try_from(INPUT_WIDTH).expect("a count");
    let out_width = usize::try_from(OUTPUT_WIDTH).expect("a count");
    let input = numbers.numbers(INPUT_WIDTH * ROWS_MANY);
    let together = dense_multiply(&backend, &weights, &input);

    let rows_in_a_small_step = usize::try_from(FEWEST_ROWS_WIDENED - 1).expect("a count");
    let mut in_small_steps = Vec::new();
    for rows in input.chunks(rows_in_a_small_step * width) {
        in_small_steps.extend(dense_multiply(&backend, &weights, rows));
    }

    let mut largest = 0.0f32;
    for (row, (widened, exact)) in together
        .chunks(out_width)
        .zip(in_small_steps.chunks(out_width))
        .enumerate()
    {
        let distance = relative_distance(exact, widened);
        assert!(
            distance <= LARGEST_RELATIVE_DISTANCE_WIDENED,
            "row {row} is {distance} of its length away"
        );
        largest = largest.max(distance);
    }
    println!("dense: the farthest of {ROWS_MANY} rows is {largest} of its length away");
}

/// Expert 0 receives every token (72 rows in eights and three left over),
/// experts 1 and 2 about half each (eights, one four and a row or two left
/// over) and expert 3 five rows, too few to widen.
fn routed_to_many() -> Vec<i32> {
    (0..ROWS_MANY)
        .flat_map(|token| {
            let second = match token {
                65.. => 3,
                _ if token % 2 == 0 => 1,
                _ => 2,
            };
            [0, second]
        })
        .collect()
}

#[test]
fn many_expert_rows_against_widened_weights_agree_with_rows_alone() {
    let backend = CpuBackend::with_threads(THREADS);
    let mut numbers = NumberSource(0x9E37_79B9_7F4A_7C15);
    let Some(experts) = repacked_q4_k(&backend, EXPERTS, &mut numbers) else {
        println!("this build does not repack Q4_K");
        return;
    };
    let routed = routed_to_many();
    let width = usize::try_from(INPUT_WIDTH).expect("a count");
    let out_width = usize::try_from(OUTPUT_WIDTH).expect("a count");
    let slots = usize::try_from(EXPERTS_USED).expect("a count");
    let input = numbers.numbers(INPUT_WIDTH * ROWS_MANY);
    let together = expert_multiply(&backend, &experts, &input, 1, &routed);

    let mut largest_widened = 0.0f32;
    for token in 0..usize::try_from(ROWS_MANY).expect("a count") {
        let alone = expert_multiply(
            &backend,
            &experts,
            &input[token * width..(token + 1) * width],
            1,
            &routed[token * slots..(token + 1) * slots],
        );
        for slot in 0..slots {
            let at = (token * slots + slot) * out_width;
            let distance = relative_distance(
                &alone[slot * out_width..(slot + 1) * out_width],
                &together[at..at + out_width],
            );
            let too_few_to_widen = routed[token * slots + slot] == 3;
            let allowed = if too_few_to_widen {
                LARGEST_RELATIVE_DISTANCE_EXACT
            } else {
                LARGEST_RELATIVE_DISTANCE_WIDENED
            };
            assert!(
                distance <= allowed,
                "token {token}, slot {slot} is {distance} of its length away"
            );
            if !too_few_to_widen {
                largest_widened = largest_widened.max(distance);
            }
        }
    }
    println!("experts: the farthest widened row is {largest_widened} of its length away");
}

/// Measured on the dense test model on macOS arm64 (specs/0131, WWO-5); the
/// figures are in the spec's evidence. A row written to the wrong place gives
/// another most likely token and a difference many times larger.
const LARGEST_LOGIT_DIFFERENCE: f32 = 2.5;

/// WWO-5: the one-step reading multiplies its 192 rows against widened
/// weights, the other reading multiplies one row at a time with the Q4_K
/// kernel.
#[test]
fn a_dense_model_reads_a_prompt_in_one_step_as_it_does_token_by_token() {
    let model = crate::test_utils::load_test_model();
    let (together, alone) = logits_in_one_step_and_token_by_token(&model);
    let largest_difference = largest_difference_of(&together, &alone);
    println!(
        "dense model: largest logit difference between the two readings: {largest_difference}"
    );
    assert_eq!(most_likely(&together), most_likely(&alone));
    assert!(
        largest_difference <= LARGEST_LOGIT_DIFFERENCE,
        "the readings differ by {largest_difference}"
    );
}
