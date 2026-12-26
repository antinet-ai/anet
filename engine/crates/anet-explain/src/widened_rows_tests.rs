//! The widened multiply over repacked Q4_K weights (specs/0131, WWO-1 to
//! WWO-3): a step of many rows is multiplied against weights rounded to
//! signed bytes, and must agree with today's kernels within that rounding.

use super::expert_rows_tests::{
    expert_multiply, largest_difference_of, logits_in_one_step_and_token_by_token, most_likely,
    CpuBackend, NumberSource, RepackedExperts, EXPERTS, EXPERTS_USED, INPUT_WIDTH, OUTPUT_WIDTH,
    STEP_MEMORY_BYTES, WEIGHT_TYPES,
};
use anet_lm_sys as runtime;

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
        let context = runtime::anet_init(runtime::anet_init_params {
            mem_size: STEP_MEMORY_BYTES,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: false,
        });
        assert!(!context.is_null());
        let input_tensor =
            runtime::anet_new_tensor_2d(context, runtime::ANET_TYPE_F32, INPUT_WIDTH, rows);
        std::ptr::copy_nonoverlapping(input.as_ptr(), (*input_tensor).data.cast(), input.len());
        let output = runtime::anet_mul_mat(context, weights.tensor, input_tensor);
        let graph = runtime::anet_new_graph(context);
        runtime::anet_build_forward_expand(graph, output);
        let status = runtime::anet_backend_graph_compute(backend.0, graph);
        assert_eq!(status, runtime::ANET_STATUS_SUCCESS);
        let count = usize::try_from(OUTPUT_WIDTH * rows).expect("a count");
        let answer = std::slice::from_raw_parts((*output).data.cast::<f32>(), count).to_vec();
        runtime::anet_free(context);
        answer
    }
}

fn repacked_q4_k(
    backend: &CpuBackend,
    matrices: i64,
    numbers: &mut NumberSource,
) -> Option<RepackedExperts> {
    backend.repack_buffer_type().and_then(|buffer_type| {
        RepackedExperts::of_type(buffer_type, runtime::ANET_TYPE_Q4_K, matrices, numbers)
    })
}

/// Four rows of a dense multiply go through one kernel and the rows left
/// over through another, in a chunk for each thread. Every row must be the
/// one computed alone, or a step of several tokens reads its text wrong
/// (specs/0174, DRM-62).
#[test]
fn dense_rows_side_by_side_equal_rows_multiplied_alone() {
    let backend = CpuBackend::with_threads(THREADS);
    let mut numbers = NumberSource(0x5851_F42D_4C95_7F2D);
    let width = usize::try_from(INPUT_WIDTH).expect("a count");
    let out_width = usize::try_from(OUTPUT_WIDTH).expect("a count");
    let Some(buffer_type) = backend.repack_buffer_type() else {
        println!("this build packs no weights");
        return;
    };
    let mut types_checked = 0;
    for (weight_type, estimator_type) in WEIGHT_TYPES {
        let weights = RepackedExperts::of_type(buffer_type, weight_type, 1, &mut numbers);
        let Some(weights) = weights else {
            println!("{estimator_type:?}: this build has no kernel for it");
            continue;
        };
        for rows in [2, 3, 4, 5, 7, 8, 13] {
            let input = numbers.numbers(INPUT_WIDTH * rows);
            let together = dense_multiply(&backend, &weights, &input);
            let mut largest = 0.0f32;
            for (row, (input, side_by_side)) in input
                .chunks(width)
                .zip(together.chunks(out_width))
                .enumerate()
            {
                let alone = dense_multiply(&backend, &weights, input);
                let distance = relative_distance(&alone, side_by_side);
                assert!(
                    distance <= LARGEST_RELATIVE_DISTANCE_EXACT,
                    "{estimator_type:?}, row {row} of {rows} is {distance} of its length away"
                );
                largest = largest.max(distance);
            }
            println!("{estimator_type:?}, {rows} rows: at most {largest:e} of its length away");
        }
        types_checked += 1;
    }
    println!("{types_checked} packed weight types checked");
    assert!(types_checked > 0, "no weight type was packed");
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

/// The runtime's `block_q4_K`: two 16-bit scales, twelve bytes of packed 6-bit
/// sub-block scales and minimums, and 128 bytes of 4-bit values.
const Q4_K_BLOCK_BYTES: usize = 144;
const VALUES_IN_BLOCK: usize = 256;
const VALUES_IN_SUB_BLOCK: usize = 32;
/// WWO-1: a widened weight is off by at most this many steps of 127 of its
/// row and block's largest magnitude.
const LARGEST_STEPS_OFF: f32 = 0.7;

/// One row of one Q4_K block, read as the runtime's dequantization reads it.
struct Q4kRowOfBlock {
    values: [f32; VALUES_IN_BLOCK],
    /// The largest of the magnitudes each sub-block can hold, its lowest
    /// value and its lowest plus fifteen steps, which is what the widening
    /// divides into 127 steps (specs/0131, Design).
    largest_magnitude: f32,
}

fn sub_block_scale_and_minimum(packed: &[u8], sub_block: usize) -> (u8, u8) {
    if sub_block < 4 {
        (packed[sub_block] & 63, packed[sub_block + 4] & 63)
    } else {
        (
            (packed[sub_block + 4] & 0x0f) | ((packed[sub_block - 4] >> 6) << 4),
            (packed[sub_block + 4] >> 4) | ((packed[sub_block] >> 6) << 4),
        )
    }
}

fn read_q4_k_block(block: &[u8]) -> Q4kRowOfBlock {
    let half = |at: usize| unsafe {
        runtime::anet_fp16_to_fp32(u16::from_le_bytes([block[at], block[at + 1]]))
    };
    let d = half(0);
    let dmin = half(2);
    let packed_scales = &block[4..16];
    let four_bit_values = &block[16..Q4_K_BLOCK_BYTES];

    let mut row = Q4kRowOfBlock {
        values: [0.0; VALUES_IN_BLOCK],
        largest_magnitude: 0.0,
    };
    for sub_block in 0..VALUES_IN_BLOCK / VALUES_IN_SUB_BLOCK {
        let (scale, minimum) = sub_block_scale_and_minimum(packed_scales, sub_block);
        let step = d * f32::from(scale);
        let lowest = -dmin * f32::from(minimum);
        row.largest_magnitude = row
            .largest_magnitude
            .max(lowest.abs())
            .max((lowest + 15.0 * step).abs());
        // A pair of sub-blocks shares 32 bytes: the first takes the low four
        // bits of each, the second the high four.
        let bytes_of_pair =
            &four_bit_values[(sub_block / 2) * VALUES_IN_SUB_BLOCK..][..VALUES_IN_SUB_BLOCK];
        for (index, byte) in bytes_of_pair.iter().enumerate() {
            let four_bit = if sub_block % 2 == 0 {
                byte & 0x0f
            } else {
                byte >> 4
            };
            row.values[sub_block * VALUES_IN_SUB_BLOCK + index] =
                step * f32::from(four_bit) + lowest;
        }
    }
    row
}

/// WWO-1 and WWO-2 for each weight on its own: input row `j` holds 1 at
/// column `j` and 0 elsewhere, so its result is column `j` of every weight
/// row. All 512 rows in one step are multiplied against widened weights, and
/// the same rows in steps too small to widen give the Q4_K kernel's values.
#[test]
fn each_widened_weight_is_within_its_step_of_the_weight() {
    let backend = CpuBackend::with_threads(THREADS);
    let mut numbers = NumberSource(0xD1B5_4A32_D192_ED03);
    let Some(weights) = repacked_q4_k(&backend, 1, &mut numbers) else {
        println!("this build does not repack Q4_K");
        return;
    };
    let width = usize::try_from(INPUT_WIDTH).expect("a count");
    let out_width = usize::try_from(OUTPUT_WIDTH).expect("a count");
    let mut single_columns = vec![0.0f32; width * width];
    for column in 0..width {
        single_columns[column * width + column] = 1.0;
    }
    let widened = dense_multiply(&backend, &weights, &single_columns);
    let rows_in_a_small_step = usize::try_from(FEWEST_ROWS_WIDENED - 1).expect("a count");
    let mut exact = Vec::new();
    for rows in single_columns.chunks(rows_in_a_small_step * width) {
        exact.extend(dense_multiply(&backend, &weights, rows));
    }

    let blocks_in_row = width / VALUES_IN_BLOCK;
    assert_eq!(
        weights.quantized_before_repack.len(),
        out_width * blocks_in_row * Q4_K_BLOCK_BYTES
    );
    let mut largest_steps_off = 0.0f32;
    for (weight_row, row_bytes) in weights
        .quantized_before_repack
        .chunks(blocks_in_row * Q4_K_BLOCK_BYTES)
        .enumerate()
    {
        for (block_index, block) in row_bytes.chunks(Q4_K_BLOCK_BYTES).enumerate() {
            let read = read_q4_k_block(block);
            assert!(
                read.largest_magnitude > 0.0,
                "a block of random weights is all zero"
            );
            let one_step = read.largest_magnitude / 127.0;
            for (index, value) in read.values.iter().enumerate() {
                let column = block_index * VALUES_IN_BLOCK + index;
                let at = column * out_width + weight_row;
                assert!(
                    (exact[at] - value).abs() <= 1e-5 * read.largest_magnitude,
                    "row {weight_row}, column {column}: the Q4_K kernel gives {}, the weight is {value}",
                    exact[at]
                );
                let steps_off = (widened[at] - value).abs() / one_step;
                assert!(
                    steps_off <= LARGEST_STEPS_OFF,
                    "row {weight_row}, column {column}: widened {} against {value}, {steps_off} steps off",
                    widened[at]
                );
                largest_steps_off = largest_steps_off.max(steps_off);
            }
        }
    }
    println!(
        "each weight: the farthest of {} widened weights is {largest_steps_off} of a step off",
        out_width * width
    );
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
