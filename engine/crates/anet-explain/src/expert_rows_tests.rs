//! The expert multiply over repacked weights (specs/0130, EXG-3 to EXG-6):
//! rows routed to one expert are multiplied four at a time, and every row
//! must come out as it does when it is multiplied alone.

use crate::memory::RepackCpu;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::test_utils;
use anet_gguf::TensorType;
use anet_lm_sys as runtime;
use std::ffi::{c_void, CStr};
use std::num::NonZeroU32;

pub(super) const INPUT_WIDTH: i64 = 512;
pub(super) const OUTPUT_WIDTH: i64 = 64;
pub(super) const EXPERTS: i64 = 5;
pub(super) const EXPERTS_USED: i64 = 2;
const TOKENS: i64 = 23;
/// Three bands of weight rows of unequal size, which the multiply aligns to
/// its kernel's column count.
const THREADS: i32 = 3;
const LARGEST_RELATIVE_DIFFERENCE: f32 = 1e-4;
const REPACK_BUFFER_TYPE_NAME: &str = "CPU_REPACK";
pub(super) const STEP_MEMORY_BYTES: usize = 16 << 20;

pub(super) const WEIGHT_TYPES: [(runtime::anet_type, TensorType); 8] = [
    (runtime::ANET_TYPE_Q4_0, TensorType::Q4_0),
    (runtime::ANET_TYPE_Q8_0, TensorType::Q8_0),
    (runtime::ANET_TYPE_Q2_K, TensorType::Q2K),
    (runtime::ANET_TYPE_Q4_K, TensorType::Q4K),
    (runtime::ANET_TYPE_Q5_K, TensorType::Q5K),
    (runtime::ANET_TYPE_Q6_K, TensorType::Q6K),
    (runtime::ANET_TYPE_IQ4_NL, TensorType::Iq4Nl),
    (runtime::ANET_TYPE_MXFP4, TensorType::Mxfp4),
];

/// A fixed sequence of numbers between -1 and 1, so a failure repeats.
pub(super) struct NumberSource(pub(super) u64);

impl NumberSource {
    fn next_number(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let unit = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
        unit * 2.0 - 1.0
    }

    pub(super) fn numbers(&mut self, count: i64) -> Vec<f32> {
        (0..count).map(|_| self.next_number()).collect()
    }
}

/// The two experts of each token. Expert 0 receives 13 rows (three groups
/// and one row left over), expert 1 receives 10 (two groups and two left
/// over), expert 2 receives 3 (no group), expert 3 none and expert 4
/// receives 20 (five groups).
fn routed_experts() -> Vec<i32> {
    (0..TOKENS)
        .flat_map(|token| {
            let first = if token < 13 { 0 } else { 1 };
            let second = if token < 3 { 2 } else { 4 };
            [first, second]
        })
        .collect()
}

pub(super) struct CpuBackend(pub(super) runtime::anet_backend_t);

impl CpuBackend {
    pub(super) fn with_threads(threads: i32) -> CpuBackend {
        let backend = unsafe { runtime::anet_backend_cpu_init() };
        assert!(!backend.is_null(), "the CPU backend starts");
        unsafe { runtime::anet_backend_cpu_set_n_threads(backend, threads) };
        CpuBackend(backend)
    }

    /// The buffer type whose tensors the CPU backend repacks, where this
    /// build has one.
    pub(super) fn repack_buffer_type(&self) -> Option<runtime::anet_backend_buffer_type_t> {
        unsafe {
            let device = runtime::anet_backend_get_device(self.0);
            let registry = runtime::anet_backend_dev_backend_reg(device);
            let address = runtime::anet_backend_reg_get_proc_address(
                registry,
                c"anet_backend_dev_get_extra_bufts".as_ptr(),
            );
            if address.is_null() {
                return None;
            }
            let extra_buffer_types: runtime::anet_backend_dev_get_extra_bufts_t =
                std::mem::transmute::<*mut c_void, runtime::anet_backend_dev_get_extra_bufts_t>(
                    address,
                );
            let mut entry = extra_buffer_types.expect("a function address")(device);
            while !entry.is_null() && !(*entry).is_null() {
                let name = CStr::from_ptr(runtime::anet_backend_buft_name(*entry));
                if name.to_bytes() == REPACK_BUFFER_TYPE_NAME.as_bytes() {
                    return Some(*entry);
                }
                entry = entry.add(1);
            }
            None
        }
    }
}

impl Drop for CpuBackend {
    fn drop(&mut self) {
        unsafe { runtime::anet_backend_free(self.0) };
    }
}

/// Random weights of every expert, quantized and handed to the repack
/// buffer, which repacks them as a model load does.
pub(super) struct RepackedExperts {
    context: *mut runtime::anet_context,
    buffer: runtime::anet_backend_buffer_t,
    pub(super) tensor: *mut runtime::anet_tensor,
    pub(super) quantized_before_repack: Vec<u8>,
}

impl RepackedExperts {
    /// None where this build has no kernel for `weight_type`.
    pub(super) fn of_type(
        repack_buffer_type: runtime::anet_backend_buffer_type_t,
        weight_type: runtime::anet_type,
        experts_held: i64,
        numbers: &mut NumberSource,
    ) -> Option<RepackedExperts> {
        unsafe {
            let context = runtime::anet_init(runtime::anet_init_params {
                mem_size: runtime::anet_tensor_overhead() * 2,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            });
            assert!(!context.is_null());
            let tensor = runtime::anet_new_tensor_3d(
                context,
                weight_type,
                INPUT_WIDTH,
                OUTPUT_WIDTH,
                experts_held,
            );
            let buffer =
                runtime::anet_backend_alloc_ctx_tensors_from_buft(context, repack_buffer_type);
            assert!(!buffer.is_null());
            let mut experts = RepackedExperts {
                context,
                buffer,
                tensor,
                quantized_before_repack: vec![0u8; runtime::anet_nbytes(tensor)],
            };
            if (*tensor).extra.is_null() {
                return None;
            }

            let rows = OUTPUT_WIDTH * experts_held;
            let plain = numbers.numbers(INPUT_WIDTH * rows);
            let written = runtime::anet_quantize_chunk(
                weight_type,
                plain.as_ptr(),
                experts.quantized_before_repack.as_mut_ptr().cast(),
                0,
                rows,
                INPUT_WIDTH,
                std::ptr::null(),
            );
            assert_eq!(written, experts.quantized_before_repack.len());
            runtime::anet_backend_tensor_set(
                tensor,
                experts.quantized_before_repack.as_ptr().cast(),
                0,
                experts.quantized_before_repack.len(),
            );
            Some(experts)
        }
    }
}

impl Drop for RepackedExperts {
    fn drop(&mut self) {
        unsafe {
            runtime::anet_backend_buffer_free(self.buffer);
            runtime::anet_free(self.context);
        }
    }
}

/// One step of the expert multiply: `input` holds `rows_per_token` rows for
/// each token and `routed` the experts of each token. The answer holds one
/// row of `OUTPUT_WIDTH` numbers for each expert slot of each token.
pub(super) fn expert_multiply(
    backend: &CpuBackend,
    experts: &RepackedExperts,
    input: &[f32],
    rows_per_token: i64,
    routed: &[i32],
) -> Vec<f32> {
    let tokens = i64::try_from(routed.len()).expect("a count") / EXPERTS_USED;
    unsafe {
        let context = runtime::anet_init(runtime::anet_init_params {
            mem_size: STEP_MEMORY_BYTES,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: false,
        });
        assert!(!context.is_null());
        let input_tensor = runtime::anet_new_tensor_3d(
            context,
            runtime::ANET_TYPE_F32,
            INPUT_WIDTH,
            rows_per_token,
            tokens,
        );
        std::ptr::copy_nonoverlapping(input.as_ptr(), (*input_tensor).data.cast(), input.len());
        let routed_tensor =
            runtime::anet_new_tensor_2d(context, runtime::ANET_TYPE_I32, EXPERTS_USED, tokens);
        std::ptr::copy_nonoverlapping(routed.as_ptr(), (*routed_tensor).data.cast(), routed.len());

        let output = runtime::anet_mul_mat_id(context, experts.tensor, input_tensor, routed_tensor);
        let graph = runtime::anet_new_graph(context);
        runtime::anet_build_forward_expand(graph, output);
        let status = runtime::anet_backend_graph_compute(backend.0, graph);
        assert_eq!(status, runtime::ANET_STATUS_SUCCESS);

        let count = usize::try_from(OUTPUT_WIDTH * EXPERTS_USED * tokens).expect("a count");
        let answer = std::slice::from_raw_parts((*output).data.cast::<f32>(), count).to_vec();
        runtime::anet_free(context);
        answer
    }
}

/// EXG-4 for one weight type and one input shape: every row of a routed
/// step against the same row of a step that holds its token alone.
fn rows_in_a_routed_step_equal_rows_alone(
    backend: &CpuBackend,
    experts: &RepackedExperts,
    rows_per_token: i64,
    numbers: &mut NumberSource,
) {
    let routed = routed_experts();
    let input = numbers.numbers(INPUT_WIDTH * rows_per_token * TOKENS);
    let together = expert_multiply(backend, experts, &input, rows_per_token, &routed);

    let input_of_token = usize::try_from(INPUT_WIDTH * rows_per_token).expect("a count");
    let output_of_token = usize::try_from(OUTPUT_WIDTH * EXPERTS_USED).expect("a count");
    let row = usize::try_from(OUTPUT_WIDTH).expect("a count");
    let slots = usize::try_from(EXPERTS_USED).expect("a count");
    for token in 0..usize::try_from(TOKENS).expect("a count") {
        let alone = expert_multiply(
            backend,
            experts,
            &input[token * input_of_token..(token + 1) * input_of_token],
            rows_per_token,
            &routed[token * slots..(token + 1) * slots],
        );
        let in_the_step = &together[token * output_of_token..(token + 1) * output_of_token];
        for slot in 0..slots {
            let alone_row = &alone[slot * row..(slot + 1) * row];
            let step_row = &in_the_step[slot * row..(slot + 1) * row];
            let largest_value = alone_row.iter().fold(0.0f32, |most, v| most.max(v.abs()));
            assert!(
                largest_value > 0.0,
                "token {token}, slot {slot} is all zero"
            );
            let largest_difference = alone_row
                .iter()
                .zip(step_row)
                .map(|(one, other)| (one - other).abs())
                .fold(0.0f32, f32::max);
            assert!(
                largest_difference <= LARGEST_RELATIVE_DIFFERENCE * largest_value,
                "token {token}, slot {slot}: the row differs by {largest_difference} \
                 where its largest value is {largest_value}"
            );
        }
    }
}

#[test]
fn grouped_expert_rows_equal_rows_multiplied_alone() {
    let backend = CpuBackend::with_threads(THREADS);
    let build = RepackCpu::of_build();
    let rows = u64::try_from(OUTPUT_WIDTH).expect("a count");
    let mut numbers = NumberSource(0x9E37_79B9_7F4A_7C15);
    let mut types_checked = 0;

    for (weight_type, estimator_type) in WEIGHT_TYPES {
        let name = unsafe { CStr::from_ptr(runtime::anet_type_name(weight_type)) }
            .to_string_lossy()
            .into_owned();
        let experts = backend.repack_buffer_type().and_then(|buffer_type| {
            RepackedExperts::of_type(buffer_type, weight_type, EXPERTS, &mut numbers)
        });
        assert_eq!(
            experts.is_some(),
            build.repacks(estimator_type, rows),
            "{name}: the estimator and the runtime disagree on whether this build repacks it"
        );
        let Some(experts) = experts else {
            println!("{name}: this build has no kernel for it");
            continue;
        };
        // One input row serving every expert slot, as the first expert
        // layer of a block gets it, and one row for each slot, as the
        // second does.
        rows_in_a_routed_step_equal_rows_alone(&backend, &experts, 1, &mut numbers);
        rows_in_a_routed_step_equal_rows_alone(&backend, &experts, EXPERTS_USED, &mut numbers);
        println!("{name}: every row of the routed step equals the row alone");
        types_checked += 1;
    }
    println!("{types_checked} repacked weight types checked");
}

const PROMPT: &str = "The pump house keeps three pumps. Pump one runs by day, pump two runs by \
    night and pump three stands by for either. A pump that runs hot is stopped and the standby \
    takes its place until the fitter has looked at it. ";
const PROMPT_TOKENS: usize = 192;
/// The two readings differ without any fault: a step of several rows and a
/// step of one row sum in different orders, and where that moves a token to
/// another expert the scores move with it. How far depends on the model, so
/// the scores have no limit. After this prompt the next token is nearly
/// certain, and its chance moves by less than 0.001 without a fault and by
/// 0.068 or more with the rows of every group swapped. A fault in a single
/// expert is too small to show here; the rows compared above show it
/// (specs/0130, EXG-6).
const MOST_CHANCE_MOVED: f64 = 0.01;

pub(super) fn most_likely(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|one, other| one.1.total_cmp(other.1))
        .map(|(token, _)| token)
        .expect("logits")
}

/// EXG-6: the expert layers see groups of four in the one-step reading and
/// single rows in the other. Like the expert loads of specs/0126 it runs
/// only where `ANET_TEST_EXPERT_MODEL` names a model, in a pass of its own:
/// loading a fifth model beside the suite's four slows the suite's
/// wall-clock tests.
#[test]
fn an_expert_model_reads_a_prompt_in_one_step_as_it_does_token_by_token() {
    if std::env::var_os("ANET_TEST_EXPERT_MODEL").is_none() {
        return;
    }
    let _one_at_a_time = crate::test_utils::EXPERT_MODEL_TESTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let model = test_utils::load_test_expert_model();
    let (together, alone) = logits_in_one_step_and_token_by_token(&model);

    let chance_moved = chance_moved_between(&together, &alone);
    println!(
        "largest logit difference between the two readings: {}, chance moved: {chance_moved}",
        largest_difference_of(&together, &alone)
    );
    assert_eq!(most_likely(&together), most_likely(&alone));
    assert!(
        chance_moved <= MOST_CHANCE_MOVED,
        "{chance_moved} of the chance lies on other tokens"
    );
}

/// The share of the next token's chance that lies on other tokens in one
/// reading than in the other, from 0 to 1.
fn chance_moved_between(one: &[f32], other: &[f32]) -> f64 {
    let moved: f64 = chances(one)
        .iter()
        .zip(chances(other))
        .map(|(one, other)| (one - other).abs())
        .sum();
    moved / 2.0
}

fn chances(logits: &[f32]) -> Vec<f64> {
    let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|logit| f64::from(logit - largest).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|weight| weight / sum).collect()
}

pub(super) fn largest_difference_of(one: &[f32], other: &[f32]) -> f32 {
    one.iter()
        .zip(other)
        .map(|(one, other)| (one - other).abs())
        .fold(0.0f32, f32::max)
}

/// The logits after a prompt of `PROMPT_TOKENS` tokens, read in one step and
/// read one token at a time.
pub(super) fn logits_in_one_step_and_token_by_token(
    model: &crate::llm::Model,
) -> (Vec<f32>, Vec<f32>) {
    let context_of =
        || SharedStepContext::new(model, 1024, NonZeroU32::MIN).expect("the context is made");
    let tokens = context_of()
        .tokens_of_text(&PROMPT.repeat(8))
        .expect("the text is tokenized");
    assert!(tokens.len() >= PROMPT_TOKENS, "{} tokens", tokens.len());
    let tokens = &tokens[..PROMPT_TOKENS];

    let mut in_one_step = context_of();
    let rows = in_one_step
        .run_step(&[StepEntry {
            sequence: 0,
            first_position: 0,
            tokens,
            logits: LogitsWanted::AfterLastToken,
        }])
        .expect("the prompt is read");
    let together = in_one_step.logits(rows[0][0]).to_vec();
    drop(in_one_step);

    let mut token_by_token = context_of();
    let mut alone = Vec::new();
    for (position, token) in tokens.iter().enumerate() {
        let last = position + 1 == tokens.len();
        let rows = token_by_token
            .run_step(&[StepEntry {
                sequence: 0,
                first_position: u32::try_from(position).expect("a position"),
                tokens: std::slice::from_ref(token),
                logits: if last {
                    LogitsWanted::AfterLastToken
                } else {
                    LogitsWanted::None
                },
            }])
            .expect("the token is read");
        if last {
            alone = token_by_token.logits(rows[0][0]).to_vec();
        }
    }

    (together, alone)
}
