//! What the number of tokens in a step does to the scores of a real model,
//! and what it does not: whose tokens they are makes no difference
//! (specs/0192, FAM-9; specs/0174, D-33). The figures of each machine stand
//! in the log.

use std::collections::HashMap;
use std::ffi::{c_void, CStr};

use super::*;

const OWN_TEXT: &str = "The harbour at the edge of the town had been quiet for most of the winter, and the boats that were left on the stones had begun to lose their paint. In March the council met to decide whether the old pier should be repaired or taken down. Two engineers had measured the timbers and found that about a third of them were sound, while the rest had been eaten from the inside.";
const NEIGHBOURS: [&str; 2] = [
    "A list of spare parts: twelve bearings of type 6204, four seals, two litres of oil, one belt of 1,250 millimetres and forty bolts M8. The bearings are in the second drawer, the seals lie beside them, and the oil stands on the floor behind the door. Order the belt before Friday, because the shop closes for two weeks and nobody answers the telephone there in summer.",
    "def total(rows): return sum(row.price * row.count for row in rows if row.count > 0) # the discount of 3.5 percent is taken later, in the invoice, and never here; see the note of 14 May about rounding to whole cents before the tax is added, which two customers had asked about twice and which the old program did the other way round for more than nine years.",
];
/// Read at once before the steps that are compared.
const OPENING: usize = 8;
const COMPARED: usize = 56;
/// The last digit of a number in single precision.
const LAST_DIGIT: f32 = 1.2e-7;
/// The most a multiplication may differ in the first place where two
/// readings part, as a share of the length of its result: two kernels that
/// add the same products up in another order.
const MOST_OF_A_KERNEL: f64 = 1e-5;
const TRACED: usize = 4;

fn first_tokens(model: &Model, text: &str) -> Vec<i32> {
    let mut tokens = tokens_of(model, text);
    assert!(tokens.len() >= OPENING + COMPARED, "{}", tokens.len());
    tokens.truncate(OPENING + COMPARED);
    tokens
}

/// The scores after each compared token of `own`, which are read `width` at
/// a time, and each step together with as many of `neighbour`.
fn scores(model: &Model, own: &[i32], neighbour: Option<&[i32]>, width: usize) -> Vec<Vec<f32>> {
    let sequences = NonZeroU32::new(2).expect("two");
    let mut context =
        SharedStepContext::new(model, CONTEXT_CELLS, sequences).expect("the context is made");
    let entry = |sequence, first_position: usize, tokens| StepEntry {
        sequence,
        first_position: first_position as u32,
        tokens,
        logits: LogitsWanted::AfterEveryToken,
    };
    for (sequence, text) in std::iter::once(own).chain(neighbour).enumerate() {
        context
            .run_step(&[entry(sequence as u32, 0, &text[..OPENING])])
            .expect("an opening is read");
    }
    let mut scores = Vec::new();
    for first in (OPENING..own.len()).step_by(width) {
        let tokens = first..own.len().min(first + width);
        let step: Vec<StepEntry<'_>> = std::iter::once(own)
            .chain(neighbour)
            .enumerate()
            .map(|(sequence, text)| entry(sequence as u32, first, &text[tokens.clone()]))
            .collect();
        let rows = context.run_step(&step).expect("a step is read");
        scores.extend(rows[0].iter().map(|row| context.logits(*row).to_vec()));
    }
    scores
}

fn spread(differences: &[f32]) -> String {
    let [middle, most, largest] = [0.5, 0.9, 1.0].map(|share| percentile(differences, share));
    format!("{middle:.3e}, {most:.3e}, {largest:.3e}")
}

/// A request beside another is computed in steps of several tokens, and that
/// may round its scores as any step of several tokens does. What the other
/// one says changes nothing, to the last bit.
#[test]
fn what_a_neighbour_says_changes_no_score() {
    for variable in MODELS {
        let Some(path) = std::env::var_os(variable) else {
            continue;
        };
        for repack in [false, true] {
            let device = ComputeDevice::Cpu { repack };
            let model = test_utils::load_model_on(device, std::path::Path::new(&path), variable);
            let own = first_tokens(&model, OWN_TEXT);
            let [parts, program] = NEIGHBOURS.map(|text| first_tokens(&model, text));
            let alone = scores(&model, &own, None, 1);
            let beside = scores(&model, &own, Some(&parts), 1);
            let beside_another = scores(&model, &own, Some(&program), 1);
            let two_at_a_time = scores(&model, &own, None, 2);
            let four_at_a_time = scores(&model, &own, None, 4);
            report(&format!(
                "{variable}, rearranged {repack}, the middle, the 90th percentile and the largest of {COMPARED} places: beside a neighbour [{}], beside one neighbour and another [{}], two tokens of its own [{}], four [{}], a neighbour against two of its own [{}]",
                spread(&apart(&alone, &beside)),
                spread(&apart(&beside, &beside_another)),
                spread(&apart(&alone, &two_at_a_time)),
                spread(&apart(&alone, &four_at_a_time)),
                spread(&apart(&beside, &two_at_a_time)),
            ));
            assert_eq!(
                percentile(&apart(&beside, &beside_another), 1.0),
                0.0,
                "{variable}, rearranged {repack}: a neighbour's words reach the scores"
            );
        }
    }
}

/// A result of the graph, one part for each token of the step.
struct Node {
    name: String,
    occurrence: u32,
    operation: String,
    /// Its name and type where the result is a multiplication by a weight.
    weight: Option<(String, String)>,
    of_tokens: Vec<Vec<f32>>,
}

struct Trace {
    width: usize,
    /// Moves every number of the first layer's result by this share of it,
    /// up and down by turns.
    moved_by: f32,
    /// How often a name came in this step, since several results share one.
    seen: HashMap<String, u32>,
    nodes: Vec<Node>,
}

/// # Safety
/// `tensor` is the runtime's, with its data in this process's memory, and
/// `trace` the [`Trace`] of the context that calls it.
unsafe extern "C" fn record(
    tensor: *mut anet_lm_sys::anet_tensor,
    asks: bool,
    trace: *mut c_void,
) -> bool {
    if asks {
        return true;
    }
    // SAFETY: as the function's own contract says.
    let (tensor, trace) = unsafe { (&*tensor, &mut *trace.cast::<Trace>()) };
    // SAFETY: the runtime ends its names with a zero.
    let text = |name: *const std::ffi::c_char| {
        unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned()
    };
    let name = text(tensor.name.as_ptr());
    let occurrence = trace.seen.entry(name.clone()).or_default();
    *occurrence += 1;
    let occurrence = *occurrence;
    let sizes = tensor.ne.map(|size| size as usize);
    let count: usize = sizes.iter().product();
    let is_dense = tensor.nb[0] == size_of::<f32>()
        && (1..4).all(|axis| tensor.nb[axis] == tensor.nb[axis - 1] * sizes[axis - 1]);
    if tensor.type_ != anet_lm_sys::ANET_TYPE_F32
        || !is_dense
        || tensor.data.is_null()
        || count == 0
    {
        return true;
    }
    // SAFETY: dense and of this type, so `count` numbers lie there.
    let numbers = unsafe { std::slice::from_raw_parts_mut(tensor.data.cast::<f32>(), count) };
    if trace.moved_by != 0.0 && name == "l_out-0" {
        for pair in numbers.chunks_mut(2) {
            pair[0] *= 1.0 + trace.moved_by;
            if let Some(second) = pair.get_mut(1) {
                *second *= 1.0 - trace.moved_by;
            }
        }
    }
    let last_axis = (0..4).rev().find(|axis| sizes[*axis] != 1).unwrap_or(0);
    if name.starts_with("cache_") || (trace.width > 1 && sizes[last_axis] != trace.width) {
        return true;
    }
    // SAFETY: a multiplication has both of its sources.
    let weight = (tensor.op == anet_lm_sys::ANET_OP_MUL_MAT)
        .then(|| unsafe { &*tensor.src[0] })
        .map(|weight| {
            // SAFETY: the type is the runtime's own.
            let kind = text(unsafe { anet_lm_sys::anet_type_name(weight.type_) });
            (text(weight.name.as_ptr()), kind)
        })
        .filter(|(name, _)| name.contains("weight"));
    trace.nodes.push(Node {
        name,
        occurrence,
        // SAFETY: the operation is the runtime's own.
        operation: text(unsafe { anet_lm_sys::anet_op_name(tensor.op) }),
        weight,
        of_tokens: numbers
            .chunks(count / trace.width)
            .map(<[f32]>::to_vec)
            .collect(),
    });
    true
}

/// Reads `tokens` `width` at a time. The results of each step, where they
/// are `wanted`, and the scores after each token.
fn traced(
    model: &Model,
    tokens: &[i32],
    width: usize,
    moved_by: f32,
    wanted: bool,
) -> (Vec<Vec<Node>>, Vec<Vec<f32>>) {
    let mut trace = Box::new(Trace {
        width,
        moved_by,
        seen: HashMap::new(),
        nodes: Vec::new(),
    });
    let vocabulary = model.language_model.n_vocab() as usize;
    let (mut steps, mut scores) = (Vec::new(), Vec::new());
    // SAFETY: the context and each batch are made, used and freed here, and
    // `trace` outlives the context.
    unsafe {
        let mut params = anet_lm_sys::lm_context_default_params();
        (params.n_ctx, params.n_batch, params.n_ubatch) = (512, 512, 512);
        (params.n_threads, params.n_threads_batch) = (1, 1);
        params.n_seq_max = 1;
        params.cb_eval = Some(record);
        params.cb_eval_user_data = (&raw mut *trace).cast();
        let context = anet_lm_sys::lm_init_from_model(model.language_model.as_ptr(), params);
        assert!(!context.is_null());
        for (index, part) in tokens.chunks(width).enumerate() {
            let mut batch = anet_lm_sys::lm_batch_init(width as i32, 0, 1);
            batch.n_tokens = part.len() as i32;
            for (offset, token) in part.iter().enumerate() {
                *batch.token.add(offset) = *token;
                *batch.pos.add(offset) = (index * width + offset) as i32;
                *batch.n_seq_id.add(offset) = 1;
                **batch.seq_id.add(offset) = 0;
                *batch.logits.add(offset) = 1;
            }
            assert_eq!(anet_lm_sys::lm_decode(context, batch), 0);
            for offset in 0..part.len() {
                let row = anet_lm_sys::lm_get_logits_ith(context, offset as i32);
                scores.push(std::slice::from_raw_parts(row, vocabulary).to_vec());
            }
            trace.seen.clear();
            let nodes = std::mem::take(&mut trace.nodes);
            if wanted {
                steps.push(nodes);
            }
            anet_lm_sys::lm_batch_free(batch);
        }
        anet_lm_sys::lm_free(context);
    }
    (steps, scores)
}

/// The length of the difference as a share of the length of `one`.
fn share_apart(one: &[f32], other: &[f32]) -> f64 {
    let length =
        |numbers: &mut dyn Iterator<Item = f64>| numbers.map(|n| n * n).sum::<f64>().sqrt();
    let difference = one.iter().zip(other).map(|(a, b)| f64::from(a - b));
    length(&mut { difference }) / length(&mut one.iter().map(|n| f64::from(*n)))
}

/// Where tokens read one by one and together part first, by what weight, and
/// by how much; and how far the scores go where the same kernels compute
/// everything and one layer is moved by its numbers' last digits.
#[test]
fn where_longer_steps_part_from_single_tokens_it_is_by_the_last_digits() {
    for (name, model) in models_on_plain_kernels() {
        let tokens = first_tokens(&model, OWN_TEXT);
        let (single, _) = traced(&model, &tokens[..TRACED], 1, 0.0, true);
        let (together, _) = traced(&model, &tokens[..TRACED], TRACED, 0.0, true);
        let mut apart_first = None;
        let mut compared = 0;
        for node in &single[0] {
            let Some(other) = together[0].iter().find(|other| {
                (&other.name, other.occurrence) == (&node.name, node.occurrence)
                    && other.of_tokens[0].len() == node.of_tokens[0].len()
            }) else {
                continue;
            };
            compared += 1;
            let share = share_apart(&node.of_tokens[0], &other.of_tokens[0]);
            if share > 0.0 {
                apart_first = Some(share);
                report(&format!(
                    "{name}: one token alone and {TRACED} together part first at result {compared} of {}, {} ({}) by {:?}, by {share:.2e} of its length",
                    single[0].len(), node.name, node.operation, node.weight
                ));
                break;
            }
        }
        if apart_first.is_none() {
            report(&format!(
                "{name}: one token alone and {TRACED} together agree in {compared} results"
            ));
        }
        let (_, plain) = traced(&model, &tokens, 1, 0.0, false);
        let (_, moved) = traced(&model, &tokens, 1, LAST_DIGIT, false);
        report(&format!(
            "{name}: every token read alone, the first layer moved by {LAST_DIGIT:e} of each number: [{}]",
            spread(&apart(&plain, &moved))
        ));
        assert!(
            apart_first.is_none_or(|share| share <= MOST_OF_A_KERNEL),
            "{name}: {apart_first:?} is more than another order of the same sum"
        );
    }
}
