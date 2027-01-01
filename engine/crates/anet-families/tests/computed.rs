//! specs/0192, FAM-7 to FAM-9: the small model of an architecture is loaded
//! through the engine as a signed model, and its scores are the same
//! however the engine reads the text. Each architecture is computed in a
//! process of its own, since a fault in one family's code may end it.

use anet_explain::KeptStates;
use anet_explain::llm::{ComputeDevice, Model};
use anet_explain::memory::precision::need_for_full_precision;
use anet_explain::memory::{CachePrecision, ContextUse, ServingContext};
use anet_families::compare::{
    BOUND, CONTEXT_CELLS, CUT_TOKENS, CompareError, Cut, normalised_squared_error,
    read_after_a_cut, read_at_once, ways_of_reading,
};
use anet_families::{
    LEFT_OUT, SignedModels, SmallModel, architectures, quantize, small_models_of, write,
};
use std::num::NonZeroU32;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

/// The variable that names the architecture a process computes.
const ONE_ARCHITECTURE: &str = "ANET_FAMILIES_ARCHITECTURE";
const ONE_ARCHITECTURE_TEST: &str = "one_architecture_computes_the_same_however_it_is_read";
const FAULT_MARK: &str = "FAULT ";
/// Set where the machine's graphics device is compared with the processor.
const GRAPHICS: &str = "ANET_TEST_GPU";
/// How much of the error that packing the weights into four bits makes may
/// come again from the way a text is read. Models differ much in how far any
/// rounding moves their scores, and packing shows how far: the kernels
/// differed by at most 4 percent of it on Apple's processors, where they
/// differ most, and as evenly over the text as rounding does (2027-01-02).
const SHARE_OF_THE_PACKING: f64 = 0.1;
/// Architectures computed beside each other, each in its own process.
const AT_ONCE: usize = 4;

/// The families of the table in specs/0192, checked at every change of the
/// engine. Every other architecture is checked before a release.
const FAMILIES: &[&str] = &[
    "qwen4exp",
    "qwen35",
    "qwen35moe",
    "muse-glimmer",
    "muse-spark",
    "inkling2",
    "inkling2_loop",
    "gemma4",
    "nemotron_h_moe",
    "deepseek4",
    "deepseek41",
    "glm-dsa",
    "glm5-next",
    "glm-loop",
    "kimi-k3",
    "kimi-k31",
    "minimax-m3",
    "mistral-large4",
    "nemochonk",
    "mistral3",
    "gpt-oss",
    "granite",
    "laguna",
    "step35",
    "hy_v3",
    "bailingmoe3",
];

static MODELS: LazyLock<SignedModels> = LazyLock::new(SignedModels::create);

fn kind_of(model: &SmallModel) -> &'static str {
    if model.with_experts {
        "experts"
    } else {
        "dense"
    }
}

/// FAM-9: what the runtime says of the model's memory decides what a cut
/// has to do. Tokens that can be cut out come out; where they cannot, they
/// are taken back exactly through the earlier states the context keeps, and
/// not at all where it keeps none.
fn cut_faults(loaded: &Model, at_once: &[Vec<f32>]) -> Vec<String> {
    /// What is wrong with a cut that has to leave the scores of a text
    /// never read.
    fn inexact(cut: Result<Cut, CompareError>, case: &str) -> Option<String> {
        match cut {
            Ok(Cut::Made(error)) if error <= BOUND => None,
            Ok(Cut::Made(error)) => Some(format!("after a cut {case}: {error:.2e}")),
            Ok(Cut::Refused) => Some(format!("a cut {case} is refused")),
            Err(error) => Some(format!("after a cut {case}: {error}")),
        }
    }
    let shape = loaded.shape();
    let without_states = read_after_a_cut(loaded, at_once, 0);
    let with_states = read_after_a_cut(loaded, at_once, CUT_TOKENS);
    let mut faults = Vec::new();
    if shape.cuts_tokens() {
        faults.extend(inexact(without_states, "without kept states"));
        faults.extend(inexact(with_states, "with kept states asked for"));
        return faults;
    }
    if !matches!(without_states, Ok(Cut::Refused)) {
        faults.push(format!(
            "the runtime says tokens cannot be cut out, and a cut without kept states gave {without_states:?}"
        ));
    }
    match shape.kept_states() {
        KeptStates::None if matches!(with_states, Ok(Cut::Refused)) => {}
        KeptStates::None => faults.push(format!(
            "the context keeps no earlier state, and a cut gave {with_states:?}"
        )),
        kept => faults.extend(inexact(with_states, &format!("through {kept:?}"))),
    }
    faults
}

/// A chat context as short as the ones compared.
fn on_the_graphics_device() -> ComputeDevice {
    ComputeDevice::Gpu {
        serving: ServingContext {
            tokens: CONTEXT_CELLS,
            context_use: ContextUse::Chat {
                sequences: NonZeroU32::MIN,
                precision: CachePrecision::Full,
                draft_tokens: 0,
            },
        },
    }
}

/// The faults of the model in `file` on `device`, and its scores read at
/// once.
fn faults_on(file: &Path, device: ComputeDevice) -> Result<(Vec<String>, Vec<Vec<f32>>), String> {
    let loaded = MODELS
        .load(file, device)
        .map_err(|error| error.to_string())?;
    let at_once = read_at_once(&loaded).map_err(|error| format!("read at once: {error}"))?;
    let mut faults: Vec<String> = ways_of_reading(&loaded, &at_once)
        .map_err(|error| error.to_string())?
        .into_iter()
        // A comparison of numbers that are none is no agreement.
        .filter(|comparison| !matches!(comparison.error.partial_cmp(&BOUND), Some(order) if order.is_le()))
        .map(|comparison| format!("{}: {:.2e}", comparison.way, comparison.error))
        .collect();
    faults.extend(cut_faults(&loaded, &at_once));
    Ok((faults, at_once))
}

/// What is wrong with `model`, on the processor and, where it is asked for,
/// on the graphics device.
fn faults_of_model(model: &SmallModel) -> Result<Vec<String>, String> {
    let file = MODELS
        .folder()
        .join(format!("{}-{}.gguf", model.architecture, kind_of(model)));
    write(model, &file).map_err(|error| error.to_string())?;
    let (mut faults, on_processor) = faults_on(&file, ComputeDevice::Cpu { repack: true })?;
    if std::env::var_os(GRAPHICS).is_some() {
        match faults_on(&file, on_the_graphics_device()) {
            Ok((on_device, scores)) => {
                faults.extend(on_device.iter().map(|fault| format!("graphics, {fault}")));
                let apart = normalised_squared_error(&on_processor, &scores);
                if !matches!(apart.partial_cmp(&BOUND), Some(order) if order.is_le()) {
                    faults.push(format!("graphics against the processor: {apart:.2e}"));
                }
            }
            Err(error) => faults.push(format!("graphics: {error}")),
        }
    }
    std::fs::remove_file(&file).map_err(|error| error.to_string())?;
    Ok(faults)
}

/// The architecture the variable names, computed in this process.
#[test]
#[ignore = "started by the tests that name an architecture"]
fn one_architecture_computes_the_same_however_it_is_read() {
    let architecture = std::env::var(ONE_ARCHITECTURE).expect("an architecture is named");
    let mut any_fault = false;
    for model in small_models_of(&architecture).expect("a name") {
        let faults = faults_of_model(&model).unwrap_or_else(|fault| vec![fault]);
        if !faults.is_empty() {
            println!(
                "{FAULT_MARK}{architecture} ({}): {}",
                kind_of(&model),
                faults.join("; ")
            );
            any_fault = true;
        }
    }
    assert!(!any_fault);
}

/// The faults of `architecture`, computed in a process of its own; none
/// where it computes the same however it is read.
fn faults_of(architecture: &str) -> Vec<String> {
    let program = std::env::current_exe().expect("the test program has a path");
    let run = Command::new(program)
        .args(["--ignored", "--exact", ONE_ARCHITECTURE_TEST, "--nocapture"])
        .env(ONE_ARCHITECTURE, architecture)
        // The runtime starts a debugger where it stops itself.
        .env("ANET_NO_BACKTRACE", "1")
        .output()
        .expect("the test program starts again");
    let said = String::from_utf8_lossy(&run.stdout);
    let mut faults: Vec<String> = said
        .lines()
        .filter_map(|line| line.strip_prefix(FAULT_MARK))
        .map(str::to_string)
        .collect();
    if faults.is_empty() && !run.status.success() {
        let complaints = String::from_utf8_lossy(&run.stderr);
        let last = complaints
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("it said nothing");
        faults.push(format!(
            "{architecture}: the process ended with {}: {last}",
            run.status
        ));
    }
    faults
}

/// The faults of `names`, a few architectures at a time.
fn survey(names: &[String]) -> Vec<String> {
    let next = AtomicUsize::new(0);
    let faults = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..AT_ONCE {
            scope.spawn(|| {
                while let Some(name) = names.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let found = faults_of(name);
                    if found.is_empty() {
                        println!("ok {name}");
                    }
                    for fault in &found {
                        println!("{FAULT_MARK}{fault}");
                    }
                    faults.lock().expect("no survey panicked").extend(found);
                }
            });
        }
    });
    faults.into_inner().expect("no survey panicked")
}

#[test]
fn the_families_that_do_work_compute_the_same_however_they_are_read() {
    let names: Vec<String> = FAMILIES.iter().map(|name| (*name).to_string()).collect();
    let faults = survey(&names);
    assert!(faults.is_empty(), "{faults:#?}");
}

#[test]
#[ignore = "every other architecture, before a release"]
fn every_other_architecture_computes_the_same_however_it_is_read() {
    let names: Vec<String> = architectures()
        .into_iter()
        .filter(|name| !FAMILIES.contains(&name.as_str()))
        .filter(|name| LEFT_OUT.iter().all(|(left_out, _)| left_out != name))
        .collect();
    let faults = survey(&names);
    assert!(faults.is_empty(), "{faults:#?}");
}

/// What the engine has no way to answer with is refused, and ends no
/// process.
#[test]
fn a_model_that_does_not_write_word_by_word_is_refused() {
    for (architecture, reason) in LEFT_OUT.iter().filter(|(name, _)| *name != "qwen3tts") {
        for model in small_models_of(architecture).expect("a name") {
            let file = MODELS.folder().join(format!("{architecture}.gguf"));
            write(&model, &file).expect("the small model is written");
            let refused = MODELS
                .load(&file, ComputeDevice::Cpu { repack: true })
                .err()
                .unwrap_or_else(|| panic!("{architecture} is taken, though {reason}"))
                .to_string();
            assert!(
                refused.contains(&format!("whose architecture is {architecture}"))
                    && refused.contains("which anet does not do"),
                "{refused}"
            );
        }
    }
}

/// FAM-8: one model of each kind of cache and of the expert layer with its
/// weights in four bits. The plain kernels say how far the packing moves
/// its scores, and two ways of reading may differ by a small share of that.
#[test]
fn weights_in_four_bits_stay_within_the_bound_of_the_plain_kernels() {
    const KINDS: &[(&str, &str)] = &[
        ("llama", "full attention"),
        ("gemma3", "a window"),
        ("qwen3moe", "experts"),
        ("mamba", "a recurrent state"),
        ("lfm2", "a convolution beside attention"),
        ("qwen35", "a delta net beside attention"),
        ("deepseek4", "compressed attention"),
        ("glm-dsa", "sparse attention"),
        ("minimax-m3", "indexed attention"),
        ("qwen4exp", "pooled attention beside a delta net"),
    ];
    let loaded = |file: &Path, repack: bool| {
        MODELS
            .load(file, ComputeDevice::Cpu { repack })
            .expect("the model loads")
    };
    let largest = |model: &Model, at_once: &[Vec<f32>]| -> f64 {
        ways_of_reading(model, at_once)
            .expect("the text is read again")
            .iter()
            .map(|comparison| comparison.error)
            .fold(0.0, |one, other| if other <= one { one } else { other })
    };
    let mut faults = Vec::new();
    for (architecture, kind) in KINDS {
        let model = small_models_of(architecture)
            .expect("a name")
            .pop()
            .expect("a model");
        let file = MODELS.folder().join(format!("{architecture}-f32.gguf"));
        let quantized = MODELS.folder().join(format!("{architecture}-q4.gguf"));
        write(&model, &file).expect("the small model is written");
        quantize(&file, &quantized).expect("the small model is quantized");
        let text_of = |model: &Model| read_at_once(model).expect("the text is read");
        let unpacked = text_of(&loaded(&file, false));
        let (plain, rearranged) = (loaded(&quantized, false), loaded(&quantized, true));
        let (plain_text, rearranged_text) = (text_of(&plain), text_of(&rearranged));
        let bound = SHARE_OF_THE_PACKING * normalised_squared_error(&unpacked, &plain_text);
        let (plain, rearranged) = (
            largest(&plain, &plain_text),
            largest(&rearranged, &rearranged_text),
        );
        let found = format!(
            "{architecture} ({kind}): plain {plain:.2e}, rearranged {rearranged:.2e}, bound {bound:.2e}"
        );
        println!("{found}");
        if !(plain <= bound && rearranged <= bound) {
            faults.push(found);
        }
    }
    assert!(faults.is_empty(), "{faults:#?}");
}

/// FAM-12: an architecture that no list of the engine names gets the
/// cautious choices: full precision, and drafts only where the runtime can
/// take them back.
#[test]
fn an_architecture_on_no_list_gets_the_cautious_choices() {
    for architecture in ["qwen4exp", "metis16", "falcon-h1"] {
        let model = small_models_of(architecture)
            .expect("a name")
            .pop()
            .expect("a model");
        let file = MODELS.folder().join(format!("{architecture}-list.gguf"));
        write(&model, &file).expect("the small model is written");
        let loaded = MODELS
            .load(&file, ComputeDevice::Cpu { repack: true })
            .expect("it loads although no list names it");
        let shape = loaded.shape();
        let reason = need_for_full_precision(shape, None).expect("the runtime is asked");
        assert!(reason.is_some(), "{architecture} may keep eight bits");
        assert_eq!(
            shape.recurrent_rollback_is_exact(),
            !shape.cuts_tokens() && shape.kept_states() != KeptStates::None,
            "{architecture}"
        );
    }
}
