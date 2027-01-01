//! What a dry run says against what the runtime allocates for a real load
//! of the same file with the same settings (specs/0191, MSR-2 and MSR-3).

use std::num::NonZeroU32;

use super::*;
use crate::llm::FlashAttention;
use crate::memory::{CachePrecision, WindowCells};
use crate::small_models::{files_of_a_block_drafter_and_its_target, whole_files};

const COMPUTING: Computing = Computing {
    threads: 2,
    on_gpu: false,
};

fn chat(tokens: u32, sequences: u32, precision: CachePrecision) -> ContextLayout {
    let sequences = NonZeroU32::new(sequences).expect("a sequence");
    ContextLayout::chat(tokens, sequences, FlashAttention::On).with_precision(precision)
}

fn pooled(tokens: u32) -> ContextLayout {
    ContextLayout {
        purpose: Purpose::Embedding,
        micro_batch: tokens,
        window_cells: WindowCells::WholeContext,
        output_rows: tokens,
        ..chat(tokens, 8, CachePrecision::Full)
    }
}

/// The file without a byte of its weights.
fn model_of(file: &[u8]) -> MeasuredModel {
    MeasuredModel {
        files: anet_gguf::parse(file).expect("a header").files,
        place: WeightsPlace::Cpu { repack: true },
    }
}

fn question(model: &[u8], contexts: Vec<ContextPair>, threads: i32) -> Question {
    Question {
        model: model_of(model),
        drafter: None,
        contexts,
        threads: threads.unsigned_abs(),
    }
}

/// The model loaded with its weights, read into buffers as a load that
/// repacks does.
fn really_loaded(file: &[u8]) -> LmModel {
    let folder = anet_test_support::private_temp_dir_in(&std::env::temp_dir());
    let path = folder.path().join("model.gguf");
    std::fs::write(&path, file).expect("the file is written");
    let parameters = LmModelParams::default()
        .with_devices(&[])
        .expect("no devices")
        .with_n_gpu_layers(0)
        .with_use_extra_bufts(true)
        .with_use_mmap(false);
    LmModel::load_from_file(&LM_BACKEND, &path, &parameters).expect("the model loads")
}

/// The runtime's buffers: a real context tells of the work of its last
/// graph alone, and nobody asked what it holds beside them.
fn buffers(context: MeasuredContext) -> MeasuredContext {
    MeasuredContext {
        work: 0,
        beside_buffers: 0,
        ..context
    }
}

/// A real context makes the rows of its output when a step first asks for
/// them, so before that it may hold fewer than were measured.
fn assert_as_measured(measured: MeasuredContext, real: MeasuredContext, case: &str) {
    assert!(
        real.output <= measured.output,
        "{case}: {measured:?} {real:?}"
    );
    let measured = MeasuredContext {
        output: real.output,
        ..measured
    };
    assert_eq!(buffers(measured), buffers(real), "{case}");
}

#[test]
fn a_dry_run_gives_the_figures_of_a_real_load() {
    let mut settings = Vec::new();
    for tokens in [256, 2_048, 16_384] {
        for sequences in [1, 4] {
            settings.push(chat(tokens, sequences, CachePrecision::Full));
        }
    }
    settings.push(chat(4_096, 2, CachePrecision::EightBit));
    settings.push(ContextLayout {
        rollback_tokens: 8,
        ..chat(4_096, 2, CachePrecision::Full)
    });
    settings.push(pooled(2_048));
    for (name, file) in whole_files() {
        let pairs = settings.iter().copied().map(ContextPair::alone).collect();
        let measured = measure(&question(&file, pairs, COMPUTING.threads)).expect("a measurement");
        let loaded = really_loaded(&file);
        for (settings, measured_pair) in settings.iter().zip(&measured.contexts) {
            let mut context = loaded
                .new_context(&LM_BACKEND, COMPUTING.parameters(settings))
                .expect("a context");
            let (real, weights) = account_of(&mut context, settings);
            assert_as_measured(
                measured_pair.target,
                real,
                &format!("{name} with {settings:?}"),
            );
            if settings.purpose == Purpose::Chat {
                assert_eq!(measured_pair.target.output, real.output, "{name}");
            }
            assert_eq!(measured.weights.sides, weights.sides, "{name}");
        }
    }
}

/// MSR-7: a block drafter computes in its target's buffers and has the
/// target hand over whole layers.
#[test]
fn a_drafter_is_measured_with_its_target() {
    let [target_file, drafter_file] = files_of_a_block_drafter_and_its_target();
    let target_settings = chat(2_048, 2, CachePrecision::Full);
    let drafter_settings = ContextLayout {
        purpose: Purpose::BlockDrafts {
            block_size: crate::small_models::SMALL_BLOCK,
            anchor_first: false,
        },
        tokens: 2_304,
        batch: 2_304,
        window_cells: WindowCells::WholeContext,
        flash_attention: FlashAttention::ChosenByRuntime,
        ..target_settings
    };
    let pair = |drafter| ContextPair {
        target: target_settings,
        drafter,
    };
    let measured = measure(&Question {
        model: model_of(&target_file),
        drafter: Some(model_of(&drafter_file)),
        contexts: vec![pair(None), pair(Some(drafter_settings))],
        threads: 2,
    })
    .expect("a measurement");

    let target = really_loaded(&target_file);
    let drafter = really_loaded(&drafter_file);
    let mut target_context = target
        .new_context(&LM_BACKEND, COMPUTING.parameters(&target_settings))
        .expect("the target's context");
    let mut beside = ContextBeside::new(
        COMPUTING,
        &drafter,
        &target_context,
        &target_settings,
        &drafter_settings,
    )
    .expect("the drafter's context");
    let (real_drafter, _) = account_of(&mut beside.context, &drafter_settings);
    let (real_target, _) = account_of(&mut target_context, &target_settings);

    let [alone, together] = measured.contexts[..] else {
        panic!("two pairs were asked for");
    };
    let measured_drafter = together.drafter.expect("the drafter's figures");
    assert_eq!(measured_drafter.cache, real_drafter.cache);
    assert_eq!(
        measured_drafter.compute.total(),
        0,
        "it has no buffers of its own"
    );
    assert_eq!(together.target.cache, real_target.cache);
    assert!(together.target.compute.total() >= real_target.compute.total());
    assert!(
        together.target.output > alone.target.output,
        "the layers the drafter reads were not counted: {together:?} beside {alone:?}"
    );
}

/// The same on a model with quantized weights, which the processor's kernels
/// rearrange, and with a whole step computed (MSR-3 and MSR-4).
#[test]
#[ignore = "needs a model file in TEST_MODEL"]
fn a_dry_run_gives_the_figures_of_a_real_model() {
    let path = crate::test_utils::test_model_path();
    let file = std::fs::read(&path).expect("the test model");
    let all_threads = std::thread::available_parallelism()
        .expect("a number of threads")
        .get() as i32;
    let loaded = really_loaded(&file);
    for (settings, threads) in [
        (chat(512, 1, CachePrecision::Full), 2),
        (chat(8_192, 4, CachePrecision::Full), 2),
        (chat(8_192, 2, CachePrecision::EightBit), 2),
        (chat(2_048, 1, CachePrecision::Full), all_threads),
        (pooled(512), 2),
    ] {
        let computing = Computing {
            threads,
            ..COMPUTING
        };
        let measured = measure(&question(
            &file,
            vec![ContextPair::alone(settings)],
            threads,
        ))
        .expect("a measurement");
        let mut context = loaded
            .new_context(&LM_BACKEND, computing.parameters(&settings))
            .expect("a context");
        let (real, weights) = account_of(&mut context, &settings);
        let planned = measured.contexts[0].target;
        assert_as_measured(planned, real, &format!("{settings:?}"));
        assert_eq!(measured.weights.sides, weights.sides);
        assert_eq!(measured.weights.repacked, weights.repacked);

        let mut batch = anet_lm::batch::LmBatch::new(settings.micro_batch as usize, 1);
        for position in 0..settings.micro_batch as i32 {
            let is_last = position + 1 == settings.micro_batch as i32;
            batch
                .add(anet_lm::token::LmToken::new(100), position, &[0], is_last)
                .expect("room in the batch");
        }
        context.decode(&mut batch).expect("the step is computed");
        let (computed, _) = account_of(&mut context, &settings);
        assert!(
            computed.work <= planned.work,
            "a step keeps {} bytes to work in, {} were planned",
            computed.work,
            planned.work
        );
        assert_as_measured(planned, computed, &format!("{settings:?}"));
        println!(
            "{settings:?}\n  {planned:?}\n  {:?}, work {}",
            measured.weights, computed.work
        );
    }
}

/// MSR-5: once a context has been read to its end, the process holds no more
/// than what was reserved for the model and the context.
fn assert_stays_within_its_reservation(precision: CachePrecision) {
    use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
    const TOKENS: u32 = 4_096;
    const STEPS: u32 = 4;
    std::sync::LazyLock::force(&LM_BACKEND);
    let before = anet_host::private_memory_bytes().expect("the process's memory");
    let model = crate::test_utils::load_model_on(
        crate::llm::ComputeDevice::Cpu { repack: true },
        std::path::Path::new(&crate::test_utils::test_model_path()),
        "the test model",
    );
    let layout = chat(TOKENS, 1, precision);
    let mut context = SharedStepContext::with_layout(&model, &layout).expect("a context");
    let text = vec![100; (TOKENS / STEPS) as usize];
    for step in 0..STEPS {
        context
            .run_step(&[StepEntry {
                sequence: 0,
                first_position: step * TOKENS / STEPS,
                tokens: &text,
                logits: LogitsWanted::AfterLastToken,
            }])
            .expect("the text is read");
    }
    let held = anet_host::private_memory_bytes().expect("the process's memory") - before;
    let reserved = model.budget().reserved_bytes();
    let memory = crate::memory::context_memory(model.shape(), &layout).expect("its memory");
    println!(
        "{precision:?}: {} KiB held, {} KiB reserved; beside the buffers {} KiB and {} KiB",
        held >> 10,
        reserved >> 10,
        model.shape().weights().beside_buffers >> 10,
        memory.beside_buffers >> 10,
    );
    assert!(held <= reserved, "{held} bytes held, {reserved} reserved");
}

#[test]
#[ignore = "reads the whole process's memory: needs TEST_MODEL and to run alone"]
fn a_full_context_stays_within_its_reservation() {
    assert_stays_within_its_reservation(CachePrecision::Full);
}

#[test]
#[ignore = "reads the whole process's memory: needs TEST_MODEL and to run alone"]
fn an_eight_bit_context_stays_within_its_reservation() {
    assert_stays_within_its_reservation(CachePrecision::EightBit);
}

/// specs/0192, FAM-6 and FAM-11: a model the runtime does not set up is
/// refused with the reason the runtime gives.
#[test]
fn a_refused_model_is_refused_in_the_runtimes_words() {
    let header = crate::small_models::header_of_architecture("no-such-layout");
    let asked = Question {
        model: MeasuredModel {
            files: header.files.clone(),
            place: WeightsPlace::Cpu { repack: true },
        },
        drafter: None,
        contexts: vec![ContextPair::alone(chat(512, 1, CachePrecision::Full))],
        threads: 2,
    };
    assert_eq!(
        measure(&asked),
        Err(MeasureError::Refused {
            which: Which::Model,
            reason: "unknown model architecture: 'no-such-layout'".to_string(),
        })
    );
    let refused = crate::memory::ModelShape::of(&header, WeightsPlace::Cpu { repack: true })
        .expect_err("no shape without the runtime")
        .to_string();
    assert_eq!(
        refused,
        "This anet cannot load the model, whose architecture is no-such-layout: unknown model \
         architecture: 'no-such-layout'. A newer anet may know it"
    );
}
