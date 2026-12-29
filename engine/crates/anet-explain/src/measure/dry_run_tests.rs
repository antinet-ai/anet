//! What a dry run says against what the runtime allocates for a real load
//! of the same file with the same settings (specs/0191, MSR-2 and MSR-3).

use std::num::NonZeroU32;

use super::*;
use crate::llm::FlashAttention;
use crate::measure::HeaderPart;
use crate::memory::CachePrecision;
use crate::small_models::{files_of_a_block_drafter_and_its_target, whole_files};

fn chat(tokens: u32, sequences: u32, precision: CachePrecision) -> ContextSettings {
    ContextSettings {
        purpose: Purpose::Chat,
        tokens,
        batch: tokens,
        micro_batch: tokens.min(512),
        sequences: NonZeroU32::new(sequences).expect("a sequence"),
        keeps_whole_context: false,
        flash_attention: FlashAttention::On,
        precision,
        rollback_tokens: 0,
        output_rows: sequences,
        threads: 2,
        on_gpu: false,
    }
}

/// The file without a byte of its weights.
fn header_of(file: &[u8]) -> HeaderPart {
    let header = anet_gguf::parse(file).expect("a header");
    HeaderPart {
        bytes: file[..usize::try_from(header.data_offset).expect("an offset")].to_vec(),
        file_bytes: file.len() as u64,
    }
}

fn model_of(file: &[u8]) -> MeasuredModel {
    MeasuredModel {
        parts: vec![header_of(file)],
        place: WeightsPlace::Cpu { repack: true },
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

/// Everything but the work buffers, which a real context tells of its last
/// graph alone.
fn without_work(context: MeasuredContext) -> MeasuredContext {
    MeasuredContext { work: 0, ..context }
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
    settings.push(ContextSettings {
        rollback_tokens: 8,
        ..chat(4_096, 2, CachePrecision::Full)
    });
    for (name, file) in whole_files() {
        let question = Question {
            model: model_of(&file),
            drafter: None,
            contexts: settings
                .iter()
                .map(|settings| ContextPair {
                    target: *settings,
                    drafter: None,
                })
                .collect(),
        };
        let measured = measure(&question).expect("a measurement");
        let loaded = really_loaded(&file);
        for (settings, measured_pair) in settings.iter().zip(&measured.contexts) {
            let mut context = loaded
                .new_context(&LM_BACKEND, settings.parameters())
                .expect("a context");
            let (real, weights) = account_of(&mut context, settings);
            assert_eq!(
                without_work(measured_pair.target),
                real,
                "{name} with {settings:?}"
            );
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
    let drafter_settings = ContextSettings {
        purpose: Purpose::BlockDrafts {
            block_size: crate::small_models::SMALL_BLOCK,
            anchor_first: false,
        },
        tokens: 2_304,
        batch: 2_304,
        keeps_whole_context: true,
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
    })
    .expect("a measurement");

    let target = really_loaded(&target_file);
    let drafter = really_loaded(&drafter_file);
    let mut target_context = target
        .new_context(&LM_BACKEND, target_settings.parameters())
        .expect("the target's context");
    let mut beside = ContextBeside::new(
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
        .get() as u32;
    let loaded = really_loaded(&file);
    for settings in [
        chat(512, 1, CachePrecision::Full),
        chat(8_192, 4, CachePrecision::Full),
        chat(8_192, 2, CachePrecision::EightBit),
        ContextSettings {
            threads: all_threads,
            ..chat(2_048, 1, CachePrecision::Full)
        },
    ] {
        let measured = measure(&Question {
            model: model_of(&file),
            drafter: None,
            contexts: vec![ContextPair {
                target: settings,
                drafter: None,
            }],
        })
        .expect("a measurement");
        let mut context = loaded
            .new_context(&LM_BACKEND, settings.parameters())
            .expect("a context");
        let (real, weights) = account_of(&mut context, &settings);
        let planned = measured.contexts[0].target;
        assert_eq!(without_work(planned), without_work(real), "{settings:?}");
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
        assert_eq!(
            without_work(planned),
            without_work(computed),
            "{settings:?}"
        );
        println!(
            "{settings:?}\n  {planned:?}\n  {:?}, work {}",
            measured.weights, computed.work
        );
    }
}
