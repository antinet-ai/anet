//! Runs only where `ANET_TEST_LFM3_MODEL` names `LFM3-1.7B-BF16.gguf`
//! (sha256 `39158a79…5e9f68`, specs/0145): the expected text is that file's
//! greedy answer from a reference build of the runtime, which reads the
//! prompt without a start token because the model's vocabulary asks for none.

use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::test_utils;
use anet_lm::model::AddBos;
use anet_lm::token::LmToken;
use std::num::NonZeroU32;

const PROMPT: &str = "The three primary colors of light are";
const GENERATED_TOKENS: usize = 64;
const REFERENCE_ANSWER: &str = " red, green, and blue. Each of these colors has a wavelength that \
corresponds to a specific frequency. For example, red light has a wavelength of about 700 \
nanometers, green light about 550 nanometers, and blue light about 450 nanometers. When light of \
one color is combined with light of another";

fn most_likely(logits: &[f32]) -> i32 {
    let (index, _) =
        logits
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (index, logit)| {
                if *logit > best.1 {
                    (index, *logit)
                } else {
                    best
                }
            });
    i32::try_from(index).expect("a token id")
}

#[test]
fn an_lfm3_model_answers_greedily_as_the_reference_runtime_does() {
    if std::env::var_os("ANET_TEST_LFM3_MODEL").is_none() {
        return;
    }
    let model = test_utils::load_test_lfm3_model();
    let prompt: Vec<i32> = model
        .language_model
        .str_to_token(PROMPT, AddBos::Never)
        .expect("the prompt is tokenized")
        .into_iter()
        .map(|token| token.0)
        .collect();
    let mut context =
        SharedStepContext::new(&model, 1024, NonZeroU32::MIN).expect("the context is made");

    let rows = context
        .run_step(&[StepEntry {
            sequence: 0,
            first_position: 0,
            tokens: &prompt,
            logits: LogitsWanted::AfterLastToken,
        }])
        .expect("the prompt is read");
    let mut next = most_likely(context.logits(rows[0][0]));
    let mut generated = vec![next];
    while generated.len() < GENERATED_TOKENS {
        let position = u32::try_from(prompt.len() + generated.len() - 1).expect("a position");
        let rows = context
            .run_step(&[StepEntry {
                sequence: 0,
                first_position: position,
                tokens: std::slice::from_ref(&next),
                logits: LogitsWanted::AfterLastToken,
            }])
            .expect("the token is read");
        next = most_likely(context.logits(rows[0][0]));
        generated.push(next);
    }

    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let answer: String = generated
        .iter()
        .map(|token| {
            model
                .language_model
                .token_to_piece(LmToken::new(*token), &mut decoder, true, None)
                .expect("the token is decoded")
        })
        .collect();
    println!("generated tokens: {generated:?}");
    assert_eq!(answer, REFERENCE_ANSWER);
}

#[test]
fn an_lfm3_model_without_its_convolution_length_is_refused_by_name() {
    let Some(source) = std::env::var_os("ANET_TEST_LFM3_MODEL") else {
        return;
    };
    let folder = std::env::temp_dir().join(format!("anet-lfm3-refusal-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("a temporary folder");
    let damaged = folder.join("lfm3-without-l-cache.gguf");
    std::fs::copy(&source, &damaged).expect("the model is copied");
    rename_header_key(
        &damaged,
        b"lfm3.shortconv.l_cache",
        b"lfm3.shortconv.x_cache",
    );

    let test_store = test_utils::signed_store_of(&damaged);
    let bundle = test_store
        .store
        .verified_bundle(test_store.digest)
        .expect("the damaged copy is signed and verified");
    let refused = crate::llm::get_model(
        &test_store.access.product,
        bundle,
        crate::llm::ComputeDevice::Cpu { repack: true },
        test_utils::test_thread_count(),
        &test_utils::test_budget(),
    )
    .expect_err("a model without its convolution length is refused");
    drop(test_store);
    std::fs::remove_dir_all(&folder).expect("the temporary folder is removed");
    println!("refused with: {refused}");
    assert!(
        refused.to_string().contains("shortconv.l_cache"),
        "the error does not name the missing key: {refused}"
    );
}

/// Renames one metadata key in place; the new name has the old one's length,
/// so no offset in the file moves.
fn rename_header_key(path: &std::path::Path, from: &[u8], to: &[u8]) {
    use std::io::{Read, Seek, SeekFrom, Write};
    assert_eq!(from.len(), to.len());
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("the copy opens");
    let mut header = vec![0u8; 1 << 20];
    file.read_exact(&mut header).expect("the header is read");
    let at = header
        .windows(from.len())
        .position(|window| window == from)
        .expect("the key is in the header");
    file.seek(SeekFrom::Start(u64::try_from(at).expect("an offset")))
        .expect("the key is reached");
    file.write_all(to).expect("the key is renamed");
}
