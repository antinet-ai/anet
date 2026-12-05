//! The binary run as the conversion tool runs it. `TEST_MODEL` names the
//! repository's Qwen3 0.6B Q4_K_M GGUF; `ANET_TEST_F16_GGUF` names an F16
//! GGUF to quantize, such as the SmolLM2-135M-Instruct file the conversion
//! tool writes with `--outtype f16`.

use std::path::{Path, PathBuf};
use std::process::Output;

const MODEL_VARIABLE: &str = "TEST_MODEL";
const F16_MODEL_VARIABLE: &str = "ANET_TEST_F16_GGUF";
const TEXT: &str = "The library opens at nine on weekdays and closes at half past five, except on public holidays.";
const EVALUATED_POSITIONS: usize = 8;

fn model_from(variable: &str, description: &str) -> PathBuf {
    PathBuf::from(
        std::env::var_os(variable).unwrap_or_else(|| panic!("Set {variable} to {description}")),
    )
}

fn test_model() -> PathBuf {
    model_from(MODEL_VARIABLE, "the test explanation model's GGUF file")
}

fn run(arguments: &[&Path]) -> Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_anet-convert"))
        .args(arguments)
        .output()
        .expect("anet-convert runs")
}

fn run_ok(arguments: &[&Path]) {
    let output = run(arguments);
    assert!(
        output.status.success(),
        "anet-convert {arguments:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn file_names(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// Tokenizes `TEXT`, evaluates the first `EVALUATED_POSITIONS` ids twice and
/// their first three once, each sequence in a context of its own, and
/// returns the vocabulary size and the logits of each sequence.
fn tokenize_and_evaluate(model: &Path, directory: &Path) -> (usize, Vec<Vec<f32>>) {
    let texts = directory.join("texts.json");
    std::fs::write(&texts, serde_json::to_vec(&[TEXT]).unwrap()).unwrap();
    let ids = directory.join("ids.json");
    run_ok(&[Path::new("tokenize"), model, &texts, &ids]);
    let sequences: Vec<Vec<i32>> = serde_json::from_slice(&std::fs::read(&ids).unwrap()).unwrap();
    assert_eq!(sequences.len(), 1);
    assert!(sequences[0].len() >= EVALUATED_POSITIONS, "{sequences:?}");

    let evaluated = vec![
        sequences[0][..EVALUATED_POSITIONS].to_vec(),
        sequences[0][..EVALUATED_POSITIONS].to_vec(),
        sequences[0][..3].to_vec(),
    ];
    let tokens = directory.join("tokens.json");
    std::fs::write(&tokens, serde_json::to_vec(&evaluated).unwrap()).unwrap();
    let values = directory.join("logits.bin");
    run_ok(&[
        Path::new("logits"),
        model,
        &tokens,
        &values,
        Path::new("--threads"),
        Path::new("2"),
    ]);

    let header: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("logits.bin.json")).unwrap()).unwrap();
    assert_eq!(
        header["positions"],
        serde_json::json!([EVALUATED_POSITIONS, EVALUATED_POSITIONS, 3])
    );
    let n_vocab = usize::try_from(header["n_vocab"].as_u64().unwrap()).unwrap();
    assert!(n_vocab > 1000);
    let bytes = std::fs::read(&values).unwrap();
    assert_eq!(bytes.len(), (2 * EVALUATED_POSITIONS + 3) * n_vocab * 4);
    let (values, remainder) = bytes.as_chunks::<4>();
    assert!(remainder.is_empty());
    let logits: Vec<f32> = values
        .iter()
        .map(|value| f32::from_le_bytes(*value))
        .collect();
    assert!(logits.iter().all(|value| value.is_finite()));
    let first = EVALUATED_POSITIONS * n_vocab;
    let per_sequence = vec![
        logits[..first].to_vec(),
        logits[first..2 * first].to_vec(),
        logits[2 * first..].to_vec(),
    ];
    (n_vocab, per_sequence)
}

#[test]
fn tokenizes_and_evaluates_every_position() {
    let directory = anet_test_support::private_temp_dir();
    let (n_vocab, logits) = tokenize_and_evaluate(&test_model(), directory.path());

    // Each sequence has a context of its own, so the same ids give the same
    // logits. A shorter batch may take a different the runtime kernel
    // (measured: three positions differ from eight by up to 1.0 in a logit,
    // a KL of 0.008), so the prefix is held to the same most likely token.
    assert_eq!(logits[0], logits[1]);
    for position in 0..3 {
        let row = |values: &[f32]| values[position * n_vocab..(position + 1) * n_vocab].to_vec();
        assert_eq!(
            arg_max(&row(&logits[0])),
            arg_max(&row(&logits[2])),
            "{position}"
        );
    }
}

fn arg_max(values: &[f32]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

#[test]
fn refuses_existing_outputs_and_bad_sequences() {
    let directory = anet_test_support::private_temp_dir();
    let model = test_model();
    let existing = directory.path().join("existing.json");
    std::fs::write(&existing, b"kept").unwrap();
    let texts = directory.path().join("texts.json");
    std::fs::write(&texts, b"[\"a\"]").unwrap();
    let output = run(&[Path::new("tokenize"), &model, &texts, &existing]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("never overwrites"));
    assert_eq!(std::fs::read(&existing).unwrap(), b"kept");

    for (name, sequences, expected) in [
        ("empty.json", "[[]]", "is empty"),
        ("range.json", "[[1, -4]]", "outside the model's vocabulary"),
    ] {
        let tokens = directory.path().join(name);
        std::fs::write(&tokens, sequences).unwrap();
        let values = directory.path().join(format!("{name}.bin"));
        let output = run(&[Path::new("logits"), &model, &tokens, &values]);
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(expected),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!values.exists());
    }
}

#[test]
fn refuses_to_requantize_and_leaves_nothing() {
    let directory = anet_test_support::private_temp_dir();
    let quantized = directory.path().join("requantized.gguf");
    let output = run(&[
        Path::new("quantize"),
        &test_model(),
        &quantized,
        Path::new("--type"),
        Path::new("Q8_0"),
    ]);
    assert!(!output.status.success());
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(message.contains("requantizing"), "{message}");
    assert!(file_names(directory.path()).is_empty());
}

#[test]
fn refuses_importance_matrix_types_and_existing_outputs() {
    let directory = anet_test_support::private_temp_dir();
    let existing = directory.path().join("existing.gguf");
    std::fs::write(&existing, b"kept").unwrap();
    let input = directory.path().join("input.gguf");
    std::fs::write(&input, b"not read").unwrap();

    let output = run(&[
        Path::new("quantize"),
        &input,
        &directory.path().join("new.gguf"),
        Path::new("--type"),
        Path::new("IQ2_XS"),
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("IQ2_XS needs an importance matrix"));

    let output = run(&[
        Path::new("quantize"),
        &input,
        &existing,
        Path::new("--type"),
        Path::new("Q8_0"),
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("never overwrites"));
    assert_eq!(std::fs::read(&existing).unwrap(), b"kept");
    assert_eq!(
        file_names(directory.path()),
        ["existing.gguf", "input.gguf"]
    );
}

#[test]
fn quantizes_an_f16_model_that_then_evaluates() {
    let source = model_from(F16_MODEL_VARIABLE, "an F16 GGUF to quantize");
    let directory = anet_test_support::private_temp_dir();
    let quantized = directory.path().join("model-Q4_K_M.gguf");
    run_ok(&[
        Path::new("quantize"),
        &source,
        &quantized,
        Path::new("--type"),
        Path::new("Q4_K_M"),
    ]);
    let source_size = std::fs::metadata(&source).unwrap().len();
    let quantized_size = std::fs::metadata(&quantized).unwrap().len();
    assert!(
        quantized_size < source_size / 2,
        "{quantized_size} of {source_size}"
    );
    let header = std::fs::read(&quantized).unwrap();
    assert_eq!(&header[..4], b"GGUF");
    tokenize_and_evaluate(&quantized, directory.path());
}
