use super::*;
use anet_explain::measure::Measurement;
use anet_test_support::{private_temp_dir_in, write_gguf_header};

/// Measures in the test's own process, which a header that a test wrote
/// cannot end.
struct Here;

impl Measurer for Here {
    fn measure(&self, question: &Question) -> Result<Measurement, MeasureError> {
        anet_explain::measure::measure(question)
    }
}

fn listed_as(label: &str, place: &Path) -> Listed {
    Listed {
        label: label.to_string(),
        reference: format!("{LOCAL_PREFIX}{}", place.display()),
    }
}

fn run_record() -> RunRecord {
    RunRecord {
        recorded_at: "a day".to_string(),
        engine_commit: "a commit".to_string(),
        runtime: "a runtime".to_string(),
        os: "an os".to_string(),
        architecture: "a processor".to_string(),
        threads: 2,
    }
}

#[test]
fn a_list_names_a_model_on_each_line() {
    let read = listed(
        "# the families\n\nQwen3 0.6B | hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0\n  At hand|file:/models/a  \n",
    )
    .unwrap();
    assert_eq!(
        read,
        [
            Listed {
                label: "Qwen3 0.6B".to_string(),
                reference: "hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0".to_string(),
            },
            Listed {
                label: "At hand".to_string(),
                reference: "file:/models/a".to_string(),
            },
        ]
    );
    assert!(matches!(
        listed("only a label"),
        Err(CoverageError::Usage(_))
    ));
}

/// FAM-6: a file the runtime cannot set up is recorded with the runtime's
/// reason, and the run goes on.
#[test]
fn a_model_the_runtime_does_not_know_is_recorded_with_its_reason() {
    let folder = private_temp_dir_in(&std::env::temp_dir());
    let file = folder.path().join("unknown.gguf");
    write_gguf_header(
        &file,
        "no-such-layout",
        &[
            ("no-such-layout.context_length", 4_096),
            ("no-such-layout.block_count", 2),
            ("no-such-layout.embedding_length", 64),
            ("no-such-layout.vocab_size", 300),
        ],
    );
    let model = listed_as("Unknown 1B", folder.path());
    let (record, _) = record_of(&model, local_headers(folder.path()), &Here, 2);
    assert_eq!(record.architecture.as_deref(), Some("no-such-layout"));
    assert_eq!(record.not_read, None);
    assert_eq!(record.files.len(), 1);
    assert_eq!(record.files[0].name, "unknown.gguf");
    assert_eq!(record.files[0].header_bytes, record.files[0].file_bytes);
    let Some(RuntimeAnswer::Refused { reason }) = &record.runtime else {
        panic!("{:?}", record.runtime);
    };
    assert_eq!(reason, "unknown model architecture: 'no-such-layout'");
    let row = table(&run_record(), &[record]);
    assert!(
        row.contains(
            "| Unknown 1B | `no-such-layout` | 1 | 0.0 GB | 0.0 MB | refused: unknown model \
             architecture: 'no-such-layout' |  |  | refuses it for the runtime's reason |"
        ),
        "{row}"
    );
}

#[test]
fn a_place_without_a_model_is_recorded_as_not_read() {
    let folder = private_temp_dir_in(&std::env::temp_dir());
    let model = listed_as("Nothing", folder.path());
    let (record, _) = record_of(&model, local_headers(folder.path()), &Here, 2);
    assert!(record.runtime.is_none());
    let reason = record.not_read.as_deref().expect("a reason");
    assert!(reason.ends_with("holds no .gguf file"), "{reason}");
    assert!(table(&run_record(), &[record]).contains("| not read: "));
}

#[test]
fn a_record_is_filed_under_its_label() {
    assert_eq!(
        file_stem("Qwen4 35B-A3B (2 parts)"),
        "qwen4-35b-a3b-2-parts"
    );
    assert_eq!(file_stem("GLM-5.3 Flash"), "glm-5.3-flash");
}

/// What was read is kept as files that read the same again, with nothing
/// behind the header.
#[test]
fn kept_headers_read_again_as_the_files_they_came_from() {
    let folder = private_temp_dir_in(&std::env::temp_dir());
    let source = folder.path().join("source");
    std::fs::create_dir(&source).unwrap();
    write_gguf_header(&source.join("model.gguf"), "no-such-layout", &[("a.b", 1)]);
    let read = local_headers(&source).unwrap();
    let kept = folder.path().join("kept");
    let reference = keep_headers(&kept, &read).unwrap();
    let place = reference
        .strip_prefix(LOCAL_PREFIX)
        .expect("a local reference");
    let again = local_headers(Path::new(place)).unwrap();
    assert_eq!(again.len(), 1);
    assert_eq!(again[0].0, "00000-model.gguf");
    assert_eq!(again[0].1.metadata, read[0].1.metadata);
    assert_eq!(
        again[0].1.files[0].file_bytes(),
        read[0].1.files[0].file_bytes()
    );
}

#[test]
fn a_models_template_is_written_beside_its_record() {
    let folder = private_temp_dir_in(&std::env::temp_dir());
    write_gguf_header(&folder.path().join("model.gguf"), "no-such-layout", &[]);
    let (_, mut header) = local_headers(folder.path()).unwrap().remove(0);
    write_template(folder.path(), "plain", &header).unwrap();
    assert!(!folder.path().join(TEMPLATES_FOLDER).exists());
    header.metadata.insert(
        CHAT_TEMPLATE_KEY.to_string(),
        anet_gguf::MetadataValue::String("{{ messages }}".to_string()),
    );
    write_template(folder.path(), "plain", &header).unwrap();
    let written = folder.path().join(TEMPLATES_FOLDER).join("plain.jinja");
    assert_eq!(std::fs::read_to_string(written).unwrap(), "{{ messages }}");
}
