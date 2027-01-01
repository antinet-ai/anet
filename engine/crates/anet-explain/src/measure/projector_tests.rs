use anet_gguf::HeaderFile;
use anet_test_support::projectors::SmallProjector;

use super::*;
use crate::small_models::{headers, whole_files};

/// The small model's header and the width of its embeddings.
fn small_model() -> (Vec<HeaderFile>, u64) {
    let header = headers().dense;
    let architecture = header
        .string("general.architecture")
        .unwrap()
        .unwrap()
        .to_string();
    let width = header
        .u32(&format!("{architecture}.embedding_length"))
        .unwrap()
        .unwrap();
    (header.files, u64::from(width))
}

/// The start of the projector's file, as a pull reads it.
fn header(projector: &SmallProjector) -> HeaderFile {
    HeaderFile::new(projector.header_bytes(), projector.file_bytes())
}

fn question(projector: HeaderFile) -> ProjectorQuestion {
    ProjectorQuestion {
        model: small_model().0,
        projector,
        threads: 2,
    }
}

fn refusal(projector: HeaderFile) -> String {
    match set_up_projector(&question(projector)) {
        Err(ProjectorRefusal::Projector(reason)) => reason,
        other => panic!("the projector was not refused: {other:?}"),
    }
}

#[test]
fn a_projector_that_fits_its_model_is_set_up_from_its_header() {
    let (_, width) = small_model();
    let projector = SmallProjector::plain(width, 8, 2);
    let memory = set_up_projector(&question(header(&projector))).unwrap();
    assert_eq!(memory.weights, projector.tensor_bytes());
    assert!(memory.compute > 0, "{memory:?}");
    assert_eq!(memory.output, 0);
}

/// The projector opened as a load opens it, beside the small model with its
/// weights.
fn really_opened(projector: &SmallProjector, threads: i32) -> ProjectorMemory {
    let folder = anet_test_support::private_temp_dir_in(&std::env::temp_dir());
    let model_path = folder.path().join("model.gguf");
    let (_, model_file) = whole_files().remove(0);
    std::fs::write(&model_path, model_file).unwrap();
    let projector_path = folder.path().join("mmproj.gguf");
    std::fs::write(&projector_path, projector.whole_file()).unwrap();
    let parameters = LmModelParams::default()
        .with_devices(&[])
        .unwrap()
        .with_n_gpu_layers(0)
        .with_use_mmap(false);
    let model = LmModel::load_from_file(&LM_BACKEND, &model_path, &parameters).unwrap();
    let context = anet_lm::mtmd::MtmdContext::init_from_file(
        projector_path.to_str().unwrap(),
        &model,
        &projector_parameters(threads),
    )
    .unwrap();
    let memory = context.memory();
    ProjectorMemory {
        weights: memory.weights_bytes,
        compute: memory.compute_bytes,
        output: memory.output_bytes,
    }
}

#[test]
fn a_set_up_from_the_header_tells_what_a_real_open_holds() {
    let (_, width) = small_model();
    for (encoder_width, layers) in [(8, 2), (64, 4)] {
        let projector = SmallProjector::plain(width, encoder_width, layers);
        let asked = question(header(&projector));
        let threads = i32::try_from(asked.threads).unwrap();
        assert_eq!(
            set_up_projector(&asked).unwrap(),
            really_opened(&projector, threads),
            "an encoder {encoder_width} wide with {layers} layers"
        );
    }
}

#[test]
fn weights_of_many_gigabytes_are_counted_and_not_set_aside() {
    const MOST_HELD_BYTES: u64 = 256 << 20;
    let (_, width) = small_model();
    let projector = SmallProjector::plain(width, 16_384, 24);
    assert!(projector.tensor_bytes() > 64 << 30);
    let held_before = anet_host::private_memory_bytes().unwrap();
    let memory = set_up_projector(&question(header(&projector))).unwrap();
    let held_after = anet_host::private_memory_bytes().unwrap();
    assert_eq!(memory.weights, projector.tensor_bytes());
    assert!(
        held_after.saturating_sub(held_before) < MOST_HELD_BYTES,
        "{held_before} bytes before, {held_after} after"
    );
}

#[test]
fn a_projector_of_another_width_is_refused_in_the_runtimes_words() {
    let (_, width) = small_model();
    let reason = refusal(header(&SmallProjector::plain(width + 8, 8, 2)));
    assert!(
        reason.starts_with("mismatch between text model") && !reason.contains('\n'),
        "{reason}"
    );
}

#[test]
fn a_projector_without_a_tensor_it_needs_is_refused_by_the_tensors_name() {
    let (_, width) = small_model();
    let projector = SmallProjector::plain(width, 8, 2).without_tensor("mm.2.weight");
    assert_eq!(
        refusal(header(&projector)),
        "unable to find tensor mm.2.weight"
    );
}

#[test]
fn a_file_that_ends_before_its_tensors_do_is_refused() {
    let (_, width) = small_model();
    let projector = SmallProjector::plain(width, 8, 2);
    let reason = refusal(HeaderFile::new(
        projector.header_bytes(),
        projector.file_bytes() - 1,
    ));
    assert!(
        reason.contains("lies beyond the end of the file"),
        "{reason}"
    );
}

#[test]
fn what_is_no_header_is_refused() {
    let reason = refusal(HeaderFile::new(b"GGUF and nothing more".to_vec(), 21));
    assert_eq!(reason, "failed to read the header of the mmproj model");
}

#[test]
fn a_model_that_cannot_be_set_up_is_told_apart_from_its_projector() {
    let (_, width) = small_model();
    let asked = ProjectorQuestion {
        model: vec![HeaderFile::new(b"GGUF and nothing more".to_vec(), 21)],
        projector: header(&SmallProjector::plain(width, 8, 2)),
        threads: 2,
    };
    assert_eq!(set_up_projector(&asked), Err(ProjectorRefusal::Model));
}

#[test]
fn a_projector_asked_of_by_itself_is_not_held_to_a_models_width() {
    let (_, width) = small_model();
    let projector = SmallProjector::plain(width + 8, 8, 2);
    let alone = ProjectorQuestion {
        model: Vec::new(),
        ..question(header(&projector))
    };
    let memory = set_up_projector(&alone).unwrap();
    assert_eq!(memory.weights, projector.tensor_bytes());
    let mut sent = Vec::new();
    write_projector_question(&mut sent, &alone).unwrap();
    assert_eq!(
        read_projector_question(&mut sent.as_slice()).unwrap(),
        alone
    );
}

#[test]
fn a_question_and_its_answer_cross_unchanged() {
    let (_, width) = small_model();
    for projector in [
        SmallProjector::plain(width, 8, 2),
        SmallProjector::plain(width, 8, 2).without_tensor("mm.0.bias"),
    ] {
        let asked = question(header(&projector));
        let mut sent = Vec::new();
        write_projector_question(&mut sent, &asked).unwrap();
        let received = read_projector_question(&mut sent.as_slice()).unwrap();
        assert_eq!(received, asked);
        let mut answered = Vec::new();
        write_projector_answer(&mut answered, &received).unwrap();
        assert_eq!(
            read_projector_answer(&answered),
            Ok(set_up_projector(&asked))
        );
    }
}

#[test]
fn a_question_cut_short_or_too_large_is_refused() {
    let (_, width) = small_model();
    let asked = question(header(&SmallProjector::plain(width, 8, 2)));
    let mut sent = Vec::new();
    write_projector_question(&mut sent, &asked).unwrap();
    assert!(read_projector_question(&mut &sent[..sent.len() - 1]).is_err());
    assert!(read_projector_question(&mut &sent[..3]).is_err());
    assert!(read_projector_question(&mut u32::MAX.to_le_bytes().as_slice()).is_err());
    assert!(read_projector_answer(b"no answer").is_err());
}
