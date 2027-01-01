use anet_gguf::HeaderFile;

use super::*;
use crate::small_models::{headers, whole_files};

const ALIGNMENT: u64 = 32;
const FLOAT_BYTES: u64 = 4;

enum Setting {
    Text(&'static str),
    Number(u32),
    Float(f32),
    Truth(bool),
    Floats(Vec<f32>),
}

/// The start of a projector file: its settings and the shapes of its
/// tensors, with no data after them.
struct ProjectorStart {
    settings: Vec<(String, Setting)>,
    tensors: Vec<(String, Vec<u64>)>,
}

/// A plain vision projector, the oldest type the runtime opens: a small
/// image encoder and two layers that bring its rows to `text_width`.
fn plain_projector(text_width: u64, encoder_width: u64, layers: u32) -> ProjectorStart {
    const IMAGE: u32 = 28;
    const PATCH: u32 = 14;
    let feed_forward = encoder_width * 4;
    let positions = u64::from((IMAGE / PATCH).pow(2) + 1);
    let settings = vec![
        ("general.architecture", Setting::Text("clip")),
        ("clip.projector_type", Setting::Text("mlp")),
        ("clip.has_vision_encoder", Setting::Truth(true)),
        ("clip.use_gelu", Setting::Truth(true)),
        (
            "clip.vision.embedding_length",
            Setting::Number(encoder_width as u32),
        ),
        ("clip.vision.attention.head_count", Setting::Number(2)),
        (
            "clip.vision.feed_forward_length",
            Setting::Number(feed_forward as u32),
        ),
        ("clip.vision.block_count", Setting::Number(layers)),
        (
            "clip.vision.projection_dim",
            Setting::Number(text_width as u32),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon",
            Setting::Float(1e-5),
        ),
        ("clip.vision.image_size", Setting::Number(IMAGE)),
        ("clip.vision.patch_size", Setting::Number(PATCH)),
        ("clip.vision.image_mean", Setting::Floats(vec![0.5; 3])),
        ("clip.vision.image_std", Setting::Floats(vec![0.5; 3])),
    ];
    let mut tensors = vec![
        ("v.class_embd".to_string(), vec![encoder_width]),
        (
            "v.patch_embd.weight".to_string(),
            vec![u64::from(PATCH), u64::from(PATCH), 3, encoder_width],
        ),
        (
            "v.position_embd.weight".to_string(),
            vec![encoder_width, positions],
        ),
        ("v.pre_ln.weight".to_string(), vec![encoder_width]),
        ("v.pre_ln.bias".to_string(), vec![encoder_width]),
        ("mm.0.weight".to_string(), vec![encoder_width, text_width]),
        ("mm.0.bias".to_string(), vec![text_width]),
        ("mm.2.weight".to_string(), vec![text_width, text_width]),
        ("mm.2.bias".to_string(), vec![text_width]),
    ];
    for layer in 0..layers {
        for part in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            tensors.push((
                format!("v.blk.{layer}.{part}.weight"),
                vec![encoder_width, encoder_width],
            ));
            tensors.push((format!("v.blk.{layer}.{part}.bias"), vec![encoder_width]));
        }
        for norm in ["ln1", "ln2"] {
            tensors.push((format!("v.blk.{layer}.{norm}.weight"), vec![encoder_width]));
            tensors.push((format!("v.blk.{layer}.{norm}.bias"), vec![encoder_width]));
        }
        tensors.push((
            format!("v.blk.{layer}.ffn_up.weight"),
            vec![encoder_width, feed_forward],
        ));
        tensors.push((format!("v.blk.{layer}.ffn_up.bias"), vec![feed_forward]));
        tensors.push((
            format!("v.blk.{layer}.ffn_down.weight"),
            vec![feed_forward, encoder_width],
        ));
        tensors.push((format!("v.blk.{layer}.ffn_down.bias"), vec![encoder_width]));
    }
    ProjectorStart {
        settings: settings
            .into_iter()
            .map(|(key, setting)| (key.to_string(), setting))
            .collect(),
        tensors,
    }
}

impl ProjectorStart {
    fn without_tensor(mut self, name: &str) -> Self {
        self.tensors.retain(|(tensor, _)| tensor != name);
        self
    }

    fn tensor_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .map(|(_, shape)| {
                (shape.iter().product::<u64>() * FLOAT_BYTES).next_multiple_of(ALIGNMENT)
            })
            .sum()
    }

    /// The header, and the length of the file it would be the start of.
    fn header(&self) -> HeaderFile {
        let header = self.header_bytes();
        let file_bytes = header.len() as u64 + self.tensor_bytes();
        HeaderFile::new(header, file_bytes)
    }

    /// The header of a file that ends `missing` bytes before its last
    /// tensor does.
    fn header_of_a_file_cut_short_by(&self, missing: u64) -> HeaderFile {
        let header = self.header_bytes();
        let file_bytes = header.len() as u64 + self.tensor_bytes() - missing;
        HeaderFile::new(header, file_bytes)
    }

    /// The whole file, every weight zero.
    fn whole_file(&self) -> Vec<u8> {
        let mut file = self.header_bytes();
        file.resize(file.len() + self.tensor_bytes() as usize, 0);
        file
    }

    fn header_bytes(&self) -> Vec<u8> {
        const VERSION: u32 = 3;
        const FLOAT_TENSOR: u32 = 0;
        let text = |out: &mut Vec<u8>, text: &str| {
            out.extend((text.len() as u64).to_le_bytes());
            out.extend(text.as_bytes());
        };
        let mut out = b"GGUF".to_vec();
        out.extend(VERSION.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.settings.len() as u64).to_le_bytes());
        for (key, setting) in &self.settings {
            text(&mut out, key);
            match setting {
                Setting::Number(number) => {
                    out.extend(4u32.to_le_bytes());
                    out.extend(number.to_le_bytes());
                }
                Setting::Float(number) => {
                    out.extend(6u32.to_le_bytes());
                    out.extend(number.to_le_bytes());
                }
                Setting::Truth(truth) => {
                    out.extend(7u32.to_le_bytes());
                    out.push(u8::from(*truth));
                }
                Setting::Text(value) => {
                    out.extend(8u32.to_le_bytes());
                    text(&mut out, value);
                }
                Setting::Floats(numbers) => {
                    out.extend(9u32.to_le_bytes());
                    out.extend(6u32.to_le_bytes());
                    out.extend((numbers.len() as u64).to_le_bytes());
                    for number in numbers {
                        out.extend(number.to_le_bytes());
                    }
                }
            }
        }
        let mut offset = 0u64;
        for (name, shape) in &self.tensors {
            text(&mut out, name);
            out.extend((shape.len() as u32).to_le_bytes());
            for length in shape {
                out.extend(length.to_le_bytes());
            }
            out.extend(FLOAT_TENSOR.to_le_bytes());
            out.extend(offset.to_le_bytes());
            offset += (shape.iter().product::<u64>() * FLOAT_BYTES).next_multiple_of(ALIGNMENT);
        }
        out.resize(out.len().next_multiple_of(ALIGNMENT as usize), 0);
        out
    }
}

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
    let projector = plain_projector(width, 8, 2);
    let memory = set_up_projector(&question(projector.header())).unwrap();
    assert_eq!(memory.weights, projector.tensor_bytes());
    assert!(memory.compute > 0, "{memory:?}");
    assert_eq!(memory.output, 0);
}

/// The projector opened as a load opens it, beside the small model with its
/// weights.
fn really_opened(projector: &ProjectorStart, threads: i32) -> ProjectorMemory {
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
        let projector = plain_projector(width, encoder_width, layers);
        let asked = question(projector.header());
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
    let projector = plain_projector(width, 16_384, 24);
    assert!(projector.tensor_bytes() > 64 << 30);
    let held_before = anet_host::private_memory_bytes().unwrap();
    let memory = set_up_projector(&question(projector.header())).unwrap();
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
    let reason = refusal(plain_projector(width + 8, 8, 2).header());
    assert!(
        reason.starts_with("mismatch between text model") && !reason.contains('\n'),
        "{reason}"
    );
}

#[test]
fn a_projector_without_a_tensor_it_needs_is_refused_by_the_tensors_name() {
    let (_, width) = small_model();
    let projector = plain_projector(width, 8, 2).without_tensor("mm.2.weight");
    assert_eq!(
        refusal(projector.header()),
        "unable to find tensor mm.2.weight"
    );
}

#[test]
fn a_file_that_ends_before_its_tensors_do_is_refused() {
    let (_, width) = small_model();
    let projector = plain_projector(width, 8, 2);
    let reason = refusal(projector.header_of_a_file_cut_short_by(1));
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
        projector: plain_projector(width, 8, 2).header(),
        threads: 2,
    };
    assert_eq!(set_up_projector(&asked), Err(ProjectorRefusal::Model));
}

#[test]
fn a_question_and_its_answer_cross_unchanged() {
    let (_, width) = small_model();
    for projector in [
        plain_projector(width, 8, 2),
        plain_projector(width, 8, 2).without_tensor("mm.0.bias"),
    ] {
        let asked = question(projector.header());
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
fn a_question_cut_short_too_large_or_without_a_model_is_refused() {
    let (_, width) = small_model();
    let asked = question(plain_projector(width, 8, 2).header());
    let mut sent = Vec::new();
    write_projector_question(&mut sent, &asked).unwrap();
    assert!(read_projector_question(&mut &sent[..sent.len() - 1]).is_err());
    assert!(read_projector_question(&mut &sent[..3]).is_err());
    assert!(read_projector_question(&mut u32::MAX.to_le_bytes().as_slice()).is_err());
    let without_model = ProjectorQuestion {
        model: Vec::new(),
        ..asked
    };
    let mut sent = Vec::new();
    write_projector_question(&mut sent, &without_model).unwrap();
    assert!(read_projector_question(&mut sent.as_slice()).is_err());
    assert!(read_projector_answer(b"no answer").is_err());
}
