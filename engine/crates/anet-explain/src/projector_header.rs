//! What a projector's header says, read before anything is reserved or
//! stored (specs/0026, VIS-1; specs/0178, WPM-17 and WPM-22). The runtime
//! fails a whole load on a type it does not know, so the types are checked
//! here, where no runtime has to run.

use crate::errors::ProjectorError;
use anet_gguf::GgufHeader;

const VISION: &str = "vision";
const AUDIO: &str = "audio";

/// The types this release's runtime opens; a test compares them with its
/// own table.
const KNOWN_TYPES: [&str; 53] = [
    "mlp",
    "ldp",
    "ldpv2",
    "resampler",
    "adapter",
    "qwen2vl_merger",
    "qwen2.5vl_merger",
    "qwen3vl_merger",
    "step3vl",
    "gemma3",
    "gemma3nv",
    "gemma3na",
    "gemma4v",
    "gemma4a",
    "gemma4uv",
    "gemma4ua",
    "phi4",
    "idefics3",
    "pixtral",
    "ultravox",
    "internvl",
    "llama4",
    "qwen2a",
    "qwen3a",
    "glma",
    "qwen2.5o",
    "voxtral",
    "meralion",
    "musicflamingo",
    "lfm2",
    "kimivl",
    "paddleocr",
    "lightonocr",
    "cogvlm",
    "janus_pro",
    "dots_ocr",
    "deepseekocr",
    "deepseekocr2",
    "lfm2a",
    "glm4v",
    "youtuvl",
    "yasa2",
    "kimik25",
    "nemotron_v2_vl",
    "exaone4_5",
    "hunyuanvl",
    "minicpmv4_6",
    "granite_speech",
    "mimovl",
    "minimax_m3",
    "granite4_vision",
    "mimo_audio",
    "parakeet",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectorHeader {
    pub tensor_bytes: u64,
    pub projector_type: String,
    /// The output width stated for each encoder that states one.
    output_widths: Vec<u32>,
}

impl ProjectorHeader {
    /// Reads the header of a projector this runtime can open.
    pub fn of(header: &GgufHeader) -> Result<Self, ProjectorError> {
        let architecture =
            header
                .string("general.architecture")?
                .ok_or(ProjectorError::MissingKey {
                    key: "general.architecture",
                })?;
        if architecture != "clip" {
            return Err(ProjectorError::NotClip {
                architecture: architecture.to_string(),
            });
        }
        let mut encoders = Vec::new();
        for encoder in [VISION, AUDIO] {
            if header
                .bool(&format!("clip.has_{encoder}_encoder"))?
                .unwrap_or(false)
            {
                encoders.push(encoder);
            }
        }
        if encoders.is_empty() {
            return Err(ProjectorError::NoEncoder);
        }
        let mut types = Vec::with_capacity(encoders.len());
        let mut output_widths = Vec::new();
        for encoder in encoders {
            types.push(type_of(header, encoder)?);
            output_widths.extend(header.u32(&format!("clip.{encoder}.projection_dim"))?);
        }
        let mut tensor_bytes = 0u64;
        for tensor in &header.tensors {
            tensor_bytes = tensor_bytes
                .saturating_add(anet_gguf::tensor_bytes(tensor.anet_type, &tensor.dims)?);
        }
        Ok(Self {
            tensor_bytes,
            projector_type: types.swap_remove(0),
            output_widths,
        })
    }

    /// Whether the header states an output of `embedding_length`. Some types
    /// count their width another way, so a "no" is no proof against a pair.
    pub fn states_width(&self, embedding_length: u32) -> bool {
        self.output_widths.contains(&embedding_length)
    }
}

/// Older projectors name one type under `clip`, newer ones one under each
/// encoder they carry; the runtime takes an empty name for none.
fn type_of(header: &GgufHeader, encoder: &str) -> Result<String, ProjectorError> {
    for key in [
        "clip.projector_type".to_string(),
        format!("clip.{encoder}.projector_type"),
    ] {
        match header.string(&key)? {
            None | Some("") => {}
            Some(known) if KNOWN_TYPES.contains(&known) => return Ok(known.to_string()),
            Some(unknown) => {
                return Err(ProjectorError::UnknownType {
                    projector_type: unknown.to_string(),
                });
            }
        }
    }
    Err(ProjectorError::MissingKey {
        key: "clip.projector_type (or clip.vision.projector_type, clip.audio.projector_type)",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_gguf::MetadataValue;
    use std::collections::BTreeMap;

    fn header(entries: &[(&str, MetadataValue)]) -> GgufHeader {
        let mut metadata = BTreeMap::from([(
            "general.architecture".to_string(),
            MetadataValue::String("clip".to_string()),
        )]);
        for (key, value) in entries {
            metadata.insert(key.to_string(), value.clone());
        }
        GgufHeader {
            metadata,
            version: 3,
            alignment: 32,
            tensors: Vec::new(),
            data_offset: 0,
            data_size: 0,
        }
    }

    fn text(value: &str) -> MetadataValue {
        MetadataValue::String(value.to_string())
    }

    #[test]
    fn the_known_types_are_the_runtimes_own() {
        let table = include_str!("../../../runtime/lm-sys/native/tools/mtmd/clip-impl.h");
        let (_, table) = table.split_once("PROJECTOR_TYPE_NAMES = {").unwrap();
        let (table, _) = table.split_once("};").unwrap();
        let named: Vec<&str> = table
            .lines()
            .filter_map(|line| line.split('"').nth(1))
            .collect();
        assert_eq!(named, KNOWN_TYPES);
    }

    #[test]
    fn each_encoders_type_is_checked() {
        let both = [
            ("clip.has_vision_encoder", MetadataValue::Bool(true)),
            ("clip.has_audio_encoder", MetadataValue::Bool(true)),
            ("clip.vision.projector_type", text("gemma4v")),
        ];
        let with_audio = |name: &str| {
            let mut entries = both.to_vec();
            entries.push(("clip.audio.projector_type", text(name)));
            ProjectorHeader::of(&header(&entries))
        };
        assert_eq!(with_audio("gemma4a").unwrap().projector_type, "gemma4v");
        let error = with_audio("lfm3a").unwrap_err();
        assert!(
            matches!(error, ProjectorError::UnknownType { .. }),
            "{error}"
        );
        assert!(ProjectorHeader::of(&header(&both)).is_err());
        assert!(matches!(
            ProjectorHeader::of(&header(&[("clip.projector_type", text("mlp"))])),
            Err(ProjectorError::NoEncoder)
        ));
    }

    #[test]
    fn a_stated_width_is_found_for_either_encoder() {
        let read = ProjectorHeader::of(&header(&[
            ("clip.has_audio_encoder", MetadataValue::Bool(true)),
            ("clip.projector_type", text("ultravox")),
            ("clip.audio.projection_dim", MetadataValue::U32(2048)),
        ]))
        .unwrap();
        assert!(read.states_width(2048) && !read.states_width(4096));
    }
}
