//! The start of a small projector file, and the file itself, as tests
//! write them: the settings and the shapes of the tensors a type needs, and
//! weights that are all zero (specs/0203).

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
pub struct SmallProjector {
    settings: Vec<(String, Setting)>,
    tensors: Vec<(String, Vec<u64>)>,
}

impl SmallProjector {
    /// A plain vision projector, the oldest type the runtime opens: a small
    /// image encoder and two layers that bring its rows to `text_width`.
    pub fn plain(text_width: u64, encoder_width: u64, layers: u32) -> Self {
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
        SmallProjector {
            settings: settings
                .into_iter()
                .map(|(key, setting)| (key.to_string(), setting))
                .collect(),
            tensors,
        }
    }
}

impl SmallProjector {
    pub fn without_tensor(mut self, name: &str) -> Self {
        self.tensors.retain(|(tensor, _)| tensor != name);
        self
    }

    /// Gives one tensor another shape, which the runtime notices only when
    /// it plans the graph: it then ends its process.
    pub fn with_shape(mut self, name: &str, shape: &[u64]) -> Self {
        for (tensor, old) in &mut self.tensors {
            if tensor == name {
                *old = shape.to_vec();
            }
        }
        self
    }

    /// Names another type and leaves the rest.
    pub fn with_type(mut self, projector_type: &'static str) -> Self {
        for (key, setting) in &mut self.settings {
            if key == "clip.projector_type" {
                *setting = Setting::Text(projector_type);
            }
        }
        self
    }

    pub fn tensor_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .map(|(_, shape)| {
                (shape.iter().product::<u64>() * FLOAT_BYTES).next_multiple_of(ALIGNMENT)
            })
            .sum()
    }

    /// The length of the file the header is the start of.
    pub fn file_bytes(&self) -> u64 {
        self.header_bytes().len() as u64 + self.tensor_bytes()
    }

    /// The whole file, every weight zero.
    pub fn whole_file(&self) -> Vec<u8> {
        let mut file = self.header_bytes();
        file.resize(file.len() + self.tensor_bytes() as usize, 0);
        file
    }

    pub fn header_bytes(&self) -> Vec<u8> {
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
