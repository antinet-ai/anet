//! Small language models with random weights, written by the tests that need
//! an attention layout no file on the test machine has (specs/0173). Their
//! answers mean nothing; what one step computes from another can still be
//! compared number by number.

use std::path::Path;
use std::sync::{Arc, LazyLock};

use anet_gguf::GgufHeader;

use crate::llm::{ComputeDevice, Model};
use crate::test_utils;

pub const SMALL_WINDOW: u32 = 128;
const CONTEXT_LENGTH: u32 = 16_384;
const EMBEDDING: u64 = 64;
const HEAD: u64 = 64;
const FEED_FORWARD: u64 = 96;
const LAYERS: u32 = 4;
const CONVOLUTION_LENGTH: u32 = 3;

const NORMAL_TOKEN: i32 = 1;
const UNKNOWN_TOKEN: i32 = 2;
const CONTROL_TOKEN: i32 = 3;
const BYTE_TOKEN: i32 = 6;

const CHAT_TEMPLATE: &str = "{% for message in messages %}{{ message['role'] }}: \
{{ message['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}";

enum Value {
    Text(String),
    Unsigned(u32),
    Float(f32),
    Texts(Vec<String>),
    Integers(Vec<i32>),
    Floats(Vec<f32>),
}

struct Tensor {
    name: String,
    shape: Vec<u64>,
    values: Vec<f32>,
}

/// xorshift64*, so every machine writes the same file.
struct Random(u64);

impl Random {
    fn next_unit(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        bits as f32 / (1u64 << 24) as f32
    }

    /// Values with a standard deviation of `spread`.
    fn values(&mut self, count: u64, spread: f32) -> Vec<f32> {
        (0..count)
            .map(|_| (self.next_unit() * 2.0 - 1.0) * spread * 3f32.sqrt())
            .collect()
    }
}

struct SmallModel {
    values: Vec<(String, Value)>,
    tensors: Vec<Tensor>,
    random: Random,
}

impl SmallModel {
    fn new(architecture: &str) -> Self {
        let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
        let mut token_types = vec![UNKNOWN_TOKEN, CONTROL_TOKEN, CONTROL_TOKEN];
        for byte in 0..=255u8 {
            tokens.push(format!("<0x{byte:02X}>"));
            token_types.push(BYTE_TOKEN);
        }
        tokens.push("\u{2581}".to_string());
        token_types.push(NORMAL_TOKEN);
        for letter in b'!'..=b'~' {
            tokens.push(char::from(letter).to_string());
            token_types.push(NORMAL_TOKEN);
        }
        let scores = vec![0.0; tokens.len()];
        let vocabulary = tokens.len() as u64;
        let key = |name: &str| format!("{architecture}.{name}");
        let values = vec![
            (
                "general.architecture".to_string(),
                Value::Text(architecture.to_string()),
            ),
            (key("context_length"), Value::Unsigned(CONTEXT_LENGTH)),
            (key("embedding_length"), Value::Unsigned(EMBEDDING as u32)),
            (key("block_count"), Value::Unsigned(LAYERS)),
            (
                key("feed_forward_length"),
                Value::Unsigned(FEED_FORWARD as u32),
            ),
            (
                key("attention.layer_norm_rms_epsilon"),
                Value::Float(1.0e-6),
            ),
            (
                key("attention.sliding_window"),
                Value::Unsigned(SMALL_WINDOW),
            ),
            (key("rope.freq_base"), Value::Float(10_000.0)),
            (key("vocab_size"), Value::Unsigned(vocabulary as u32)),
            (
                "tokenizer.ggml.model".to_string(),
                Value::Text("llama".to_string()),
            ),
            ("tokenizer.ggml.tokens".to_string(), Value::Texts(tokens)),
            ("tokenizer.ggml.scores".to_string(), Value::Floats(scores)),
            (
                "tokenizer.ggml.token_type".to_string(),
                Value::Integers(token_types),
            ),
            (
                "tokenizer.ggml.bos_token_id".to_string(),
                Value::Unsigned(1),
            ),
            (
                "tokenizer.ggml.eos_token_id".to_string(),
                Value::Unsigned(2),
            ),
            (
                "tokenizer.chat_template".to_string(),
                Value::Text(CHAT_TEMPLATE.to_string()),
            ),
        ];
        let mut model = Self {
            values,
            tensors: Vec::new(),
            random: Random(0x0173_0173_0173_0173),
        };
        model.matrix("token_embd.weight", &[EMBEDDING, vocabulary]);
        model
    }

    fn matrix(&mut self, name: &str, shape: &[u64]) {
        let count = shape.iter().product();
        let spread = 1.0 / (shape[0] as f32).sqrt();
        let values = self.random.values(count, spread);
        self.tensors.push(Tensor {
            name: name.to_string(),
            shape: shape.to_vec(),
            values,
        });
    }

    fn norm(&mut self, name: &str, length: u64) {
        self.tensors.push(Tensor {
            name: name.to_string(),
            shape: vec![length],
            values: vec![1.0; length as usize],
        });
    }

    fn attention(&mut self, layer: u32, heads: u64) {
        for part in ["attn_q", "attn_k", "attn_v"] {
            let heads = if part == "attn_q" { heads } else { 1 };
            self.matrix(
                &format!("blk.{layer}.{part}.weight"),
                &[EMBEDDING, HEAD * heads],
            );
        }
        self.matrix(
            &format!("blk.{layer}.attn_output.weight"),
            &[HEAD * heads, EMBEDDING],
        );
        self.norm(&format!("blk.{layer}.attn_q_norm.weight"), HEAD);
        self.norm(&format!("blk.{layer}.attn_k_norm.weight"), HEAD);
    }

    fn feed_forward(&mut self, layer: u32) {
        self.norm(&format!("blk.{layer}.ffn_norm.weight"), EMBEDDING);
        for part in ["ffn_gate", "ffn_up"] {
            self.matrix(
                &format!("blk.{layer}.{part}.weight"),
                &[EMBEDDING, FEED_FORWARD],
            );
        }
        self.matrix(
            &format!("blk.{layer}.ffn_down.weight"),
            &[FEED_FORWARD, EMBEDDING],
        );
    }

    /// Every second layer attends to the window only, the others to the
    /// whole context.
    fn with_window_and_full_layers() -> Self {
        const HEADS: u64 = 2;
        let mut model = Self::new("gemma3");
        for (name, value) in [
            ("attention.head_count", HEADS as u32),
            ("attention.head_count_kv", 1),
            ("attention.key_length", HEAD as u32),
            ("attention.value_length", HEAD as u32),
            ("attention.sliding_window_pattern", 2),
        ] {
            model
                .values
                .push((format!("gemma3.{name}"), Value::Unsigned(value)));
        }
        for layer in 0..LAYERS {
            model.norm(&format!("blk.{layer}.attn_norm.weight"), EMBEDDING);
            model.attention(layer, HEADS);
            model.norm(
                &format!("blk.{layer}.post_attention_norm.weight"),
                EMBEDDING,
            );
            model.feed_forward(layer);
            model.norm(&format!("blk.{layer}.post_ffw_norm.weight"), EMBEDDING);
        }
        model.norm("output_norm.weight", EMBEDDING);
        model
    }

    /// Layers with a recurrent state and layers that attend to the window
    /// take turns.
    fn with_window_and_recurrent_layers() -> Self {
        let mut model = Self::new("lfm2");
        let is_recurrent = |layer: u32| layer.is_multiple_of(2);
        model.values.push((
            "lfm2.attention.head_count".to_string(),
            Value::Unsigned((EMBEDDING / HEAD) as u32),
        ));
        model.values.push((
            "lfm2.attention.head_count_kv".to_string(),
            Value::Integers(
                (0..LAYERS)
                    .map(|layer| i32::from(!is_recurrent(layer)))
                    .collect(),
            ),
        ));
        model.values.push((
            "lfm2.shortconv.l_cache".to_string(),
            Value::Unsigned(CONVOLUTION_LENGTH),
        ));
        for layer in 0..LAYERS {
            model.norm(&format!("blk.{layer}.attn_norm.weight"), EMBEDDING);
            if is_recurrent(layer) {
                model.matrix(
                    &format!("blk.{layer}.shortconv.conv.weight"),
                    &[u64::from(CONVOLUTION_LENGTH), EMBEDDING],
                );
                model.matrix(
                    &format!("blk.{layer}.shortconv.in_proj.weight"),
                    &[EMBEDDING, 3 * EMBEDDING],
                );
                model.matrix(
                    &format!("blk.{layer}.shortconv.out_proj.weight"),
                    &[EMBEDDING, EMBEDDING],
                );
            } else {
                model.attention(layer, EMBEDDING / HEAD);
            }
            model.feed_forward(layer);
        }
        model.norm("token_embd_norm.weight", EMBEDDING);
        model
    }

    /// As [`Self::with_window_and_full_layers`], with a mixture of experts
    /// in every layer and an output weight of its own.
    fn with_window_and_experts() -> Self {
        const HEADS: u64 = 2;
        const EXPERTS: u64 = 4;
        let mut model = Self::new("gpt-oss");
        for (name, value) in [
            ("attention.head_count", HEADS as u32),
            ("attention.head_count_kv", 1),
            ("attention.key_length", HEAD as u32),
            ("attention.value_length", HEAD as u32),
            ("expert_count", EXPERTS as u32),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", FEED_FORWARD as u32),
        ] {
            model
                .values
                .push((format!("gpt-oss.{name}"), Value::Unsigned(value)));
        }
        for layer in 0..LAYERS {
            model.norm(&format!("blk.{layer}.attn_norm.weight"), EMBEDDING);
            model.norm(
                &format!("blk.{layer}.post_attention_norm.weight"),
                EMBEDDING,
            );
            for (name, shape) in [
                ("attn_q.weight", vec![EMBEDDING, HEAD * HEADS]),
                ("attn_k.weight", vec![EMBEDDING, HEAD]),
                ("attn_v.weight", vec![EMBEDDING, HEAD]),
                ("attn_output.weight", vec![HEAD * HEADS, EMBEDDING]),
                ("attn_output.bias", vec![EMBEDDING]),
                ("attn_sinks.weight", vec![HEADS]),
                ("ffn_gate_inp.weight", vec![EMBEDDING, EXPERTS]),
                ("ffn_gate_inp.bias", vec![EXPERTS]),
                (
                    "ffn_gate_exps.weight",
                    vec![EMBEDDING, FEED_FORWARD, EXPERTS],
                ),
                (
                    "ffn_down_exps.weight",
                    vec![FEED_FORWARD, EMBEDDING, EXPERTS],
                ),
                ("ffn_up_exps.weight", vec![EMBEDDING, FEED_FORWARD, EXPERTS]),
                ("ffn_gate_exps.bias", vec![FEED_FORWARD, EXPERTS]),
                ("ffn_down_exps.bias", vec![EMBEDDING, EXPERTS]),
                ("ffn_up_exps.bias", vec![FEED_FORWARD, EXPERTS]),
            ] {
                model.matrix(&format!("blk.{layer}.{name}"), &shape);
            }
        }
        model.norm("output_norm.weight", EMBEDDING);
        let vocabulary = model.tensors[0].shape[1];
        model.matrix("output.weight", &[EMBEDDING, vocabulary]);
        model
    }

    /// Every layer attends to the whole context.
    fn with_full_layers() -> Self {
        const HEADS: u64 = 2;
        let mut model = Self::new("qwen3");
        for (name, value) in [
            ("attention.head_count", HEADS as u32),
            ("attention.head_count_kv", 1),
            ("attention.key_length", HEAD as u32),
            ("attention.value_length", HEAD as u32),
        ] {
            model
                .values
                .push((format!("qwen3.{name}"), Value::Unsigned(value)));
        }
        for layer in 0..LAYERS {
            model.norm(&format!("blk.{layer}.attn_norm.weight"), EMBEDDING);
            model.attention(layer, HEADS);
            model.feed_forward(layer);
        }
        model.norm("output_norm.weight", EMBEDDING);
        model
    }

    /// With an embedding of `token` that is not a number.
    fn with_faulty_token(mut self, token: i32) -> Self {
        let first = token as usize * EMBEDDING as usize;
        self.tensors[0].values[first..first + EMBEDDING as usize].fill(f32::NAN);
        self
    }

    fn header(&self) -> GgufHeader {
        let folder = anet_test_support::private_temp_dir_in(&std::env::temp_dir());
        let path = folder.path().join("small-model.gguf");
        self.write(&path);
        anet_gguf::read(&path).expect("the small model's header is read")
    }

    fn write(&self, path: &Path) {
        const ALIGNMENT: usize = 32;
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.values.len() as u64).to_le_bytes());
        for (key, value) in &self.values {
            write_text(&mut out, key);
            write_value(&mut out, value);
        }
        let mut offset = 0usize;
        for tensor in &self.tensors {
            write_text(&mut out, &tensor.name);
            out.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
            for length in &tensor.shape {
                out.extend_from_slice(&length.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset += (tensor.values.len() * 4).next_multiple_of(ALIGNMENT);
        }
        for tensor in &self.tensors {
            out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
            for value in &tensor.values {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
        std::fs::write(path, out).expect("the small model is written");
    }

    fn load_on(&self, device: ComputeDevice) -> Arc<Model> {
        let folder = anet_test_support::private_temp_dir_in(&std::env::temp_dir());
        let path = folder.path().join("small-model.gguf");
        self.write(&path);
        test_utils::load_model_on(device, &path, "a small test model")
    }

    fn load(&self) -> Arc<Model> {
        self.load_on(ComputeDevice::Cpu { repack: true })
    }
}

/// The headers of a small model with full layers only, one with a sliding
/// window, one with recurrent layers beside its window, and one with experts.
pub struct SmallHeaders {
    pub dense: GgufHeader,
    pub window: GgufHeader,
    pub hybrid: GgufHeader,
    pub experts: GgufHeader,
}

pub fn headers() -> SmallHeaders {
    SmallHeaders {
        dense: SmallModel::with_full_layers().header(),
        window: SmallModel::with_window_and_full_layers().header(),
        hybrid: SmallModel::with_window_and_recurrent_layers().header(),
        experts: SmallModel::with_window_and_experts().header(),
    }
}

/// Every small model with an embedding of `token` that is not a number.
pub fn all_with_faulty_token(device: ComputeDevice, token: i32) -> Vec<Arc<Model>> {
    [
        SmallModel::with_full_layers(),
        SmallModel::with_window_and_full_layers(),
        SmallModel::with_window_and_recurrent_layers(),
        SmallModel::with_window_and_experts(),
    ]
    .into_iter()
    .map(|model| model.with_faulty_token(token).load_on(device))
    .collect()
}

/// Every small model, each loaded on `device` for the caller alone.
pub fn all_loaded_on(device: ComputeDevice) -> Vec<Arc<Model>> {
    [
        SmallModel::with_full_layers(),
        SmallModel::with_window_and_full_layers(),
        SmallModel::with_window_and_recurrent_layers(),
        SmallModel::with_window_and_experts(),
    ]
    .iter()
    .map(|model| model.load_on(device))
    .collect()
}

fn write_text(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

fn write_value(out: &mut Vec<u8>, value: &Value) {
    const UNSIGNED: u32 = 4;
    const INTEGER: u32 = 5;
    const FLOAT: u32 = 6;
    const TEXT: u32 = 8;
    const LIST: u32 = 9;
    let mut start_list = |item: u32, length: usize| {
        out.extend_from_slice(&LIST.to_le_bytes());
        out.extend_from_slice(&item.to_le_bytes());
        out.extend_from_slice(&(length as u64).to_le_bytes());
    };
    match value {
        Value::Text(text) => {
            out.extend_from_slice(&TEXT.to_le_bytes());
            write_text(out, text);
        }
        Value::Unsigned(number) => {
            out.extend_from_slice(&UNSIGNED.to_le_bytes());
            out.extend_from_slice(&number.to_le_bytes());
        }
        Value::Float(number) => {
            out.extend_from_slice(&FLOAT.to_le_bytes());
            out.extend_from_slice(&number.to_le_bytes());
        }
        Value::Texts(texts) => {
            start_list(TEXT, texts.len());
            for text in texts {
                write_text(out, text);
            }
        }
        Value::Integers(numbers) => {
            start_list(INTEGER, numbers.len());
            for number in numbers {
                out.extend_from_slice(&number.to_le_bytes());
            }
        }
        Value::Floats(numbers) => {
            start_list(FLOAT, numbers.len());
            for number in numbers {
                out.extend_from_slice(&number.to_le_bytes());
            }
        }
    }
}

static WINDOW_MODEL: LazyLock<Arc<Model>> =
    LazyLock::new(|| SmallModel::with_window_and_full_layers().load());

static WINDOW_AND_RECURRENT_MODEL: LazyLock<Arc<Model>> =
    LazyLock::new(|| SmallModel::with_window_and_recurrent_layers().load());

static EXPERT_MODEL: LazyLock<Arc<Model>> =
    LazyLock::new(|| SmallModel::with_window_and_experts().load());

/// As [`window_model`], with a mixture of experts in every layer.
pub fn window_and_expert_model() -> Arc<Model> {
    Arc::clone(&EXPERT_MODEL)
}

/// A model whose layers attend, in turn, to a window of [`SMALL_WINDOW`]
/// tokens and to the whole context.
pub fn window_model() -> Arc<Model> {
    Arc::clone(&WINDOW_MODEL)
}

/// A model with a window of [`SMALL_WINDOW`] tokens in its attention layers
/// and a recurrent state in the others.
pub fn window_and_recurrent_model() -> Arc<Model> {
    Arc::clone(&WINDOW_AND_RECURRENT_MODEL)
}
