//! Small language models with random weights, written by the tests that need
//! an attention layout no file on the test machine has (specs/0173). Their
//! answers mean nothing; what one step computes from another can still be
//! compared number by number.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock};

use anet_gguf::GgufHeader;
use anet_lm::model::params::LmModelParams;
use anet_lm::model::LmModel;

use crate::llm::{ComputeDevice, Model, LM_BACKEND};
use crate::small_model_file::{self, Tensor, Value};
use crate::test_utils::{self, ModelBesideDrafter};

pub const SMALL_WINDOW: u32 = 128;
pub const SMALL_BLOCK: u32 = 5;
const CONTEXT_LENGTH: u32 = 16_384;
const EMBEDDING: u64 = 64;
const HEAD: u64 = 64;
const FEED_FORWARD: u64 = 96;
const LAYERS: u32 = 4;
const CONVOLUTION_LENGTH: u32 = 3;

pub const NORMAL_TOKEN: i32 = 1;
const UNKNOWN_TOKEN: i32 = 2;
pub const CONTROL_TOKEN: i32 = 3;
pub const USER_DEFINED_TOKEN: i32 = 4;
const BYTE_TOKEN: i32 = 6;

const CHAT_TEMPLATE_KEY: &str = "tokenizer.chat_template";
const CHAT_TEMPLATE: &str = "{% for message in messages %}{{ message['role'] }}: \
{{ message['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}";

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
        Self::with_further_tokens(architecture, &[])
    }

    /// With `further` tokens at the end of the vocabulary, each with its
    /// type.
    fn with_further_tokens(architecture: &str, further: &[(&str, i32)]) -> Self {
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
        for (text, token_type) in further {
            tokens.push((*text).to_string());
            token_types.push(*token_type);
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
                CHAT_TEMPLATE_KEY.to_string(),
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

    fn replace_template(&mut self, template: &str) {
        self.values.retain(|(key, _)| key != CHAT_TEMPLATE_KEY);
        self.values.push((
            CHAT_TEMPLATE_KEY.to_string(),
            Value::Text(template.to_string()),
        ));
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

    fn without(&mut self, parts: &[&str]) {
        self.tensors
            .retain(|tensor| !parts.iter().any(|part| tensor.name.contains(part)));
    }

    fn attention(&mut self, layer: u32, heads: u64) {
        self.attention_with_heads_of(layer, heads, HEAD);
    }

    fn attention_with_heads_of(&mut self, layer: u32, heads: u64, head: u64) {
        for part in ["attn_q", "attn_k", "attn_v"] {
            let heads = if part == "attn_q" { heads } else { 1 };
            self.matrix(
                &format!("blk.{layer}.{part}.weight"),
                &[EMBEDDING, head * heads],
            );
        }
        self.matrix(
            &format!("blk.{layer}.attn_output.weight"),
            &[head * heads, EMBEDDING],
        );
        self.norm(&format!("blk.{layer}.attn_q_norm.weight"), head);
        self.norm(&format!("blk.{layer}.attn_k_norm.weight"), head);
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

    /// Every layer attends to the whole context although the header names a
    /// window, since its pattern makes each layer a full one.
    fn with_an_unused_window() -> Self {
        const HEADS: u64 = 1;
        let mut model = Self::new("exaone4");
        for (name, value) in [
            ("attention.head_count", HEADS as u32),
            ("attention.head_count_kv", HEADS as u32),
            ("attention.sliding_window_pattern", 1),
        ] {
            model
                .values
                .push((format!("exaone4.{name}"), Value::Unsigned(value)));
        }
        for layer in 0..LAYERS {
            model.attention(layer, HEADS);
            model.feed_forward(layer);
            for norm in ["post_attention_norm", "post_ffw_norm"] {
                model.norm(&format!("blk.{layer}.{norm}.weight"), EMBEDDING);
            }
        }
        model.norm("output_norm.weight", EMBEDDING);
        model.without(&["ffn_norm"]);
        model
    }

    /// The header names each layer that attends to the window only.
    fn with_named_window_layers() -> Self {
        const HEADS: u64 = 2;
        let mut model = Self::new("mimo2");
        for (name, value) in [
            ("attention.head_count", Value::Unsigned(HEADS as u32)),
            ("attention.head_count_kv", Value::Unsigned(1)),
            ("attention.key_length", Value::Unsigned(HEAD as u32)),
            ("attention.value_length", Value::Unsigned(HEAD as u32)),
            (
                "expert_feed_forward_length",
                Value::Unsigned(FEED_FORWARD as u32),
            ),
            (
                "attention.sliding_window_pattern",
                Value::Booleans((0..LAYERS).map(|layer| layer != 0).collect()),
            ),
        ] {
            model.values.push((format!("mimo2.{name}"), value));
        }
        for layer in 0..LAYERS {
            model.norm(&format!("blk.{layer}.attn_norm.weight"), EMBEDDING);
            model.attention(layer, HEADS);
            model.feed_forward(layer);
        }
        model.norm("output_norm.weight", EMBEDDING);
        let vocabulary = model.tensors[0].shape[1];
        model.matrix("output.weight", &[EMBEDDING, vocabulary]);
        model.without(&["attn_q_norm", "attn_k_norm"]);
        model
    }

    /// Every layer attends to the whole context.
    fn with_full_layers() -> Self {
        Self::with_full_layers_and_tokens(&[])
    }

    fn with_full_layers_and_tokens(further: &[(&str, i32)]) -> Self {
        Self::with_full_layers_and_heads_of(HEAD, further)
    }

    fn with_full_layers_and_heads_of(head: u64, further: &[(&str, i32)]) -> Self {
        const HEADS: u64 = 2;
        let mut model = Self::with_further_tokens("qwen3", further);
        for (name, value) in [
            ("attention.head_count", HEADS as u32),
            ("attention.head_count_kv", 1),
            ("attention.key_length", head as u32),
            ("attention.value_length", head as u32),
        ] {
            model
                .values
                .push((format!("qwen3.{name}"), Value::Unsigned(value)));
        }
        for layer in 0..LAYERS {
            model.norm(&format!("blk.{layer}.attn_norm.weight"), EMBEDDING);
            model.attention_with_heads_of(layer, HEADS, head);
            model.feed_forward(layer);
        }
        model.norm("output_norm.weight", EMBEDDING);
        model
    }

    /// A block drafter for [`Self::with_full_layers`], which reads two of
    /// its layers.
    fn block_drafter() -> Self {
        const HEADS: u64 = 2;
        const TARGET_LAYERS: [i32; 2] = [1, 3];
        let mut model = Self::new("dflash");
        // It embeds and scores tokens with the target's own weights.
        model.without(&["token_embd"]);
        model
            .values
            .retain(|(key, _)| key != "dflash.attention.sliding_window");
        for (name, value) in [
            ("dflash.attention.head_count", HEADS as u32),
            ("dflash.attention.head_count_kv", 1),
            ("dflash.attention.key_length", HEAD as u32),
            ("dflash.attention.value_length", HEAD as u32),
            ("dflash.block_size", SMALL_BLOCK),
            ("tokenizer.ggml.mask_token_id", 0),
        ] {
            model
                .values
                .push((name.to_string(), Value::Unsigned(value)));
        }
        model.values.push((
            "dflash.target_layers".to_string(),
            Value::Integers(TARGET_LAYERS.to_vec()),
        ));
        model.matrix(
            "fc.weight",
            &[EMBEDDING * TARGET_LAYERS.len() as u64, EMBEDDING],
        );
        model.norm("enc.output_norm.weight", EMBEDDING);
        for layer in 0..LAYERS {
            model.norm(&format!("blk.{layer}.attn_norm.weight"), EMBEDDING);
            model.attention(layer, HEADS);
            model.feed_forward(layer);
        }
        model.norm("output_norm.weight", EMBEDDING);
        model
    }

    /// [`Self::with_full_layers`] whose layers after the first change
    /// nothing, so it answers as [`Self::ordinary_drafter`] does.
    fn with_one_layer_that_counts() -> Self {
        let mut model = Self::with_full_layers();
        for tensor in &mut model.tensors {
            let is_in_the_first = tensor.name.starts_with("blk.0.");
            let adds_to_the_text =
                tensor.name.contains("attn_output") || tensor.name.contains("ffn_down");
            if adds_to_the_text && !is_in_the_first {
                tensor.values.fill(0.0);
            }
        }
        model
    }

    /// The first layer of [`Self::with_full_layers`] as a model of its own.
    fn ordinary_drafter() -> Self {
        let mut model = Self::with_full_layers();
        model
            .tensors
            .retain(|tensor| !tensor.name.starts_with("blk.") || tensor.name.starts_with("blk.0."));
        for (key, value) in &mut model.values {
            if key == "qwen3.block_count" {
                *value = Value::Unsigned(1);
            }
        }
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
        small_model_file::write(&path, &self.values, &self.tensors);
        anet_gguf::read(&path).expect("the small model's header is read")
    }

    fn load_on(&self, device: ComputeDevice) -> Arc<Model> {
        let folder = anet_test_support::private_temp_dir_in(&std::env::temp_dir());
        let path = folder.path().join("small-model.gguf");
        small_model_file::write(&path, &self.values, &self.tensors);
        // Tests run side by side, and threads that wait for one another over
        // so little work lose more time than they save.
        let threads = std::num::NonZeroU32::new(2).expect("two threads");
        test_utils::load_model_with_threads(device, &path, "a small test model", threads)
    }

    fn load(&self) -> Arc<Model> {
        self.load_on(ComputeDevice::Cpu { repack: true })
    }
}

/// Whole files of small models, each with the name of how its layers read.
pub fn whole_files() -> Vec<(&'static str, Vec<u8>)> {
    [
        ("full", SmallModel::with_full_layers()),
        ("window", SmallModel::with_window_and_full_layers()),
        ("recurrent", SmallModel::with_window_and_recurrent_layers()),
        ("experts", SmallModel::with_window_and_experts()),
    ]
    .into_iter()
    .map(|(name, model)| (name, small_model_file::bytes(&model.values, &model.tensors)))
    .collect()
}

/// The files of a small model and of the block drafter beside it.
pub fn files_of_a_block_drafter_and_its_target() -> [Vec<u8>; 2] {
    [SmallModel::with_full_layers(), SmallModel::block_drafter()]
        .map(|model| small_model_file::bytes(&model.values, &model.tensors))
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

/// A model with full layers whose vocabulary ends with `further` tokens.
pub fn model_with_tokens(further: &[(&str, i32)]) -> Arc<Model> {
    SmallModel::with_full_layers_and_tokens(further).load()
}

/// The vocabulary of [`model_with_tokens`] without its weights.
pub fn vocabulary_with(further: &[(&str, i32)]) -> LmModel {
    let model = SmallModel::with_full_layers_and_tokens(further);
    static WRITTEN: AtomicU32 = AtomicU32::new(0);
    let path = std::env::temp_dir().join(format!(
        "anet-vocabulary-{}-{}.gguf",
        std::process::id(),
        WRITTEN.fetch_add(1, Ordering::Relaxed)
    ));
    small_model_file::write(&path, &model.values, &model.tensors);
    let parameters = LmModelParams::default().with_vocab_only(true);
    let vocabulary = LmModel::load_from_file(&LM_BACKEND, &path, &parameters);
    std::fs::remove_file(&path).expect("the vocabulary's file is removed");
    vocabulary.expect("the vocabulary loads")
}

/// As [`model_with_tokens`], with `template` as its chat template.
pub fn model_with_tokens_and_template(further: &[(&str, i32)], template: &str) -> Arc<Model> {
    let mut model = SmallModel::with_full_layers_and_tokens(further);
    model.replace_template(template);
    model.load()
}

/// As [`model_with_tokens`] without further tokens, beside a block drafter
/// whose blocks hold [`SMALL_BLOCK`] tokens.
pub fn model_beside_block_drafter() -> ModelBesideDrafter {
    load_pair(SmallModel::with_full_layers(), SmallModel::block_drafter())
}

/// How often a small ordinary drafter chooses the token its target does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agreement {
    Always,
    Seldom,
}

/// The model [`model_beside_ordinary_drafter`] gives, without its drafter.
pub fn model_an_ordinary_drafter_fits(agreement: Agreement) -> Arc<Model> {
    target_of_an_ordinary_drafter(agreement).load()
}

/// A model with full layers beside a smaller one with the same tokens.
pub fn model_beside_ordinary_drafter(agreement: Agreement) -> ModelBesideDrafter {
    load_pair(
        target_of_an_ordinary_drafter(agreement),
        SmallModel::ordinary_drafter(),
    )
}

/// As [`model_beside_ordinary_drafter`], with a drafter whose file says it
/// was trained on texts of `tokens` tokens.
pub fn model_beside_drafter_trained_on(tokens: u32) -> ModelBesideDrafter {
    let mut drafter = SmallModel::ordinary_drafter();
    for (key, value) in &mut drafter.values {
        if key == "qwen3.context_length" {
            *value = Value::Unsigned(tokens);
        }
    }
    load_pair(target_of_an_ordinary_drafter(Agreement::Always), drafter)
}

fn target_of_an_ordinary_drafter(agreement: Agreement) -> SmallModel {
    match agreement {
        Agreement::Always => SmallModel::with_one_layer_that_counts(),
        Agreement::Seldom => SmallModel::with_full_layers(),
    }
}

fn load_pair(model: SmallModel, drafter: SmallModel) -> ModelBesideDrafter {
    let folder = anet_test_support::private_temp_dir_in(&std::env::temp_dir());
    let [model, drafter] = [("model.gguf", model), ("draft.gguf", drafter)].map(|(name, model)| {
        let path = folder.path().join(name);
        small_model_file::write(&path, &model.values, &model.tensors);
        path
    });
    let threads = std::num::NonZeroU32::new(2).expect("two threads");
    test_utils::load_model_beside_drafter(&model, &drafter, threads).in_folder(folder.into())
}

/// As [`model_with_tokens`], from a file without a chat template.
pub fn model_without_template(further: &[(&str, i32)]) -> Arc<Model> {
    let mut model = SmallModel::with_full_layers_and_tokens(further);
    model.values.retain(|(key, _)| key != CHAT_TEMPLATE_KEY);
    model.load()
}

/// The header of a file with `further` tokens and `values` of its own.
pub fn header_with(further: &[(&str, i32)], values: Vec<(String, Value)>) -> GgufHeader {
    let mut model = SmallModel::with_full_layers_and_tokens(further);
    model.values.extend(values);
    model.header()
}

/// The header of a model whose file names `tokenizer` as its kind.
pub fn header_with_tokenizer(tokenizer: &str) -> GgufHeader {
    let mut model = SmallModel::with_full_layers();
    for (key, value) in &mut model.values {
        if key == "tokenizer.ggml.model" {
            *value = Value::Text(tokenizer.to_string());
        }
    }
    model.header()
}

/// The header of a model with full layers whose heads hold `head` values.
pub fn header_with_heads_of(head: u64) -> GgufHeader {
    SmallModel::with_full_layers_and_heads_of(head, &[]).header()
}

pub fn header_of_architecture(architecture: &str) -> GgufHeader {
    SmallModel::new(architecture).header()
}

pub fn block_drafter_header() -> GgufHeader {
    SmallModel::block_drafter().header()
}

/// How the layers of a small model read what came before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmallKind {
    Full,
    Window,
    WindowAndRecurrent,
    WindowAndExperts,
}

impl SmallKind {
    /// Those that continue a stored state at its end only.
    pub const AT_ITS_END_ONLY: [Self; 3] = [
        Self::Window,
        Self::WindowAndRecurrent,
        Self::WindowAndExperts,
    ];
}

/// A small model of `kind` whose file holds the chat template `template`.
pub fn model_with_template(kind: SmallKind, template: &str) -> Arc<Model> {
    let mut model = match kind {
        SmallKind::Full => SmallModel::with_full_layers(),
        SmallKind::Window => SmallModel::with_window_and_full_layers(),
        SmallKind::WindowAndRecurrent => SmallModel::with_window_and_recurrent_layers(),
        SmallKind::WindowAndExperts => SmallModel::with_window_and_experts(),
    };
    model.replace_template(template);
    model.load()
}

static WINDOW_MODEL: LazyLock<Arc<Model>> =
    LazyLock::new(|| SmallModel::with_window_and_full_layers().load());

static WINDOW_AND_RECURRENT_MODEL: LazyLock<Arc<Model>> =
    LazyLock::new(|| SmallModel::with_window_and_recurrent_layers().load());

static RECURRENT_MODEL: LazyLock<Arc<Model>> = LazyLock::new(|| {
    let mut model = SmallModel::with_window_and_recurrent_layers();
    model
        .values
        .retain(|(key, _)| key != "lfm2.attention.sliding_window");
    model.load()
});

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

/// A model with recurrent layers whose other layers attend to the whole
/// context.
pub fn recurrent_model() -> Arc<Model> {
    Arc::clone(&RECURRENT_MODEL)
}

/// A model whose header names a window the runtime does not use, and one
/// whose header names the layers that have it.
pub fn models_with_windows_of_their_own() -> [Arc<Model>; 2] {
    [
        SmallModel::with_an_unused_window().load(),
        SmallModel::with_named_window_layers().load(),
    ]
}
