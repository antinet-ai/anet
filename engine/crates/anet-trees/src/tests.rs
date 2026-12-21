//! TRE-4 and TRE-5 (specs/0081), SKL-6 (specs/0089): the models written by
//! tools/anet-convert-trees/make_fixtures.py load and
//! predict what the library's Python package predicted, and every kind of damage the model check
//! guards against is refused with a message naming it.

use super::*;
use std::path::PathBuf;

pub(crate) const MODELS: [&str; 5] = [
    "xgboost-classifier",
    "lightgbm-regressor",
    "lightgbm-random-forest",
    "sklearn-random-forest-classifier",
    "sklearn-hist-gradient-boosting-regressor",
];

fn data_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

pub(crate) fn model_bytes(name: &str) -> Vec<u8> {
    std::fs::read(data_path(&format!("{name}.trees"))).expect("the fixture exists")
}

pub(crate) struct Expected {
    pub(crate) precision: String,
    pub(crate) rows: u64,
    pub(crate) num_feature: u32,
    pub(crate) output_shape: Vec<u64>,
    pub(crate) input: Vec<f64>,
    pub(crate) expected: Vec<f64>,
}

pub(crate) fn expected(name: &str) -> Expected {
    let text = std::fs::read_to_string(data_path(&format!("{name}.expected.json")))
        .expect("the fixture exists");
    let value: serde_json_free::Value = serde_json_free::parse(&text);
    Expected {
        precision: value.get("precision").string(),
        rows: value.get("rows").number() as u64,
        num_feature: value.get("num_feature").number() as u32,
        output_shape: value
            .get("output_shape")
            .array()
            .iter()
            .map(|size| size.number() as u64)
            .collect(),
        input: value
            .get("input")
            .array()
            .iter()
            .map(|item| item.number_or_nan())
            .collect(),
        expected: value
            .get("expected")
            .array()
            .iter()
            .map(|item| item.number())
            .collect(),
    }
}

#[test]
fn every_fixture_predicts_what_the_reference_predicted() {
    for name in MODELS {
        let model = TreeModel::load(&model_bytes(name)).expect("the fixture loads");
        let reference = expected(name);
        let shape = model.shape();
        assert_eq!(shape.num_feature, reference.num_feature, "{name}");
        assert_eq!(
            vec![
                reference.rows,
                u64::from(shape.num_target),
                u64::from(shape.max_num_class)
            ],
            reference.output_shape,
            "{name}"
        );
        let answers: Vec<f64> = match shape.precision {
            Precision::F32 => {
                assert_eq!(reference.precision, "f32", "{name}");
                let input: Vec<f32> = reference.input.iter().map(|value| *value as f32).collect();
                model
                    .predict_f32(&input, reference.rows)
                    .expect("prediction")
                    .into_iter()
                    .map(f64::from)
                    .collect()
            }
            Precision::F64 => {
                assert_eq!(reference.precision, "f64", "{name}");
                model
                    .predict_f64(&reference.input, reference.rows)
                    .expect("prediction")
            }
        };
        assert_eq!(answers.len(), reference.expected.len(), "{name}");
        let tolerance = match shape.precision {
            Precision::F32 => 1e-6,
            Precision::F64 => 1e-12,
        };
        for (index, (answer, wanted)) in answers.iter().zip(&reference.expected).enumerate() {
            assert!(
                (answer - wanted).abs() <= tolerance * wanted.abs().max(1.0),
                "{name} output {index}: {answer} against {wanted}"
            );
        }
    }
}

#[test]
fn the_library_version_is_the_imported_one() {
    assert_eq!(LIBRARY_VERSION, "4.8.1");
}

#[test]
fn a_wrong_element_type_or_input_length_is_refused_before_the_library_runs() {
    let model = TreeModel::load(&model_bytes("xgboost-classifier")).expect("loads");
    let features = model.shape().num_feature as usize;
    assert!(matches!(
        model.predict_f64(&vec![0.0; features], 1),
        Err(TreesError::ElementType {
            model: Precision::F32,
            input: Precision::F64
        })
    ));
    assert!(matches!(
        model.predict_f32(&vec![0.0; features + 1], 1),
        Err(TreesError::InputLength { .. })
    ));
    assert!(matches!(
        model.predict_f32(&[], u64::MAX),
        Err(TreesError::InputLength { .. })
    ));
}

fn refusal(bytes: &[u8]) -> String {
    match TreeModel::load(bytes) {
        Err(TreesError::Refused(message)) => message,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn every_shorter_file_is_refused_and_none_hangs() {
    let bytes = model_bytes("lightgbm-regressor");
    for length in (0..bytes.len()).step_by(97).chain([bytes.len() - 1]) {
        let message = refusal(&bytes[..length]);
        assert!(
            message.contains("ends") || message.contains("shorter"),
            "length {length}: {message}"
        );
    }
}

#[test]
fn bytes_after_the_last_tree_are_refused() {
    let mut bytes = model_bytes("xgboost-classifier");
    bytes.push(0);
    assert!(refusal(&bytes).contains("1 bytes follow the last tree"));
}

#[test]
fn another_library_version_is_refused() {
    let mut bytes = model_bytes("xgboost-classifier");
    bytes[4..8].copy_from_slice(&7i32.to_le_bytes());
    assert!(refusal(&bytes).contains("version 4.7.1"));
}

#[test]
fn a_flag_other_than_zero_or_one_is_refused() {
    let mut bytes = model_bytes("xgboost-classifier");
    let layout = Layout::of(&bytes);
    bytes[layout.average_tree_output] = 2;
    assert!(refusal(&bytes).contains("holds 2, not 0 or 1"));
}

#[test]
fn a_tree_count_or_array_length_beyond_the_file_is_refused_without_allocating_it() {
    let mut bytes = model_bytes("xgboost-classifier");
    let layout = Layout::of(&bytes);
    bytes[layout.num_tree..layout.num_tree + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(refusal(&bytes).contains("ends inside"));

    let mut bytes = model_bytes("xgboost-classifier");
    bytes[layout.num_class_length..layout.num_class_length + 8]
        .copy_from_slice(&(u64::MAX / 2).to_le_bytes());
    assert!(refusal(&bytes).contains("shorter than an array"));
}

#[test]
fn model_dimensions_outside_their_bounds_are_refused() {
    let mut bytes = model_bytes("xgboost-classifier");
    let layout = Layout::of(&bytes);
    bytes[layout.num_feature..layout.num_feature + 4].copy_from_slice(&0i32.to_le_bytes());
    assert!(refusal(&bytes).contains("num_feature is 0"));

    let mut bytes = model_bytes("xgboost-classifier");
    bytes[layout.num_feature..layout.num_feature + 4].copy_from_slice(&1i32.to_le_bytes());
    assert!(refusal(&bytes).contains("of a model with 1 features"));
}

#[test]
fn an_unknown_post_processor_is_refused() {
    let mut bytes = model_bytes("xgboost-classifier");
    let layout = Layout::of(&bytes);
    let (start, length) = layout.postprocessor;
    assert_eq!(&bytes[start..start + length], b"sigmoid");
    bytes[start + length - 1] = b'X';
    assert!(refusal(&bytes).contains("post-processor \"sigmoiX\" is unknown"));
}

#[test]
fn a_tree_writing_outside_the_targets_is_refused() {
    let mut bytes = model_bytes("xgboost-classifier");
    let layout = Layout::of(&bytes);
    bytes[layout.target_id_data..layout.target_id_data + 4].copy_from_slice(&5i32.to_le_bytes());
    assert!(refusal(&bytes).contains("tree 0 writes target 5 of 1"));
}

#[test]
fn child_links_outside_the_tree_or_back_into_it_are_refused() {
    let original = model_bytes("lightgbm-regressor");
    let layout = Layout::of(&original);
    let root_left = layout.first_tree_cleft_data;

    let mut bytes = original.clone();
    let outside = layout.first_tree_num_nodes;
    bytes[root_left..root_left + 4].copy_from_slice(&outside.to_le_bytes());
    assert!(refusal(&bytes).contains(&format!(
        "tree 0, node 0 links to node {outside} of a tree with {outside} nodes"
    )));

    let mut bytes = original;
    bytes[root_left..root_left + 4].copy_from_slice(&0i32.to_le_bytes());
    assert!(
        refusal(&bytes)
            .contains("tree 0, node 0 links to node 0, which another link already reaches")
    );
}

#[test]
fn a_split_on_a_missing_feature_is_refused() {
    let mut bytes = model_bytes("lightgbm-regressor");
    let layout = Layout::of(&bytes);
    let split = layout.first_tree_split_index_data;
    bytes[split..split + 4].copy_from_slice(&1000i32.to_le_bytes());
    assert!(
        refusal(&bytes)
            .contains("tree 0, node 0 splits on feature 1000 of a model with 6 features")
    );
}

#[test]
fn a_model_with_zero_trees_is_refused() {
    let bytes = build_f64_model(&TestModelSpec {
        num_tree: 0,
        average_tree_output: false,
        num_class: &[1],
        leaf_vector_shape: &[1, 1],
        target_id: &[],
        class_id: &[],
        postprocessor: "identity",
        base_scores: &[0.0],
        num_opt_field_per_model: 0,
        trees: &[],
    });
    assert!(refusal(&bytes).contains("num_tree is 0"));
}

#[test]
fn averaging_with_a_zero_tree_class_is_refused() {
    let tree = build_f64_leaf_tree(&[], 0, 0);
    let bytes = build_f64_model(&TestModelSpec {
        num_tree: 1,
        average_tree_output: true,
        num_class: &[2],
        leaf_vector_shape: &[1, 1],
        target_id: &[0],
        class_id: &[0],
        postprocessor: "identity_multiclass",
        base_scores: &[0.0, 0.0],
        num_opt_field_per_model: 0,
        trees: &[tree],
    });
    assert!(refusal(&bytes).contains("target 0, class 1 has no trees to average"));
}

#[test]
fn negative_optional_field_counts_are_refused() {
    let tree = build_f64_leaf_tree(&[], 0, 0);
    let per_model = build_f64_model(&TestModelSpec {
        num_tree: 1,
        average_tree_output: false,
        num_class: &[1],
        leaf_vector_shape: &[1, 1],
        target_id: &[0],
        class_id: &[0],
        postprocessor: "identity",
        base_scores: &[0.0],
        num_opt_field_per_model: -1,
        trees: &[tree],
    });
    assert!(refusal(&per_model).contains("num_opt_field_per_model is negative"));

    let per_tree = build_f64_model(&TestModelSpec {
        num_tree: 1,
        average_tree_output: false,
        num_class: &[1],
        leaf_vector_shape: &[1, 1],
        target_id: &[0],
        class_id: &[0],
        postprocessor: "identity",
        base_scores: &[0.0],
        num_opt_field_per_model: 0,
        trees: &[build_f64_leaf_tree(&[], -1, 0)],
    });
    assert!(refusal(&per_tree).contains("num_opt_field_per_tree is negative"));

    let per_node = build_f64_model(&TestModelSpec {
        num_tree: 1,
        average_tree_output: false,
        num_class: &[1],
        leaf_vector_shape: &[1, 1],
        target_id: &[0],
        class_id: &[0],
        postprocessor: "identity",
        base_scores: &[0.0],
        num_opt_field_per_model: 0,
        trees: &[build_f64_leaf_tree(&[], 0, -1)],
    });
    assert!(refusal(&per_node).contains("num_opt_field_per_node is negative"));
}

#[test]
fn f64_softmax_preserves_full_f64_precision() {
    let margins = [0.1234567890123456_f64, 0.9876543210987654_f64];
    let tree = build_f64_leaf_tree(&margins, 0, 0);
    let bytes = build_f64_model(&TestModelSpec {
        num_tree: 1,
        average_tree_output: false,
        num_class: &[2],
        leaf_vector_shape: &[1, 2],
        target_id: &[0],
        class_id: &[-1],
        postprocessor: "softmax",
        base_scores: &[0.0, 0.0],
        num_opt_field_per_model: 0,
        trees: &[tree],
    });
    let model = TreeModel::load(&bytes).expect("valid f64 softmax model loads");
    let probs = model.predict_f64(&[0.0], 1).expect("prediction succeeds");
    assert_eq!(probs.len(), 2);

    let max_m = margins[0].max(margins[1]);
    let e0 = (margins[0] - max_m).exp();
    let e1 = (margins[1] - max_m).exp();
    let expected = [e0 / (e0 + e1), e1 / (e0 + e1)];

    for (actual, want) in probs.iter().zip(expected) {
        assert!(
            (actual - want).abs() < 1e-15,
            "expected f64 precision: got {actual:.17}, want {want:.17}"
        );
    }
}

struct TestModelSpec<'a> {
    num_tree: u64,
    average_tree_output: bool,
    num_class: &'a [i32],
    leaf_vector_shape: &'a [i32],
    target_id: &'a [i32],
    class_id: &'a [i32],
    postprocessor: &'a str,
    base_scores: &'a [f64],
    num_opt_field_per_model: i32,
    trees: &'a [Vec<u8>],
}

fn push_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_i32(buf: &mut Vec<u8>, value: i32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_f64(buf: &mut Vec<u8>, value: f64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_i32_array(buf: &mut Vec<u8>, values: &[i32]) {
    push_u64(buf, values.len() as u64);
    for &v in values {
        push_i32(buf, v);
    }
}

fn push_u64_array(buf: &mut Vec<u8>, values: &[u64]) {
    push_u64(buf, values.len() as u64);
    for &v in values {
        push_u64(buf, v);
    }
}

fn push_f64_array(buf: &mut Vec<u8>, values: &[f64]) {
    push_u64(buf, values.len() as u64);
    for &v in values {
        push_f64(buf, v);
    }
}

fn push_u8_array(buf: &mut Vec<u8>, values: &[u8]) {
    push_u64(buf, values.len() as u64);
    buf.extend_from_slice(values);
}

fn push_string(buf: &mut Vec<u8>, text: &str) {
    push_u64(buf, text.len() as u64);
    buf.extend_from_slice(text.as_bytes());
}

fn build_f64_leaf_tree(leaf_vector: &[f64], opt_per_tree: i32, opt_per_node: i32) -> Vec<u8> {
    let mut buf = Vec::new();
    push_i32(&mut buf, 1);
    buf.push(0);
    push_u8_array(&mut buf, &[0]);
    push_i32_array(&mut buf, &[-1]);
    push_i32_array(&mut buf, &[-1]);
    push_i32_array(&mut buf, &[0]);
    push_u8_array(&mut buf, &[0]);
    push_f64_array(&mut buf, &[0.0]);
    push_f64_array(&mut buf, &[0.0]);
    push_u8_array(&mut buf, &[0]);
    push_u8_array(&mut buf, &[0]);
    push_f64_array(&mut buf, leaf_vector);
    push_u64_array(&mut buf, &[0]);
    push_u64_array(&mut buf, &[leaf_vector.len() as u64]);
    push_i32_array(&mut buf, &[]);
    push_u64_array(&mut buf, &[0]);
    push_u64_array(&mut buf, &[0]);
    push_u64_array(&mut buf, &[]);
    push_u8_array(&mut buf, &[]);
    push_f64_array(&mut buf, &[]);
    push_u8_array(&mut buf, &[]);
    push_f64_array(&mut buf, &[]);
    push_u8_array(&mut buf, &[]);
    push_i32(&mut buf, opt_per_tree);
    push_i32(&mut buf, opt_per_node);
    buf
}

fn build_f64_model(spec: &TestModelSpec<'_>) -> Vec<u8> {
    let mut buf = Vec::new();
    push_i32(&mut buf, 4);
    push_i32(&mut buf, 8);
    push_i32(&mut buf, 1);
    buf.push(3);
    buf.push(3);
    push_u64(&mut buf, spec.num_tree);
    push_i32(&mut buf, 1);
    buf.push(1);
    buf.push(u8::from(spec.average_tree_output));
    push_i32(&mut buf, spec.num_class.len() as i32);
    push_i32_array(&mut buf, spec.num_class);
    push_i32_array(&mut buf, spec.leaf_vector_shape);
    push_i32_array(&mut buf, spec.target_id);
    push_i32_array(&mut buf, spec.class_id);
    push_string(&mut buf, spec.postprocessor);
    buf.extend_from_slice(&1.0f32.to_le_bytes());
    buf.extend_from_slice(&1.0f32.to_le_bytes());
    push_f64_array(&mut buf, spec.base_scores);
    push_string(&mut buf, "{}");
    push_i32(&mut buf, spec.num_opt_field_per_model);
    for tree in spec.trees {
        buf.extend_from_slice(tree);
    }
    buf
}

/// Byte offsets of the fields the tests change, found by walking the file in the order the
/// library writes it (src/serializer.cc).
struct Layout {
    num_tree: usize,
    num_feature: usize,
    average_tree_output: usize,
    num_class_length: usize,
    target_id_data: usize,
    postprocessor: (usize, usize),
    first_tree_num_nodes: i32,
    first_tree_cleft_data: usize,
    first_tree_split_index_data: usize,
}

struct Walker<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Walker<'_> {
    fn skip(&mut self, size: usize) -> usize {
        let start = self.at;
        self.at += size;
        start
    }

    fn u64(&mut self) -> u64 {
        let start = self.skip(8);
        u64::from_le_bytes(self.bytes[start..start + 8].try_into().expect("8 bytes"))
    }

    fn i32(&mut self) -> i32 {
        let start = self.skip(4);
        i32::from_le_bytes(self.bytes[start..start + 4].try_into().expect("4 bytes"))
    }

    /// Returns the offset of the array's first element.
    fn array(&mut self, element_size: usize) -> usize {
        let count = self.u64() as usize;
        self.skip(count * element_size)
    }

    fn string(&mut self) -> (usize, usize) {
        let length = self.u64() as usize;
        (self.skip(length), length)
    }
}

impl Layout {
    fn of(bytes: &[u8]) -> Self {
        let mut walker = Walker { bytes, at: 0 };
        walker.skip(12);
        walker.skip(2);
        let num_tree = walker.skip(0);
        walker.u64();
        let num_feature = walker.skip(4);
        walker.skip(1);
        let average_tree_output = walker.skip(1);
        walker.skip(4);
        let num_class_length = walker.skip(0);
        walker.array(4);
        walker.array(4);
        let target_id_data = walker.array(4);
        walker.array(4);
        let postprocessor = walker.string();
        walker.skip(8);
        walker.array(8);
        walker.string();
        assert_eq!(walker.i32(), 0, "no optional model fields");
        let first_tree_num_nodes = walker.i32();
        walker.skip(1);
        walker.array(1);
        let first_tree_cleft_data = walker.array(4);
        walker.array(4);
        let first_tree_split_index_data = walker.array(4);
        Self {
            num_tree,
            num_feature,
            average_tree_output,
            num_class_length,
            target_id_data,
            postprocessor,
            first_tree_num_nodes,
            first_tree_cleft_data,
            first_tree_split_index_data,
        }
    }
}

/// The few JSON reads the fixtures need, so the crate takes no JSON dependency for its tests.
mod serde_json_free {
    #[derive(Debug, Clone)]
    pub enum Value {
        Null,
        Number(f64),
        Text(String),
        List(Vec<Value>),
        Object(Vec<(String, Value)>),
    }

    impl Value {
        pub fn get(&self, key: &str) -> &Value {
            match self {
                Value::Object(fields) => {
                    &fields
                        .iter()
                        .find(|(name, _)| name == key)
                        .unwrap_or_else(|| panic!("no field {key}"))
                        .1
                }
                other => panic!("{other:?} is not an object"),
            }
        }
        pub fn array(&self) -> &[Value] {
            match self {
                Value::List(items) => items,
                other => panic!("{other:?} is not an array"),
            }
        }
        pub fn number(&self) -> f64 {
            match self {
                Value::Number(number) => *number,
                other => panic!("{other:?} is not a number"),
            }
        }
        pub fn number_or_nan(&self) -> f64 {
            match self {
                Value::Null => f64::NAN,
                other => other.number(),
            }
        }
        pub fn string(&self) -> String {
            match self {
                Value::Text(text) => text.clone(),
                other => panic!("{other:?} is not a string"),
            }
        }
    }

    pub fn parse(text: &str) -> Value {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            at: 0,
        };
        parser.value()
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        at: usize,
    }

    impl Parser<'_> {
        fn blank(&mut self) {
            while self.at < self.bytes.len() && self.bytes[self.at].is_ascii_whitespace() {
                self.at += 1;
            }
        }
        fn value(&mut self) -> Value {
            self.blank();
            match self.bytes[self.at] {
                b'{' => {
                    self.at += 1;
                    let mut fields = Vec::new();
                    loop {
                        self.blank();
                        if self.bytes[self.at] == b'}' {
                            self.at += 1;
                            return Value::Object(fields);
                        }
                        let Value::Text(name) = self.value() else {
                            panic!("a key")
                        };
                        self.blank();
                        self.at += 1;
                        fields.push((name, self.value()));
                        self.blank();
                        if self.bytes[self.at] == b',' {
                            self.at += 1;
                        }
                    }
                }
                b'[' => {
                    self.at += 1;
                    let mut items = Vec::new();
                    loop {
                        self.blank();
                        if self.bytes[self.at] == b']' {
                            self.at += 1;
                            return Value::List(items);
                        }
                        items.push(self.value());
                        self.blank();
                        if self.bytes[self.at] == b',' {
                            self.at += 1;
                        }
                    }
                }
                b'"' => {
                    self.at += 1;
                    let start = self.at;
                    while self.bytes[self.at] != b'"' {
                        self.at += 1;
                    }
                    self.at += 1;
                    Value::Text(
                        String::from_utf8_lossy(&self.bytes[start..self.at - 1]).into_owned(),
                    )
                }
                b'n' => {
                    self.at += 4;
                    Value::Null
                }
                _ => {
                    let start = self.at;
                    while self.at < self.bytes.len()
                        && matches!(
                            self.bytes[self.at],
                            b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                        )
                    {
                        self.at += 1;
                    }
                    let text = std::str::from_utf8(&self.bytes[start..self.at]).expect("ascii");
                    Value::Number(text.parse().expect("a number"))
                }
            }
        }
    }
}
