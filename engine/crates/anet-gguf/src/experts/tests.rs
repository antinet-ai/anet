use super::*;
use crate::test_support::{self, Tensor};
use crate::{TensorType, parse};

struct Counts {
    count: Option<u32>,
    used: Option<u32>,
    groups: Option<u32>,
    groups_used: Option<u32>,
}

const MOE: Counts = Counts {
    count: Some(8),
    used: Some(2),
    groups: None,
    groups_used: None,
};

fn header(architecture: &str, counts: &Counts, tensors: &[Tensor<'_>]) -> GgufHeader {
    let mut key_values = Vec::new();
    let mut key_value_count = 1;
    test_support::key_string(&mut key_values, "general.architecture", architecture);
    for (name, value) in [
        ("expert_count", counts.count),
        ("expert_used_count", counts.used),
        ("expert_group_count", counts.groups),
        ("expert_group_used_count", counts.groups_used),
    ] {
        if let Some(value) = value {
            test_support::key_u32(&mut key_values, &format!("{architecture}.{name}"), value);
            key_value_count += 1;
        }
    }
    parse(&test_support::file(&key_values, key_value_count, tensors)).expect("a valid file")
}

fn expert<'a>(name: &'a str, dims: &'static [u64]) -> Tensor<'a> {
    Tensor {
        name,
        dims,
        anet_type: TensorType::F32,
    }
}

fn dense_tensor() -> Tensor<'static> {
    expert("blk.0.ffn_up.weight", &[32, 64])
}

fn refusal(counts: &Counts) -> String {
    let tensors = [expert("blk.0.ffn_up_exps.weight", &[32, 64, 8])];
    expert_layout(&header("qwen3moe", counts, &tensors))
        .expect_err("refused")
        .to_string()
}

#[test]
fn a_dense_model_has_no_expert_layout() {
    let header = header(
        "llama",
        &Counts {
            count: None,
            used: None,
            groups: None,
            groups_used: None,
        },
        &[dense_tensor()],
    );
    assert_eq!(expert_layout(&header).expect("dense"), None);
}

#[test]
fn an_expert_model_reports_its_counts() {
    let tensors = [
        expert("blk.0.ffn_gate_exps.weight", &[32, 64, 8]),
        expert("blk.0.ffn_down_exps.weight", &[64, 32, 8]),
        expert("blk.1.ffn_gate_up_exps.weight", &[32, 128, 8]),
        expert("blk.1.ffn_down_exps.bias", &[32, 8]),
    ];
    let layout = expert_layout(&header("qwen3moe", &MOE, &tensors)).expect("valid");
    assert_eq!(
        layout,
        Some(ExpertLayout {
            count: 8,
            used: 2,
            groups: 0,
            groups_used: 0
        })
    );
}

#[test]
fn each_runtime_assert_is_a_refusal_naming_the_field_and_values() {
    let cases = [
        (
            Counts {
                count: Some(1025),
                used: Some(2),
                groups: None,
                groups_used: None,
            },
            "expert_count is 1025",
        ),
        (
            Counts {
                count: Some(8),
                used: Some(9),
                groups: None,
                groups_used: None,
            },
            "expert_used_count is 9, but it must be at most expert_count (8)",
        ),
        (
            Counts {
                count: Some(8),
                used: Some(0),
                groups: None,
                groups_used: None,
            },
            "expert_used_count is 0, but it must be at least 1 with expert_count (8)",
        ),
        (
            Counts {
                count: None,
                used: Some(2),
                groups: None,
                groups_used: None,
            },
            "expert_used_count is 2, but it must be at most expert_count (0)",
        ),
        (
            Counts {
                count: None,
                used: None,
                groups: Some(2),
                groups_used: None,
            },
            "expert_group_count is 2",
        ),
        (
            Counts {
                count: Some(8),
                used: Some(2),
                groups: Some(8),
                groups_used: Some(1),
            },
            "expert_group_count is 8, but it must be below expert_count (8)",
        ),
        (
            Counts {
                count: Some(8),
                used: Some(2),
                groups: Some(3),
                groups_used: Some(1),
            },
            "expert_group_count is 3, but it must be a divisor of expert_count (8)",
        ),
        (
            Counts {
                count: Some(8),
                used: Some(2),
                groups: Some(4),
                groups_used: Some(0),
            },
            "expert_group_used_count is 0",
        ),
        (
            Counts {
                count: Some(8),
                used: Some(2),
                groups: Some(4),
                groups_used: Some(4),
            },
            "expert_group_used_count is 4, but it must be at least 1 and below expert_group_count (4)",
        ),
    ];
    for (counts, expected) in cases {
        let text = refusal(&counts);
        assert!(text.contains(expected), "{text:?} lacks {expected:?}");
    }
}

#[test]
fn valid_groups_are_accepted() {
    let tensors = [expert("blk.0.ffn_up_exps.weight", &[32, 64, 8])];
    let counts = Counts {
        count: Some(8),
        used: Some(2),
        groups: Some(4),
        groups_used: Some(2),
    };
    assert!(
        expert_layout(&header("deepseek2", &counts, &tensors))
            .expect("valid")
            .is_some()
    );
}

#[test]
fn one_expert_in_a_hunyuan_dense_model_is_read_as_dense() {
    let counts = Counts {
        count: Some(1),
        used: Some(1),
        groups: None,
        groups_used: None,
    };
    assert_eq!(
        expert_layout(&header("hunyuan-dense", &counts, &[dense_tensor()])).expect("dense"),
        None
    );
}

#[test]
fn expert_weights_hold_at_most_the_declared_experts() {
    // A layer some experts were taken out of (specs/0192, FAM-12).
    let fewer = [
        expert("blk.0.ffn_up_exps.weight", &[32, 64, 4]),
        expert("blk.1.ffn_up_exps.weight", &[32, 64, 8]),
    ];
    assert!(
        expert_layout(&header("nemotron_h_moe", &MOE, &fewer))
            .expect("valid")
            .is_some()
    );

    let wrong_count = [expert("blk.0.ffn_up_exps.weight", &[32, 64, 9])];
    let text = expert_layout(&header("qwen3moe", &MOE, &wrong_count))
        .expect_err("refused")
        .to_string();
    assert!(
        text.contains("blk.0.ffn_up_exps.weight") && text.contains("at most 8 experts"),
        "{text}"
    );

    let four_dimensions = [expert("blk.0.ffn_up_exps.weight", &[32, 64, 8, 2])];
    assert!(matches!(
        expert_layout(&header("qwen3moe", &MOE, &four_dimensions)),
        Err(ExpertError::BadExpertWeight { .. })
    ));

    let chunked = [
        expert("blk.0.ffn_up_exps.weight", &[32, 64, 8]),
        expert("blk.0.ffn_up_chexps.weight", &[32, 16, 2]),
    ];
    assert!(
        expert_layout(&header("grovemoe", &MOE, &chunked))
            .expect("valid")
            .is_some()
    );
    let too_many_chunks = [
        expert("blk.0.ffn_up_exps.weight", &[32, 64, 8]),
        expert("blk.0.ffn_up_chexps.weight", &[32, 16, 9]),
    ];
    assert!(expert_layout(&header("grovemoe", &MOE, &too_many_chunks)).is_err());
}

#[test]
fn declared_experts_without_weights_and_weights_without_experts_are_refused() {
    assert!(matches!(
        expert_layout(&header("qwen3moe", &MOE, &[dense_tensor()])),
        Err(ExpertError::NoExpertWeights { count: 8 })
    ));
    let none = Counts {
        count: None,
        used: None,
        groups: None,
        groups_used: None,
    };
    let tensors = [expert("blk.0.ffn_up_exps.weight", &[32, 64, 8])];
    assert!(matches!(
        expert_layout(&header("qwen3moe", &none, &tensors)),
        Err(ExpertError::UndeclaredExpertWeight { .. })
    ));
}

#[test]
fn expert_tensors_are_recognised_by_layer_name_and_suffix() {
    assert_eq!(
        expert_tensor_layer("blk.12.ffn_gate_up_exps.weight"),
        Some(12)
    );
    assert_eq!(expert_tensor_layer("blk.3.ffn_down_exps.bias"), Some(3));
    assert_eq!(expert_tensor_layer("blk.3.ffn_down_chexps.scale"), Some(3));
    assert_eq!(expert_tensor_layer("blk.3.ffn_down_exps.other"), None);
    assert_eq!(expert_tensor_layer("blk.3.ffn_down.weight"), None);
    assert_eq!(expert_tensor_layer("blk.3.ffn_gate_inp.weight"), None);
    assert_eq!(expert_tensor_layer("blk.x.ffn_down_exps.weight"), None);
    assert_eq!(expert_tensor_layer("blk..ffn_down_exps.weight"), None);
    assert_eq!(expert_tensor_layer("output.weight"), None);
    assert!(is_expert_weight("blk.0.ffn_up_exps.weight"));
    assert!(!is_expert_weight("blk.0.ffn_up_exps.bias"));
}

/// specs/0192, FAM-12: the runtime takes the experts a token goes through
/// as one number or as a list with one for each layer, and so does the
/// reader.
#[test]
fn the_used_experts_may_be_listed_layer_by_layer() {
    let tensors = [expert("blk.0.ffn_up_exps.weight", &[32, 64, 8])];
    let listed = |used: &[u32]| {
        let mut key_values = Vec::new();
        test_support::key_string(&mut key_values, "general.architecture", "nemotron_h_moe");
        test_support::key_u32(&mut key_values, "nemotron_h_moe.expert_count", 8);
        test_support::key_u32_array(&mut key_values, "nemotron_h_moe.expert_used_count", used);
        expert_layout(&parse(&test_support::file(&key_values, 3, &tensors)).expect("a valid file"))
    };
    assert_eq!(
        listed(&[0, 4, 2]).expect("a layout"),
        Some(ExpertLayout {
            count: 8,
            used: 4,
            groups: 0,
            groups_used: 0,
        })
    );
    let too_many = listed(&[2, 9]).expect_err("refused").to_string();
    assert!(too_many.contains("expert_used_count is 9"), "{too_many}");
    let none = listed(&[0, 0]).expect_err("refused").to_string();
    assert!(none.contains("expert_used_count is 0"), "{none}");
}

/// A file may list an expert weight with a last dimension of one, which the
/// runtime does not count (found with the small models of specs/0192).
#[test]
fn a_last_dimension_of_one_is_no_dimension() {
    let tensors = [expert("blk.0.ffn_up_exps.weight", &[32, 64, 8, 1])];
    assert!(
        expert_layout(&header("qwen3moe", &MOE, &tensors))
            .expect("a layout")
            .is_some()
    );
    let four = [expert("blk.0.ffn_up_exps.weight", &[32, 64, 8, 2])];
    assert!(expert_layout(&header("qwen3moe", &MOE, &four)).is_err());
}
