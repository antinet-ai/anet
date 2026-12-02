use super::*;
use anet_gguf::TensorType;

fn tensor(name: &str, bytes: u64) -> TensorInfo {
    TensorInfo {
        name: name.to_string(),
        dims: vec![bytes / 4],
        anet_type: TensorType::F32,
        offset: 0,
        bytes,
    }
}

/// Four layers of 100 bytes of attention and 1,000 bytes of experts, an
/// input layer of 50 bytes and an output of 60: 400 + 4,000 + 60 on the
/// card when whole, 50 on the host.
fn expert_model() -> Vec<TensorInfo> {
    let mut tensors = vec![tensor("token_embd.weight", 50), tensor("output.weight", 60)];
    for layer in 0..4 {
        tensors.push(tensor(&format!("blk.{layer}.attn_q.weight"), 100));
        tensors.push(tensor(&format!("blk.{layer}.ffn_gate_exps.weight"), 400));
        tensors.push(tensor(&format!("blk.{layer}.ffn_down_exps.weight"), 400));
        tensors.push(tensor(&format!("blk.{layer}.ffn_up_exps.weight"), 200));
    }
    tensors
}

const FILE: u64 = 4_510;
const CONTEXT: u64 = 1_000;

fn card(free_bytes: u64) -> CardFacts {
    CardFacts {
        free_bytes,
        shares_host_memory: false,
    }
}

fn plan(free_bytes: u64) -> Result<GpuPlacement, MemoryError> {
    plan_gpu_placement(&expert_model(), true, FILE, CONTEXT, card(free_bytes))
}

#[test]
fn a_card_that_holds_the_model_and_its_context_takes_all_of_it() {
    let placement = plan(with_margin(4_460) + CONTEXT).expect("fits");
    assert_eq!(
        placement,
        GpuPlacement {
            host_expert_layers: 0,
            card_bytes: 4_460,
            host_bytes: 50,
        }
    );
    assert!(!placement.splits_experts());
}

#[test]
fn a_smaller_card_keeps_the_experts_of_the_first_layers_on_the_host() {
    let one_layer_out = plan(with_margin(3_460) + CONTEXT).expect("fits with one layer out");
    assert_eq!(
        one_layer_out,
        GpuPlacement {
            host_expert_layers: 1,
            card_bytes: 3_460,
            host_bytes: 1_050,
        }
    );
    let one_byte_less = plan(with_margin(3_460) + CONTEXT - 1).expect("fits with two out");
    assert_eq!(one_byte_less.host_expert_layers, 2);
    let all_out = plan(with_margin(460) + CONTEXT).expect("fits with every expert out");
    assert_eq!(
        all_out,
        GpuPlacement {
            host_expert_layers: 4,
            card_bytes: 460,
            host_bytes: 4_050,
        }
    );
}

#[test]
fn a_card_too_small_for_the_rest_is_refused_with_both_figures() {
    let needed = with_margin(460) + CONTEXT;
    let refused = plan(needed - 1).expect_err("too small");
    assert!(matches!(
        refused,
        MemoryError::CardTooSmallForNonExperts { needed_bytes, free_bytes }
            if needed_bytes == needed && free_bytes == needed - 1
    ));
}

#[test]
fn the_same_inputs_give_the_same_placement() {
    let free = with_margin(2_000) + CONTEXT;
    assert_eq!(plan(free).expect("fits"), plan(free).expect("fits"));
}

#[test]
fn a_dense_model_keeps_the_rule_of_specs_0004() {
    let dense = vec![
        tensor("token_embd.weight", 50),
        tensor("blk.0.attn_q.weight", 100),
    ];
    let whole = plan_gpu_placement(&dense, false, 150, CONTEXT, card(150)).expect("fits");
    assert_eq!(whole.host_expert_layers, 0);
    let refused = plan_gpu_placement(&dense, false, 151, CONTEXT, card(150)).expect_err("refused");
    assert!(matches!(refused, MemoryError::InsufficientGpuMemory { .. }));
}

#[test]
fn a_gpu_sharing_host_memory_never_splits() {
    let shared = CardFacts {
        free_bytes: FILE,
        shares_host_memory: true,
    };
    let whole = plan_gpu_placement(&expert_model(), true, FILE, CONTEXT, shared).expect("fits");
    assert_eq!(whole.host_expert_layers, 0);
    let small = CardFacts {
        free_bytes: FILE - 1,
        shares_host_memory: true,
    };
    assert!(matches!(
        plan_gpu_placement(&expert_model(), true, FILE, CONTEXT, small),
        Err(MemoryError::InsufficientGpuMemory { .. })
    ));
}

#[test]
fn a_tied_output_is_counted_on_the_card_too() {
    let tensors = vec![
        tensor("token_embd.weight", 50),
        tensor("blk.0.attn_q.weight", 100),
        tensor("blk.0.ffn_up_exps.weight", 1_000),
    ];
    let placement = plan_gpu_placement(&tensors, true, 1_150, 0, card(u64::MAX)).expect("fits");
    assert_eq!(placement.card_bytes, 1_150);
    assert_eq!(placement.host_bytes, 50);
}

#[test]
fn the_host_pattern_names_only_the_chosen_layers_expert_tensors() {
    let pattern = host_expert_pattern(12);
    let text = pattern.to_str().expect("ascii");
    assert!(text.starts_with("^blk\\.(?:0|1|2|3|4|5|6|7|8|9|10|11)\\.(?:"));
    assert!(text.ends_with("\\.(?:weight|bias|scale)$"));
    for name in EXPERT_TENSOR_NAMES {
        assert!(text.contains(name), "{name}");
    }
    assert!(!text.contains("|12|") && !text.contains("|12)"));
}
