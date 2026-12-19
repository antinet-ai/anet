"""Inference-only Erine model compatible with HuggingFace weights."""

from anet_rack_llm.compilation.decorators import support_torch_compile
from anet_rack_llm.config import AnetRackLlmConfig
from anet_rack_llm.model_executor.models.llama import LlamaForCausalLM

from .utils import PPMissingLayer


@support_torch_compile(
    # set dynamic_arg_dims to support mrope
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class Ernie4_5ForCausalLM(LlamaForCausalLM):
    def __init__(self, *, anet_rack_llm_config: AnetRackLlmConfig, prefix: str = ""):
        super().__init__(anet_rack_llm_config=anet_rack_llm_config, prefix=prefix)
        # Hack Llama model to fit HF format Ernie4.5 dense implementation
        # Attention difference between Ernie and Llama:
        # 1. rotary_dim and no Neox style.
        # 2. There is no bias for o_proj in attention
        for layer in self.model.layers:
            if not isinstance(layer, PPMissingLayer):
                layer.self_attn.rotary_emb.is_neox_style = False
                layer.self_attn.o_proj.bias = None
                layer.self_attn.o_proj.skip_bias_add = True
