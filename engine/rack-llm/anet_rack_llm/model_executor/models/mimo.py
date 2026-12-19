"""Inference-only MiMo model compatible with HuggingFace weights."""

from collections.abc import Iterable
from itertools import islice

import torch
import torch.nn as nn

from anet_rack_llm.compilation.decorators import support_torch_compile
from anet_rack_llm.config import AnetRackLlmConfig
from anet_rack_llm.distributed import get_pp_group
from anet_rack_llm.logger import init_logger
from anet_rack_llm.model_executor.layers.logits_processor import LogitsProcessor
from anet_rack_llm.model_executor.layers.vocab_parallel_embedding import ParallelLanguageModelHead
from anet_rack_llm.model_executor.models.qwen2 import Qwen2ForCausalLM, Qwen2Model
from anet_rack_llm.sequence import IntermediateTensors

from .utils import AutoWeightsLoader, PPMissingLayer, WeightsMapper, maybe_prefix

logger = init_logger(__name__)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class MiMoModel(Qwen2Model):
    supports_aux_hidden_states_over_pp = False

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
            )
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states = hidden_states + residual
        return hidden_states


class MiMoForCausalLM(Qwen2ForCausalLM, nn.Module):
    # MTP layers are loaded by the draft model, not the main model.
    hf_to_anet_rack_llm_mapper = WeightsMapper(orig_to_new_prefix={"model.mtp_layers.": None})

    def __init__(self, *, anet_rack_llm_config: AnetRackLlmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        config = anet_rack_llm_config.model_config.hf_config
        quant_config = anet_rack_llm_config.quant_config

        self.config = config

        self.quant_config = quant_config

        self.model = MiMoModel(
            anet_rack_llm_config=anet_rack_llm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLanguageModelHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_anet_rack_llm_mapper)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        hidden_states = self.model.norm(hidden_states)
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits
