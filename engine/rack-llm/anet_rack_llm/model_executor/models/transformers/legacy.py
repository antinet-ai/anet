"""Transformers modeling backend mixin for legacy models."""

from typing import TYPE_CHECKING

import torch

from anet_rack_llm.model_executor.models.utils import WeightsMapper
from anet_rack_llm.sequence import IntermediateTensors

from .base import Base

if TYPE_CHECKING:
    from anet_rack_llm.config import AnetRackLlmConfig


class LegacyMixin(Base):
    def __init__(self, *, anet_rack_llm_config: "AnetRackLlmConfig", prefix: str = ""):
        super().__init__(anet_rack_llm_config=anet_rack_llm_config, prefix=prefix)

        self.hf_to_anet_rack_llm_mapper |= WeightsMapper(
            # Drop unsupported/unwanted output embeddings layers.
            orig_to_new_prefix={
                "model.lm_head.": None,
                "model.predictions.": None,
                "model.qa_outputs.": None,
                "model.embeddings_project.": None,
                "model.discriminator_predictions.": None,
            },
            orig_to_new_substr={
                # Some encoder models have the position_ids buffer in the checkpoint.
                # AnetRackLlm always passes position_ids as an argument, so drop the buffer.
                "position_ids": None,
                # Some encoder models have the bias of the final classifier layer in
                # the checkpoint. AnetRackLlm does not use this bias, so drop it.
                "score.bias": None,
            },
        )

        # roberta-like models an extra padding in positions.
        # FIXME(Isotr0py): This is quite hacky for roberta edge case,
        # we should find a better way to handle this.
        self.is_roberta = "roberta" in self.text_config.model_type
        self.padding_idx = self.text_config.pad_token_id

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        if self.is_roberta:
            # RoBERTa positions start at padding_idx + 1.
            # Non-in-place add to avoid mutating the persistent GPU buffer --
            # in-place += would accumulate on CUDA graph padding slots.
            positions = positions + self.padding_idx + 1
        return super().forward(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
