from anet_rack_llm.config import AnetRackLlmConfig
from anet_rack_llm.model_executor.layers.logits_processor import LogitsProcessor
from anet_rack_llm.model_executor.models.llama import (
    LlamaForCausalLM,
)


class TeleFLMForCausalLM(LlamaForCausalLM):
    def __init__(self, *, anet_rack_llm_config: AnetRackLlmConfig, prefix: str = ""):
        super().__init__(anet_rack_llm_config=anet_rack_llm_config, prefix=prefix)
        # mup
        self.use_mup = self.config.use_mup
        if self.use_mup:
            self.mup_scale_factor = self.config.mup_scale_factor
            self.output_mult = self.config.output_mult / self.mup_scale_factor
            logit_scale = self.output_mult
            self.logits_processor = LogitsProcessor(
                self.config.vocab_size, scale=logit_scale
            )
