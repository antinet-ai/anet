# SPDX-License-Identifier: Apache-2.0


from transformers import SmolVLMProcessor

from anet_rack_llm.config import AnetRackLlmConfig
from anet_rack_llm.multimodal import MULTIMODAL_REGISTRY

from .idefics3 import Idefics3DummyInputsBuilder as SmolVLMDummyInputsBuilder
from .idefics3 import Idefics3ForConditionalGeneration, Idefics3ProcessingInfo
from .idefics3 import Idefics3MultiModalProcessor as SmolVLMMultiModalProcessor


class SmolVLMProcessingInfo(Idefics3ProcessingInfo):
    def get_hf_processor(self, **kwargs: object) -> SmolVLMProcessor:
        return self.ctx.get_hf_processor(SmolVLMProcessor, **kwargs)

    def _get_image_token(self, processor: SmolVLMProcessor) -> tuple[str, str, str]:
        image_token = processor.image_token
        fake_image_token = processor.fake_image_token
        global_image_token = processor.global_image_token
        return image_token, fake_image_token, global_image_token


@MULTIMODAL_REGISTRY.register_processor(
    SmolVLMMultiModalProcessor,
    info=SmolVLMProcessingInfo,
    dummy_inputs=SmolVLMDummyInputsBuilder,
)
class SmolVLMForConditionalGeneration(Idefics3ForConditionalGeneration):
    def __init__(self, *, anet_rack_llm_config: AnetRackLlmConfig, prefix: str = ""):
        super().__init__(
            anet_rack_llm_config=anet_rack_llm_config,
            prefix=prefix,
        )
