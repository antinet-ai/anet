# SPDX-License-Identifier: Apache-2.0
"""Multi-modal processors may be defined in this directory for the following
reasons:

- There is no processing file defined by HF Hub or Transformers library.
- There is a need to override the existing processor to support AnetRackLlm.
"""

import importlib

__all__ = [
    "BagelProcessor",
    "CohereASRProcessor",
    "DeepseekVLV2Processor",
    "FireRedASR2Processor",
    "FunASRProcessor",
    "GLM4VProcessor",
    "H2OVLProcessor",
    "Moondream3Processor",
    "IsaacProcessor",
    "KimiAudioProcessor",
    "KimiK25Processor",
    "KimiK3Processor",
    "Lfm3AudioProcessor",
    "Lfm3VlProcessor",
    "MiMoOmniProcessor",
    "MingASRFeatureExtractor",
    "MiniCPMOProcessor",
    "MiniCPMVProcessor",
    "MiniMaxM3VLImageProcessor",
    "MiniMaxM3VLVideoProcessor",
    "MiniMaxVLProcessor",
    "MistralCommonPixtralProcessor",
    "MistralCommonVoxtralProcessor",
    "NanoNemotronVLProcessor",
    "NemotronVLProcessor",
    "LlamaNemotronVLEmbedProcessor",
    "NVLMProcessor",
    "OpenVLAProcessor",
    "OvisProcessor",
    "Ovis2_5Processor",
    "Step3VLProcessor",
]

_CLASS_TO_MODULE: dict[str, str] = {
    "BagelProcessor": "anet_rack_llm.transformers_utils.processors.bagel",
    "CohereASRProcessor": "anet_rack_llm.transformers_utils.processors.cohere_asr",
    "DeepseekVLV2Processor": "anet_rack_llm.transformers_utils.processors.deepseek_vl2",
    "FireRedASR2Processor": "anet_rack_llm.transformers_utils.processors.fireredasr2",
    "FunASRProcessor": "anet_rack_llm.transformers_utils.processors.funasr",
    "GLM4VProcessor": "anet_rack_llm.transformers_utils.processors.glm4v",
    "H2OVLProcessor": "anet_rack_llm.transformers_utils.processors.h2ovl",
    "IsaacProcessor": "anet_rack_llm.transformers_utils.processors.isaac",
    "KimiAudioProcessor": "anet_rack_llm.transformers_utils.processors.kimi_audio",
    "KimiK25Processor": "anet_rack_llm.transformers_utils.processors.kimi_k25",
    "KimiK3Processor": "anet_rack_llm.transformers_utils.processors.kimi_k3",
    "Lfm3AudioProcessor": "anet_rack_llm.transformers_utils.processors.lfm3_audio",
    "Lfm3VlProcessor": "anet_rack_llm.transformers_utils.processors.lfm3_vl",
    "MiMoOmniProcessor": "anet_rack_llm.transformers_utils.processors.mimo_v2_omni",
    "MingASRFeatureExtractor": "anet_rack_llm.transformers_utils.processors.ming_audio",
    "MiniCPMOProcessor": "anet_rack_llm.transformers_utils.processors.minicpmo",
    "MiniCPMVProcessor": "anet_rack_llm.transformers_utils.processors.minicpmv",
    "MiniMaxM3VLImageProcessor": "anet_rack_llm.transformers_utils.processors.minimax_m3",
    "MiniMaxM3VLVideoProcessor": "anet_rack_llm.transformers_utils.processors.minimax_m3",
    "MiniMaxVLProcessor": "anet_rack_llm.transformers_utils.processors.minimax_m3",
    "MistralCommonPixtralProcessor": "anet_rack_llm.transformers_utils.processors.pixtral",
    "MistralCommonVoxtralProcessor": "anet_rack_llm.transformers_utils.processors.voxtral",
    "Moondream3Processor": "anet_rack_llm.transformers_utils.processors.moondream3",
    "NanoNemotronVLProcessor": "anet_rack_llm.transformers_utils.processors.nano_nemotron_vl",
    "NemotronVLProcessor": "anet_rack_llm.transformers_utils.processors.nemotron_vl",
    "LlamaNemotronVLEmbedProcessor": "anet_rack_llm.transformers_utils.processors.nemotron_vl",
    "NVLMProcessor": "anet_rack_llm.transformers_utils.processors.nvlm_d",
    "OpenVLAProcessor": "anet_rack_llm.transformers_utils.processors.openvla",
    "OvisProcessor": "anet_rack_llm.transformers_utils.processors.ovis",
    "Ovis2_5Processor": "anet_rack_llm.transformers_utils.processors.ovis2_5",
    "Step3VLProcessor": "anet_rack_llm.transformers_utils.processors.step3_vl",
}


def __getattr__(name: str):
    if name in _CLASS_TO_MODULE:
        module_name = _CLASS_TO_MODULE[name]
        module = importlib.import_module(module_name)
        return getattr(module, name)

    raise AttributeError(f"module 'processors' has no attribute '{name}'")


def __dir__():
    return sorted(list(__all__))
