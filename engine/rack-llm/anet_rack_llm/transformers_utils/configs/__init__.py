# SPDX-License-Identifier: Apache-2.0
"""Model configs may be defined in this directory for the following reasons:

- There is no configuration file defined by HF Hub or Transformers library.
- There is a need to override the existing config to support AnetRackLlm.
- The HF model_type isn't recognized by the Transformers library but can
  be mapped to an existing Transformers config, such as
  deepseek-ai/DeepSeek-V3.2-Exp.
"""

from __future__ import annotations

import importlib

_CLASS_TO_MODULE: dict[str, str] = {
    "Alpamayo2SuperConfig": "anet_rack_llm.transformers_utils.configs.alpamayo2_super",
    "BagelConfig": "anet_rack_llm.transformers_utils.configs.bagel",
    "BailingMoeV3TextConfig": "anet_rack_llm.transformers_utils.configs.bailing_moe_v3_vl",
    "BailingMoeV3VisionConfig": "anet_rack_llm.transformers_utils.configs.bailing_moe_v3_vl",
    "BailingMoeV3VLConfig": "anet_rack_llm.transformers_utils.configs.bailing_moe_v3_vl",
    "BeamConfig": "anet_rack_llm.transformers_utils.configs.beam",
    "ChatGLMConfig": "anet_rack_llm.transformers_utils.configs.chatglm",
    "ColUltraVBertConfig": "anet_rack_llm.transformers_utils.configs.colultravbert",
    "ColQwen3Config": "anet_rack_llm.transformers_utils.configs.colqwen3",
    "OpsColQwen3Config": "anet_rack_llm.transformers_utils.configs.colqwen3",
    "Qwen3VLNemotronEmbedConfig": "anet_rack_llm.transformers_utils.configs.colqwen3",
    "DeepseekVLV2Config": "anet_rack_llm.transformers_utils.configs.deepseek_vl2",
    "DeepseekV41Config": "anet_rack_llm.transformers_utils.configs.deepseek_v41",
    "DoryConfig": "anet_rack_llm.transformers_utils.configs.dory",
    "Dots3NoteConfig": "anet_rack_llm.transformers_utils.configs.dots3_note",
    "K3DSparkConfig": "anet_rack_llm.transformers_utils.configs.k3_dspark",
    "DotsOCRConfig": "anet_rack_llm.transformers_utils.configs.dotsocr",
    "EAGLEConfig": "anet_rack_llm.transformers_utils.configs.eagle",
    "FunAudioChatConfig": "anet_rack_llm.transformers_utils.configs.funaudiochat",
    "FunAudioChatAudioEncoderConfig": "anet_rack_llm.transformers_utils.configs.funaudiochat",
    "HYV4Config": "anet_rack_llm.transformers_utils.configs.hy_v4",
    "IsaacConfig": "anet_rack_llm.transformers_utils.configs.isaac",
    # RWConfig is for the original tiiuae/falcon-40b(-instruct) and
    # tiiuae/falcon-7b(-instruct) models. Newer Falcon models will use the
    # `FalconConfig` class from the official HuggingFace transformers library.
    "RWConfig": "anet_rack_llm.transformers_utils.configs.falcon",
    "MiDashengLMConfig": "anet_rack_llm.transformers_utils.configs.midashenglm",
    "MingV3ASRConfig": "anet_rack_llm.transformers_utils.configs.ming_v3_asr",
    "MiniMaxM3MTPConfig": "anet_rack_llm.transformers_utils.configs.minimax_m3",
    "Moondream3Config": "anet_rack_llm.transformers_utils.configs.moondream3",
    "Moondream3TextConfig": "anet_rack_llm.transformers_utils.configs.moondream3",
    "Moondream3VisionConfig": "anet_rack_llm.transformers_utils.configs.moondream3",
    "Nemotron3_5TranscribeConfig": (
        "anet_rack_llm.transformers_utils.configs.nemotron3_5_transcribe"
    ),
    "MoonViTConfig": "anet_rack_llm.transformers_utils.configs.moonvit",
    "KimiLinearConfig": "anet_rack_llm.transformers_utils.configs.kimi_linear",
    "KimiVLConfig": "anet_rack_llm.transformers_utils.configs.kimi_vl",
    "Lfm3Config": "anet_rack_llm.transformers_utils.configs.lfm3",
    "Lfm3AudioConfig": "anet_rack_llm.transformers_utils.configs.lfm3_audio",
    "Lfm3VlConfig": "anet_rack_llm.transformers_utils.configs.lfm3_vl",
    "Lfm3VlVisionConfig": "anet_rack_llm.transformers_utils.configs.lfm3_vl",
    "MuseSparkTextConfig": "anet_rack_llm.transformers_utils.configs.muse_spark",
    "MuseSparkVisionConfig": "anet_rack_llm.transformers_utils.configs.muse_spark",
    "MuseSparkAudioConfig": "anet_rack_llm.transformers_utils.configs.muse_spark",
    "MuseSparkDSparkConfig": "anet_rack_llm.transformers_utils.configs.muse_spark",
    "MuseSparkConfig": "anet_rack_llm.transformers_utils.configs.muse_spark",
    "KimiK3Config": "anet_rack_llm.transformers_utils.configs.kimi_k3",
    "KimiK3VisionConfig": "anet_rack_llm.transformers_utils.configs.kimi_k3",
    "OpenVLAConfig": "anet_rack_llm.transformers_utils.configs.openvla",
    "OvisConfig": "anet_rack_llm.transformers_utils.configs.ovis",
    "PixelShuffleSiglip2VisionConfig": "anet_rack_llm.transformers_utils.configs.isaac",
    "RadioConfig": "anet_rack_llm.transformers_utils.configs.radio",
    "RicursiveConfig": "anet_rack_llm.transformers_utils.configs.ricursive",
    "SpeculatorsConfig": "anet_rack_llm.transformers_utils.configs.speculators",
    "UltravoxConfig": "anet_rack_llm.transformers_utils.configs.ultravox",
    "UnlimitedOCRConfig": "anet_rack_llm.transformers_utils.configs.unlimited_ocr",
    "Step3VLConfig": "anet_rack_llm.transformers_utils.configs.step3_vl",
    "Step3VisionEncoderConfig": "anet_rack_llm.transformers_utils.configs.step3_vl",
    "Step3TextConfig": "anet_rack_llm.transformers_utils.configs.step3_vl",
    "PerceptionEncoderConfig": "anet_rack_llm.transformers_utils.configs.step5",
    "Step5Config": "anet_rack_llm.transformers_utils.configs.step5",
    "Step5VLConfig": "anet_rack_llm.transformers_utils.configs.step5",
    "FlintConfig": "anet_rack_llm.models.flint.configs",
    "InklingModelConfig": "anet_rack_llm.models.inkling.configs",
    "InklingAudioConfig": "anet_rack_llm.models.inkling.configs",
    "InklingVisionConfig": "anet_rack_llm.models.inkling.configs",
    "InklingMMConfig": "anet_rack_llm.models.inkling.configs",
    # Upstream Transformers classes registered in _CONFIG_REGISTRY
    "DeepseekV3Config": "transformers",
    "HyperCLOVAXConfig": "transformers",
    "Kimi_K25Config": "transformers",
    "MiniMaxM3VLConfig": "transformers",
    "Step3p7TextConfig": "transformers",
}

__all__ = [
    "Alpamayo2SuperConfig",
    "BagelConfig",
    "BailingMoeV3TextConfig",
    "BailingMoeV3VisionConfig",
    "BailingMoeV3VLConfig",
    "BeamConfig",
    "ChatGLMConfig",
    "ColUltraVBertConfig",
    "ColQwen3Config",
    "OpsColQwen3Config",
    "Qwen3VLNemotronEmbedConfig",
    "DeepseekVLV2Config",
    "DeepseekV3Config",
    "DoryConfig",
    "Dots3NoteConfig",
    "K3DSparkConfig",
    "DotsOCRConfig",
    "EAGLEConfig",
    "FunAudioChatConfig",
    "FunAudioChatAudioEncoderConfig",
    "HYV4Config",
    "HyperCLOVAXConfig",
    "IsaacConfig",
    "RWConfig",
    "MiDashengLMConfig",
    "MingV3ASRConfig",
    "MiniMaxM3MTPConfig",
    "MiniMaxM3VLConfig",
    "Moondream3Config",
    "Moondream3TextConfig",
    "Moondream3VisionConfig",
    "Nemotron3_5TranscribeConfig",
    "MoonViTConfig",
    "KimiLinearConfig",
    "KimiVLConfig",
    "Kimi_K25Config",
    "Lfm3Config",
    "Lfm3AudioConfig",
    "Lfm3VlConfig",
    "Lfm3VlVisionConfig",
    "MuseSparkTextConfig",
    "MuseSparkVisionConfig",
    "MuseSparkAudioConfig",
    "MuseSparkDSparkConfig",
    "MuseSparkConfig",
    "KimiK3Config",
    "KimiK3VisionConfig",
    "OpenVLAConfig",
    "OvisConfig",
    "PixelShuffleSiglip2VisionConfig",
    "RadioConfig",
    "RicursiveConfig",
    "SpeculatorsConfig",
    "UltravoxConfig",
    "UnlimitedOCRConfig",
    "Step3VLConfig",
    "Step3VisionEncoderConfig",
    "Step3TextConfig",
    "Step3p7TextConfig",
    "PerceptionEncoderConfig",
    "Step5Config",
    "Step5VLConfig",
    "FlintConfig",
    "InklingModelConfig",
    "InklingAudioConfig",
    "InklingVisionConfig",
    "InklingMMConfig",
]


def __getattr__(name: str):
    if name in _CLASS_TO_MODULE:
        module_name = _CLASS_TO_MODULE[name]
        module = importlib.import_module(module_name)
        return getattr(module, name)

    raise AttributeError(f"module 'configs' has no attribute '{name}'")


def __dir__():
    return sorted(list(__all__))
