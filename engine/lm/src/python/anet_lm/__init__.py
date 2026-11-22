# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""openvino anet_lm module namespace, exposing pipelines and configs to create these pipelines."""

import os

import openvino  # add_dll_directory for openvino lib

if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(os.path.dirname(__file__))

from .py_anet_lm import (
    DecodedResults,
    EncodedResults,
    RawPerfMetrics,
    PerfMetrics,
    StreamerBase,
    OmniSpeechStreamerBase,
    get_version,
    StreamingStatus,
    TextStreamer,
    TextParserStreamer,
)

from .py_anet_lm import (
    Parser,
    VLLMParserWrapper,
    ReasoningParser,
    DeepSeekR1ReasoningParser,
    Phi4ReasoningParser,
    Llama3JsonToolParser,
    Llama3PythonicToolParser,
    IncrementalParser,
    ReasoningIncrementalParser,
    DeepSeekR1ReasoningIncrementalParser,
    Phi4ReasoningIncrementalParser,
)

__version__ = get_version()

# VLM pipeline

from .py_anet_lm import (
    VLMPipeline,
    VLMPipelineBase,
    VLMDecodedResults,
    VideoMetadata,
)

# Omni pipeline (Qwen3-Omni text + speech)

from .py_anet_lm import (
    OmniDecodedResults,
    OmniPipeline,
    OmniTalkerSpeechConfig,
    Talker,
    TalkerBase,
    TalkerPerfMetrics,
    TalkerResults,
)

# LLM pipeline
from .py_anet_lm import (
    LLMPipeline,
    draft_model,
)

# LoRA
from .py_anet_lm import Adapter, AdapterConfig

# Generation config
from .py_anet_lm import (
    GenerationConfig,
    StructuralTagItem,
    StructuralTagsConfig,
    StructuredOutputConfig,
    StopCriteria,
)

# Chat history
from .py_anet_lm import ChatHistory

# Tokenizers
from .py_anet_lm import TokenizedInputs, Tokenizer

# ASR pipeline
from .py_anet_lm import (
    ASRDecodedResultChunk,
    ASRDecodedResults,
    ASRGenerationConfig,
    ASRPerfMetrics,
    ASRPipeline,
    ASRRawPerfMetrics,
    WhisperGenerationConfig,
    WhisperPipeline,
    WhisperRawPerfMetrics,
    WhisperPerfMetrics,
    WhisperWordTiming,
)

# Image generation
from .py_anet_lm import (
    CLIPTextModel,
    CLIPTextModelWithProjection,
    Qwen3TextEncoder,
    Qwen2_5_VLForConditionalGeneration,
    QwenImageTransformer2DModel,
    T5EncoderModel,
    UNet2DConditionModel,
    Flux2Transformer2DModel,
    FluxTransformer2DModel,
    ZImageTransformer2DModel,
    SD3Transformer2DModel,
    AutoencoderKL,
    Text2ImagePipeline,
    Image2ImagePipeline,
    InpaintingPipeline,
    Scheduler,
    ImageGenerationConfig,
    Generator,
    CppStdGenerator,
    TorchGenerator,
    ImageGenerationPerfMetrics,
    RawImageGenerationPerfMetrics,
    TaylorSeerCacheConfig,
)

# Video generation
from .py_anet_lm import (
    LTXVideoTransformer3DModel,
    AutoencoderKLLTXVideo,
    Text2VideoPipeline,
    VideoGenerationConfig,
    VideoGenerationResult,
    VideoGenerationPerfMetrics,
)

# Continuous batching
from .py_anet_lm import (
    ContinuousBatchingPipeline,
    GenerationFinishReason,
    GenerationResult,
    GenerationStatus,
    SchedulerConfig,
    CacheEvictionConfig,
    AggregationMode,
    SparseAttentionMode,
    SparseAttentionConfig,
    KVCrushAnchorPointMode,
    KVCrushConfig,
)

# RAG
from .py_anet_lm import EmbedResult, EmbeddingPipeline, TextEmbeddingPipeline, TextRerankPipeline

# Speech generation
from .py_anet_lm import (
    SpeechGenerationConfig,
    SpeechGenerationPerfMetrics,
    Text2SpeechDecodedResults,
    Text2SpeechPipeline,
)
