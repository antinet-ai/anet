# SPDX-License-Identifier: Apache-2.0
"""Concrete adapter classes for each registered parser engine.

These are created via :func:`make_adapters` and exposed as module-level
names so that :class:`ReasoningParserManager` and
:class:`ToolParserManager` can load them lazily.
"""

from anet_rack_llm.parser.deepseek_v4 import DeepSeekV4Parser
from anet_rack_llm.parser.deepseek_v32 import DeepSeekV32Parser
from anet_rack_llm.parser.deepseek_v41 import DeepSeekV41Parser
from anet_rack_llm.parser.engine.adapters import make_adapters
from anet_rack_llm.parser.gemma4 import Gemma4Parser
from anet_rack_llm.parser.glm47_moe import Glm47MoeParser
from anet_rack_llm.parser.granite import GraniteParser
from anet_rack_llm.parser.granite_thinking import GraniteThinkingParser
from anet_rack_llm.parser.granite_toolcall import GraniteToolCallParser
from anet_rack_llm.parser.inkling import InklingParser
from anet_rack_llm.parser.kimi_k2 import KimiK2Parser
from anet_rack_llm.parser.llama_json import LlamaJsonParser
from anet_rack_llm.parser.mimo import MiMoParser
from anet_rack_llm.parser.minimax_m2 import MinimaxM2Parser
from anet_rack_llm.parser.minimax_m3 import MinimaxM3Parser
from anet_rack_llm.parser.mistral import MistralParser
from anet_rack_llm.parser.nemotron_v3 import NemotronV3Parser
from anet_rack_llm.parser.plamo3 import Plamo3Parser
from anet_rack_llm.parser.qwen3 import Qwen3Parser
from anet_rack_llm.parser.ripple import RippleParser
from anet_rack_llm.parser.seed_oss import SeedOssParser
from anet_rack_llm.parser.step3p5 import Step3p5Parser
from anet_rack_llm.parser.zaya import ZayaParser

(
    DeepSeekV32ParserReasoningAdapter,
    DeepSeekV32ParserToolAdapter,
) = make_adapters(DeepSeekV32Parser)

(
    DeepSeekV4ParserReasoningAdapter,
    DeepSeekV4ParserToolAdapter,
) = make_adapters(DeepSeekV4Parser)

(
    DeepSeekV41ParserReasoningAdapter,
    DeepSeekV41ParserToolAdapter,
) = make_adapters(DeepSeekV41Parser)

(
    MinimaxM2ParserReasoningAdapter,
    MinimaxM2ParserToolAdapter,
) = make_adapters(MinimaxM2Parser)

(
    MinimaxM3ParserReasoningAdapter,
    MinimaxM3ParserToolAdapter,
) = make_adapters(MinimaxM3Parser)

(
    Gemma4ParserReasoningAdapter,
    Gemma4ParserToolAdapter,
) = make_adapters(Gemma4Parser)

(
    GraniteParserReasoningAdapter,
    GraniteParserToolAdapter,
) = make_adapters(GraniteParser)

(
    LlamaJsonParserReasoningAdapter,
    LlamaJsonParserToolAdapter,
) = make_adapters(LlamaJsonParser)

(
    GraniteThinkingParserReasoningAdapter,
    GraniteThinkingParserToolAdapter,
) = make_adapters(GraniteThinkingParser)

(
    GraniteToolCallParserReasoningAdapter,
    GraniteToolCallParserToolAdapter,
) = make_adapters(GraniteToolCallParser)

(
    NemotronV3ParserReasoningAdapter,
    NemotronV3ParserToolAdapter,
) = make_adapters(NemotronV3Parser)

(
    Qwen3ParserReasoningAdapter,
    Qwen3ParserToolAdapter,
) = make_adapters(Qwen3Parser)

(
    ZayaParserReasoningAdapter,
    ZayaParserToolAdapter,
) = make_adapters(ZayaParser)

(
    MiMoParserReasoningAdapter,
    MiMoParserToolAdapter,
) = make_adapters(MiMoParser)

(
    SeedOssParserReasoningAdapter,
    SeedOssParserToolAdapter,
) = make_adapters(SeedOssParser)

(
    Step3p5ParserReasoningAdapter,
    Step3p5ParserToolAdapter,
) = make_adapters(Step3p5Parser)

(
    Glm47MoeParserReasoningAdapter,
    Glm47MoeParserToolAdapter,
) = make_adapters(Glm47MoeParser)

(
    KimiK2ParserReasoningAdapter,
    KimiK2ParserToolAdapter,
) = make_adapters(KimiK2Parser)

(
    InklingParserReasoningAdapter,
    InklingParserToolAdapter,
) = make_adapters(InklingParser)

(
    MistralParserReasoningAdapter,
    MistralParserToolAdapter,
) = make_adapters(MistralParser)

(
    Plamo3ParserReasoningAdapter,
    Plamo3ParserToolAdapter,
) = make_adapters(Plamo3Parser)

(
    RippleParserReasoningAdapter,
    RippleParserToolAdapter,
) = make_adapters(RippleParser)
