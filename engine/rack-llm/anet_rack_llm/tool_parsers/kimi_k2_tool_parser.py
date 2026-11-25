# SPDX-License-Identifier: Apache-2.0

from anet_rack_llm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from anet_rack_llm.entrypoints.openai.responses.protocol import ResponsesRequest
from anet_rack_llm.parser.engine.registered_adapters import KimiK2ParserToolAdapter


class KimiK2ToolParser(KimiK2ParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = "kimi"

    def adjust_request(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ChatCompletionRequest | ResponsesRequest:
        if request.tools and request.tool_choice != "none":
            request.skip_special_tokens = False
        return request
