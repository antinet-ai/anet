# SPDX-License-Identifier: Apache-2.0
from argparse import Namespace
from typing import Any

from starlette.datastructures import State

from anet_rack_llm.engine.protocol import EngineClient
from anet_rack_llm.entrypoints.serve.utils.request_logger import RequestLogger
from anet_rack_llm.tasks import SupportedTask

from .serving import OpenAIServingDecisions
from .strategies import ReadContext, ReadStrategy, select_read_strategy


def init_decisions_state(
    engine_client: EngineClient,
    state: State,
    args: Namespace,
    request_logger: RequestLogger | None,
    chat_template: str | None,
    default_chat_template_kwargs: dict[str, Any],
    supported_tasks: tuple[SupportedTask, ...],
) -> ReadStrategy | None:
    state.openai_serving_decisions = None
    try:
        strategy_cls = select_read_strategy(engine_client.model_config, supported_tasks)
        strategy = strategy_cls(
            ReadContext(
                engine_client=engine_client,
                online_renderer=state.online_renderer,
                chat_template=chat_template,
                chat_template_content_format=args.chat_template_content_format,
                default_chat_template_kwargs=default_chat_template_kwargs,
            )
        )
    except ValueError:
        return None

    if strategy.task == "generate":
        state.openai_serving_decisions = OpenAIServingDecisions(
            state.openai_serving_models,
            strategy,
            request_logger=request_logger,
        )
    return strategy
