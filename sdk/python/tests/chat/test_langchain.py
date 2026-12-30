"""LangChain's chat model over the service (specs/0055, PY-9)."""

import asyncio

from conftest import NO_THINKING, setting
from langchain_core.tools import tool

from antinet.integrations.langchain import ChatAntinet


@tool
def get_weather(city: str) -> str:
    """The current weather in a city."""
    return f"Sunny in {city}"


def chat_model(**settings) -> ChatAntinet:
    return ChatAntinet(
        model=setting("ANET_TEST_MODEL_NAME"), temperature=0, extra_body=NO_THINKING, **settings
    )


def test_chat_antinet_invokes_streams_and_binds_tools():
    model = chat_model(max_tokens=12)
    reply = model.invoke("Describe a boiler feed pump in one sentence.")
    assert reply.content.strip()

    streamed = "".join(chunk.content for chunk in model.stream("Name one kind of valve."))
    assert streamed.strip()

    with_tools = chat_model(max_tokens=64).bind_tools([get_weather], tool_choice="required")
    called = with_tools.invoke("What is the weather in Izmir?")
    assert called.tool_calls[0]["name"] == "get_weather"
    assert "city" in called.tool_calls[0]["args"]


def test_chat_antinet_runs_under_asyncio():
    reply = asyncio.run(chat_model(max_tokens=8).ainvoke("Say hello."))
    assert reply.content.strip()
