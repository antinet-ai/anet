"""Chat through the official OpenAI SDK over the socket (specs/0055, PY-1
to PY-3, PY-7), as the bound program and as a logged-in person."""

import asyncio
import time

import pytest
from conftest import NO_THINKING, setting

import antinet

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
QUESTION = [{"role": "user", "content": "Describe a boiler feed pump in one sentence."}]


def test_the_program_chats_streams_and_calls_a_tool():
    model = setting("ANET_TEST_MODEL_NAME")
    with antinet.connect() as client:
        openai = client.openai()
        completion = openai.chat.completions.create(
            model=model, messages=QUESTION, max_tokens=12, temperature=0, extra_body=NO_THINKING
        )
        assert completion.choices[0].message.content.strip()
        assert completion.usage.completion_tokens <= 12

        pieces = []
        finish = None
        for chunk in openai.chat.completions.create(
            model=model, messages=QUESTION, max_tokens=12, temperature=0, stream=True, extra_body=NO_THINKING
        ):
            if chunk.choices:
                pieces.append(chunk.choices[0].delta.content or "")
                finish = chunk.choices[0].finish_reason or finish
        assert "".join(pieces).strip()
        assert finish in ("stop", "length")

        called = openai.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "What is the weather in Izmir?"}],
            tools=[WEATHER_TOOL],
            tool_choice="required",
            max_tokens=64,
            temperature=0,
            extra_body=NO_THINKING,
        )
        call = called.choices[0].message.tool_calls[0]
        assert call.function.name == "get_weather"
        assert "city" in call.function.arguments


def test_the_async_client_chats():
    model = setting("ANET_TEST_MODEL_NAME")

    async def chat() -> str:
        async with antinet.connect_async() as client:
            completion = await client.openai().chat.completions.create(
                model=model, messages=QUESTION, max_tokens=8, temperature=0, extra_body=NO_THINKING
            )
            return completion.choices[0].message.content

    assert asyncio.run(chat()).strip()


def test_a_persons_session_outlives_an_idle_connection():
    person, password = setting("ANET_TEST_PERSON"), setting("ANET_TEST_PASSWORD")
    with antinet.connect() as client:
        client.login(person, password)
        assert client.status()["threads"] >= 1
        # httpx closes an idle connection after five seconds by default,
        # which would end the person's session.
        time.sleep(6)
        assert client.status()["threads"] >= 1
        completion = client.openai().chat.completions.create(
            model=setting("ANET_TEST_MODEL_NAME"),
            messages=QUESTION,
            max_tokens=4,
            extra_body=NO_THINKING,
        )
        assert completion.choices
        client.logout()


def test_refusals_are_antinet_errors_with_the_service_code():
    with antinet.connect() as client:
        with pytest.raises(antinet.AntinetError) as refused:
            client.login(setting("ANET_TEST_PERSON"), "not the password")
        assert refused.value.status == 401
        with pytest.raises(antinet.AntinetError) as unknown:
            client.load_task("no-such-task")
        assert unknown.value.status in (404, 503)
        assert unknown.value.code
