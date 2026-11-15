# /// script
# requires-python = ">=3.12"
# dependencies = ["openai==3.51.0", "anthropic==2.8.0", "httpx==0.28.1", "httpx2==2.16.0"]
# ///
"""The official OpenAI and Anthropic Python SDKs against the anet service
(specs/0050, RSP-6, RSP-7, RSP-8, RSP-12).

Run by the ignored test `the_official_sdks_read_the_answers` in
`tests/model.rs`, which starts the service on the test model and sets
ANET_SOCKET, ANET_TEST_PERSON, ANET_TEST_PASSWORD and ANET_TEST_MODEL_NAME.
Every check raises on failure, so the exit status is the verdict.
"""

import json
import os

import anthropic
import httpx
import httpx2
import openai

SOCKET = os.environ["ANET_SOCKET"]
PERSON = os.environ["ANET_TEST_PERSON"]
PASSWORD = os.environ["ANET_TEST_PASSWORD"]
MODEL = os.environ["ANET_TEST_MODEL_NAME"]
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "The current weather in a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
    "strict": True,
}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def logged_in_client(http_module):
    """One connection to the socket, kept open: the service binds a
    person's session token to the connection it logged in on. The OpenAI
    SDK takes an `httpx` client and the Anthropic SDK an `httpx2` one."""
    http = http_module.Client(
        transport=http_module.HTTPTransport(uds=SOCKET),
        limits=http_module.Limits(max_connections=1, max_keepalive_connections=1),
        timeout=120.0,
    )
    login = http.post("http://anet/v1/login", json={"name": PERSON, "password": PASSWORD})
    login.raise_for_status()
    return http, login.json()["token"]


def check_responses(client: openai.OpenAI) -> None:
    question = "Describe a boiler feed pump in two sentences."
    response = client.responses.create(
        model=MODEL,
        instructions="You are a helpful assistant.",
        input=question,
        max_output_tokens=8,
        temperature=0,
        extra_body=NO_THINKING,
    )
    check(response.id.startswith("resp_"), f"id {response.id}")
    check(response.status == "incomplete", f"status {response.status}")
    check(response.incomplete_details.reason == "max_output_tokens", "incomplete reason")
    check(response.output_text.strip() != "", "no text")
    usage = response.usage
    details = usage.input_tokens_details
    check(
        details.cached_tokens + details.cache_write_tokens == usage.input_tokens,
        f"usage {usage}",
    )
    counted = client.responses.input_tokens.count(
        model=MODEL,
        instructions="You are a helpful assistant.",
        input=question,
        extra_body=NO_THINKING,
    )
    check(counted.input_tokens == usage.input_tokens, f"count {counted} against {usage}")
    print(f"responses: {usage.input_tokens} input tokens, counted {counted.input_tokens}")

    # The SDK's final-response helper needs `response.completed`, so this
    # stream has room to finish.
    with client.responses.stream(
        model=MODEL,
        input="Name one kind of valve. Answer with the name only.",
        max_output_tokens=48,
        temperature=0,
        extra_body=NO_THINKING,
    ) as stream:
        deltas = "".join(
            event.delta for event in stream if event.type == "response.output_text.delta"
        )
        final = stream.get_final_response()
    check(final.status == "completed", f"status {final.status}")
    check(deltas == final.output_text, f"streamed {deltas!r} against {final.output_text!r}")
    print(f"stream: {deltas!r}, status {final.status}")

    capped = client.responses.create(
        model=MODEL,
        input="Describe a boiler feed pump in detail.",
        max_output_tokens=4,
        temperature=0,
        stream=True,
        extra_body=NO_THINKING,
    )
    events = list(capped)
    check(
        [event.sequence_number for event in events] == list(range(len(events))),
        "sequence numbers",
    )
    last = events[-1]
    check(last.type == "response.incomplete", f"last event {last.type}")
    check(last.response.incomplete_details.reason == "max_output_tokens", "incomplete reason")
    print(f"capped stream: {len(events)} events, ends {last.type}")

    called = client.responses.create(
        model=MODEL,
        input="What is the weather in Oslo?",
        tools=[WEATHER_TOOL],
        tool_choice="required",
        max_output_tokens=96,
        temperature=0,
        extra_body=NO_THINKING,
    )
    calls = [item for item in called.output if item.type == "function_call"]
    check(len(calls) >= 1, f"no call in {called.output}")
    arguments = json.loads(calls[0].arguments)
    check(isinstance(arguments.get("city"), str), f"arguments {arguments}")
    print(f"function call: {calls[0].name}({calls[0].arguments})")

    structured = client.responses.create(
        model=MODEL,
        input="Give the name and the pressure in bar of one boiler feed pump.",
        text={
            "format": {
                "type": "json_schema",
                "name": "pump",
                "schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "bar": {"type": "number"}},
                    "required": ["name", "bar"],
                    "additionalProperties": False,
                },
                "strict": True,
            }
        },
        max_output_tokens=64,
        temperature=0,
        extra_body=NO_THINKING,
    )
    pump = json.loads(structured.output_text)
    check(set(pump) == {"name", "bar"}, f"answer {pump}")
    print(f"json_schema: {pump}")

    try:
        client.responses.create(model=MODEL, input="hi", previous_response_id="resp_1")
    except openai.BadRequestError as error:
        check(error.status_code == 400, f"status {error.status_code}")
        check(error.body["param"] == "previous_response_id", f"body {error.body}")
        print(f"refusal: {error.body['type']} on {error.body['param']}")
    else:
        raise AssertionError("previous_response_id was not refused")


def check_messages_count(client: anthropic.Anthropic) -> None:
    system = "You are a helpful assistant."
    messages = [{"role": "user", "content": "Name one valve type."}]
    counted = client.messages.count_tokens(
        model=MODEL, system=system, messages=messages, extra_body=NO_THINKING
    )
    answered = client.messages.create(
        model=MODEL,
        system=system,
        messages=messages,
        max_tokens=4,
        # SDK 2.8.0 no longer names `temperature`; the service still reads it.
        extra_body={"temperature": 0, **NO_THINKING},
    )
    check(
        counted.input_tokens == answered.usage.input_tokens,
        f"count {counted.input_tokens} against {answered.usage.input_tokens}",
    )
    print(f"messages count: {counted.input_tokens} input tokens")


def main() -> None:
    http, token = logged_in_client(httpx)
    check_responses(
        openai.OpenAI(base_url="http://anet/v1", api_key=token, http_client=http, max_retries=0)
    )
    http, token = logged_in_client(httpx2)
    check_messages_count(
        anthropic.Anthropic(base_url="http://anet", api_key=token, http_client=http, max_retries=0)
    )
    print("all SDK checks passed")


if __name__ == "__main__":
    main()
