# /// script
# requires-python = ">=3.12"
# dependencies = ["openai==3.51.0", "anthropic==2.8.0", "httpx==0.28.1", "httpx2==2.16.0"]
# ///
"""The official OpenAI and Anthropic Python SDKs against the anet service
(specs/0050, RSP-6, RSP-7, RSP-8, RSP-12).

Run by the ignored test `the_official_sdks_read_the_answers` in
`tests/model.rs`, which starts the service on the test model and sets
ANET_SOCKET, ANET_TEST_PERSON, ANET_TEST_PASSWORD and ANET_TEST_MODEL_NAME.
ANET_SOCKET is the Unix socket, or on Windows the service's named pipe.
Every check raises on failure, so the exit status is the verdict.
"""

import json
import os
import sys
import time

import anthropic
import httpcore
import httpcore2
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


ERROR_PIPE_BUSY = 231
PIPE_BUSY_WAIT_SECONDS = 10.0


def open_pipe(path: str, core_module):
    """The named pipe as a binary file, waiting while every instance is
    busy (the anet Python SDK's `_pipe.py` does the same, specs/0055 PY-10)."""
    import _winapi
    import msvcrt

    deadline = time.monotonic() + PIPE_BUSY_WAIT_SECONDS
    while True:
        try:
            handle = _winapi.CreateFile(
                path,
                _winapi.GENERIC_READ | _winapi.GENERIC_WRITE,
                0,
                _winapi.NULL,
                _winapi.OPEN_EXISTING,
                0,
                _winapi.NULL,
            )
            break
        except OSError as error:
            left = deadline - time.monotonic()
            if getattr(error, "winerror", None) != ERROR_PIPE_BUSY or left <= 0:
                raise core_module.ConnectError(f"{path}: {error.strerror}") from error
        try:
            _winapi.WaitNamedPipe(path, max(1, int(left * 1000)))
        except OSError:
            pass
    descriptor = msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
    return os.fdopen(descriptor, "r+b", buffering=0)


def pipe_backend(path: str, core_module):
    """A network backend over the named pipe for `httpcore` (under `httpx`)
    or `httpcore2` (under `httpx2`), which share one interface."""

    class PipeStream(core_module.NetworkStream):
        def __init__(self, pipe) -> None:
            self._pipe = pipe

        def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
            try:
                return self._pipe.read(max_bytes) or b""
            except BrokenPipeError:
                return b""

        def write(self, buffer: bytes, timeout: float | None = None) -> None:
            view = memoryview(buffer)
            while view:
                view = view[self._pipe.write(view) :]

        def close(self) -> None:
            self._pipe.close()

        def get_extra_info(self, info: str):
            return None

    class PipeBackend(core_module.NetworkBackend):
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            return PipeStream(open_pipe(path, core_module))

        def connect_unix_socket(self, path, timeout=None, socket_options=None):
            raise core_module.ConnectError("the service is reached through its named pipe")

        def sleep(self, seconds: float) -> None:
            time.sleep(seconds)

    return PipeBackend()


def one_connection(http_module, core_module):
    """A transport that holds one connection to the service, kept alive."""
    limits = http_module.Limits(max_connections=1, max_keepalive_connections=1)
    if sys.platform != "win32":
        return http_module.HTTPTransport(uds=SOCKET, limits=limits)
    transport = http_module.HTTPTransport(limits=limits)
    # Neither library takes a network backend through its transport; the
    # pool is replaced with one of the same limits over the pipe.
    transport._pool = core_module.ConnectionPool(
        max_connections=1,
        max_keepalive_connections=1,
        network_backend=pipe_backend(SOCKET, core_module),
    )
    return transport


def logged_in_client(http_module, core_module):
    """One connection to the socket, kept open: the service binds a
    person's session token to the connection it logged in on. The OpenAI
    SDK takes an `httpx` client and the Anthropic SDK an `httpx2` one."""
    http = http_module.Client(transport=one_connection(http_module, core_module), timeout=120.0)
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


def check_responses_reasoning(client: openai.OpenAI) -> None:
    """A streamed reasoning item, and the answer sent back with it
    (specs/0171, CDA-29)."""
    question = {"role": "user", "content": "Is 7 a prime number? Answer yes or no."}
    with client.responses.stream(
        model=MODEL,
        input=[question],
        reasoning={"effort": "high"},
        include=["reasoning.encrypted_content"],
        max_output_tokens=1024,
        temperature=0,
    ) as stream:
        thought = "".join(
            event.delta for event in stream if event.type == "response.reasoning_text.delta"
        )
        final = stream.get_final_response()
    kinds = [item.type for item in final.output]
    check(kinds == ["reasoning", "message"], f"items {kinds}, status {final.status}")
    check(thought != "" and final.output[0].content[0].text == thought, "reasoning text")
    check(final.output_text.strip() != "", "no text")
    follow_up = {"role": "user", "content": "And 8?"}
    returned = [item.model_dump(exclude_none=True) for item in final.output]
    counted = client.responses.input_tokens.count(
        model=MODEL, input=[question, *returned, follow_up]
    )
    print(f"reasoning: {len(thought)} characters, {counted.input_tokens} tokens sent back")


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


def check_messages_thinking(client: anthropic.Anthropic) -> None:
    """specs/0139 RSN-6: a thinking block without a signature reads, whole and streamed."""
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Name one valve type."}],
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": 16},
        "extra_body": {"temperature": 0},
    }
    answered = client.messages.create(**request)
    kinds = [block.type for block in answered.content]
    check(kinds == ["thinking", "text"], f"blocks {kinds}")
    thinking = answered.content[0]
    check(thinking.thinking.strip() != "", f"thinking {thinking.thinking!r}")
    check("<think>" not in thinking.thinking, f"thinking {thinking.thinking!r}")
    with client.messages.stream(**request) as stream:
        streamed = stream.get_final_message()
    streamed_kinds = [block.type for block in streamed.content]
    check(streamed_kinds == ["thinking", "text"], f"streamed blocks {streamed_kinds}")
    check(
        streamed.content[0].thinking == thinking.thinking,
        f"streamed {streamed.content[0].thinking!r} against {thinking.thinking!r}",
    )
    print(f"messages thinking: {len(thinking.thinking)} characters, whole and streamed")


def main() -> None:
    http, token = logged_in_client(httpx, httpcore)
    client = openai.OpenAI(
        base_url="http://anet/v1", api_key=token, http_client=http, max_retries=0
    )
    check_responses(client)
    check_responses_reasoning(client)
    http, token = logged_in_client(httpx2, httpcore2)
    anthropic_client = anthropic.Anthropic(
        base_url="http://anet", api_key=token, http_client=http, max_retries=0
    )
    check_messages_count(anthropic_client)
    check_messages_thinking(anthropic_client)
    print("all SDK checks passed")


if __name__ == "__main__":
    main()
