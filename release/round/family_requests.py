"""The requests of family.sh, one JSON body each.

usage: family_requests.py plain|document|call MODEL
       family_requests.py result MODEL ANSWER_TO_THE_CALL
"""

import json
import sys

ROOMS = 157
TOOL = {
    "type": "function",
    "function": {
        "name": "find_invoice",
        "description": "Finds an invoice by what was bought.",
        "parameters": {
            "type": "object",
            "properties": {"item": {"type": "string", "description": "What was bought"}},
            "required": ["item"],
        },
    },
}
QUESTION = {"role": "user", "content": "What did I pay for the bike? Look it up."}


def document():
    """About 8,000 tokens in which every room has another deposit."""
    lines = [
        f"Room {room}: let to tenant {room * 7 % 211} since {2010 + room % 15}. "
        f"The monthly rent is {600 + room * 13 % 400} euros and the deposit is {1000 + room * 1913 % 2000 if room != 47 else 1847} euros. "
        f"The last inspection found the windows and the heating in order."
        for room in range(1, ROOMS + 1)
    ]
    return "\n".join(lines)


def body(model, messages, tools=None):
    request = {"model": model, "temperature": 0, "max_tokens": 2000, "messages": messages}
    if tools:
        request["tools"] = tools
    return request


def main(kind, model, answer=None):
    if kind == "plain":
        messages = [{"role": "user", "content": "What is the capital of Australia, and why is it not Sydney? Answer in two sentences."}]
        return body(model, messages)
    if kind == "document":
        question = "Here is a list of rooms.\n\n" + document() + "\n\nWhat is the deposit of room 47? Answer in one sentence."
        return body(model, [{"role": "user", "content": question}])
    if kind == "call":
        return body(model, [QUESTION], [TOOL])
    if kind == "result":
        with open(answer, encoding="utf-8") as file:
            message = json.load(file)["choices"][0]["message"]
        result = {
            "role": "tool",
            "tool_call_id": message["tool_calls"][0]["id"],
            "content": json.dumps({"total": 480, "currency": "EUR", "paid_on": "2026-05-04"}),
        }
        return body(model, [QUESTION, message, result], [TOOL])
    raise ValueError(f"unknown request {kind!r}")


print(json.dumps(main(*sys.argv[1:])))
