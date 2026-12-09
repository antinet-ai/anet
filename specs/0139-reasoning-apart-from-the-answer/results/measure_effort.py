"""RSN-13: a channel-format model's reasoning at two efforts, and a second
turn that sends the first answer back, through the cnet proxy.

Usage: python3 -I measure_effort.py <chat completions URL> <model> <out.json>
with the bearer token on stdin and the CA bundle in SSL_CERT_FILE.
"""

import json
import ssl
import sys
import time
import urllib.request

PROMPTS = [
    "What is 17 times 23?",
    "A train leaves at 12:47 and the trip takes 35 minutes. When does it arrive?",
    "A tank holds 2,400 litres and drains at 15 litres a minute. How long until it is empty?",
    "Name three causes of bearing wear in a centrifugal pump.",
    "Explain in two sentences what a pressure relief valve does.",
    "Is 221 a prime number?",
    "Write a one-line shift handover note about a conveyor stopped for a belt change.",
    "Convert 72 degrees Fahrenheit to Celsius.",
]
EFFORTS = ["low", "high"]
MARKERS = ("<|channel|>", "<|message|>", "<|start|>", "<|end|>", "<think>", "</think>")


def post(url, token, body):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    context = ssl.create_default_context()
    started = time.monotonic()
    with urllib.request.urlopen(request, context=context, timeout=900) as response:
        answer = json.load(response)
    return answer, time.monotonic() - started


def check_clean(message):
    for field in ("content", "reasoning_content"):
        text = message.get(field) or ""
        for marker in MARKERS:
            if marker in text:
                raise ValueError(f"{field} holds {marker!r}: {text[:200]!r}")


def main():
    url, model, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    token = sys.stdin.readline().strip()
    if not token:
        raise ValueError("the bearer token must come on stdin")
    runs = []
    for effort in EFFORTS:
        for prompt in PROMPTS:
            answer, seconds = post(url, token, {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 2048,
                "temperature": 0,
                "reasoning_effort": effort,
            })
            message = answer["choices"][0]["message"]
            check_clean(message)
            usage = answer["usage"]
            runs.append({
                "effort": effort,
                "prompt": prompt,
                "seconds": round(seconds, 2),
                "reasoning_tokens": usage["completion_tokens_details"]["reasoning_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "finish_reason": answer["choices"][0]["finish_reason"],
                "content": message.get("content"),
                "reasoning_chars": len(message.get("reasoning_content") or ""),
            })
            print(effort, runs[-1]["reasoning_tokens"], runs[-1]["seconds"], flush=True)

    first = next(run for run in runs if run["effort"] == "low")
    first_answer, _ = post(url, token, {
        "model": model,
        "messages": [{"role": "user", "content": first["prompt"]}],
        "max_tokens": 2048,
        "temperature": 0,
        "reasoning_effort": "low",
    })
    first_message = first_answer["choices"][0]["message"]
    second, second_seconds = post(url, token, {
        "model": model,
        "messages": [
            {"role": "user", "content": first["prompt"]},
            {
                "role": "assistant",
                "content": first_message["content"],
                "reasoning_content": first_message.get("reasoning_content"),
            },
            {"role": "user", "content": "And 17 times 24?"},
        ],
        "max_tokens": 2048,
        "temperature": 0,
        "reasoning_effort": "low",
    })
    check_clean(second["choices"][0]["message"])
    old_shape, old_seconds = post(url, token, {
        "model": model,
        "messages": [
            {"role": "user", "content": "Say hi."},
            {
                "role": "assistant",
                "content": "<|channel|>analysis<|message|>User wants a greeting.<|end|>"
                "<|start|>assistant<|channel|>final<|message|>Hi!",
            },
            {"role": "user", "content": "Again."},
        ],
        "max_tokens": 512,
        "temperature": 0,
        "reasoning_effort": "low",
    })
    check_clean(old_shape["choices"][0]["message"])

    totals = {
        effort: sum(run["reasoning_tokens"] for run in runs if run["effort"] == effort)
        for effort in EFFORTS
    }
    record = {
        "model": model,
        "runs": runs,
        "reasoning_tokens_total": totals,
        "second_turn": {
            "seconds": round(second_seconds, 2),
            "content": second["choices"][0]["message"]["content"],
        },
        "old_shape_history": {
            "seconds": round(old_seconds, 2),
            "content": old_shape["choices"][0]["message"]["content"],
        },
    }
    with open(out_path, "w") as out:
        json.dump(record, out, indent=2, ensure_ascii=False)
    if not totals["low"] < totals["high"]:
        raise ValueError(f"low effort did not reason less than high: {totals}")
    print("totals", totals)


if __name__ == "__main__":
    main()
