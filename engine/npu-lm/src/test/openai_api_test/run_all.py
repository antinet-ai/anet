#!/usr/bin/env python3
"""Run every OpenAI API test module against one running server.

Usage::

    python3 run_all.py <model> [--always-thinks] [--endpoint URL] [--timeout T] [-k NAME] [-v]

Exits 0 when nothing failed (skips are fine), 1 otherwise.
"""

from __future__ import annotations

import sys

import anet_npu_lm_api
import test_connections
import test_continue_final_message
import test_errors
import test_http_safety
import test_log_privacy
import test_images
import test_logprobs
import test_reasoning
import test_response_format
import test_response_shape
import test_sampling
import test_tool_calls

MODULES = [test_response_shape, test_reasoning, test_tool_calls, test_response_format, test_logprobs, test_sampling,
           test_continue_final_message, test_errors, test_images, test_connections, test_http_safety,
           test_log_privacy]


def main() -> None:
    args = anet_npu_lm_api.parse_args(__doc__.splitlines()[0])
    api = anet_npu_lm_api.make_api(args)
    total = anet_npu_lm_api.Tally()
    for module in MODULES:
        print(f"\n== {module.__name__}")
        total.add(anet_npu_lm_api.run_cases(module.CASES, api, only=args.only, verbose=args.verbose))
    sys.exit(anet_npu_lm_api.summarize(total))


if __name__ == "__main__":
    main()
