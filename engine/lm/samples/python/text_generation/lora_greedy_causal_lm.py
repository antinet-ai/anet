#!/usr/bin/env python3
# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import anet_lm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('models_path')
    parser.add_argument('adapter_path')
    parser.add_argument('prompt')
    args = parser.parse_args()

    device = 'CPU'  # GPU can be used as well
    adapter = anet_lm.Adapter(args.adapter_path)
    adapter_config = anet_lm.AdapterConfig(adapter)
    pipe = anet_lm.LLMPipeline(args.models_path, device, adapters=adapter_config)  # register all required adapters here

    print("Generate with LoRA adapter and alpha set to 0.75:")
    print(pipe.generate(args.prompt, max_new_tokens=100, adapters=anet_lm.AdapterConfig(adapter, 0.75)))

    print("\n-----------------------------")
    print("Generate without LoRA adapter:")
    print(pipe.generate(args.prompt, max_new_tokens=100, adapters=anet_lm.AdapterConfig()))

if '__main__' == __name__:
    main()
