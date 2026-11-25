# SPDX-License-Identifier: Apache-2.0
"""Shared building blocks for Mistral models.

Model packages (e.g. `anet_rack_llm.models.mistral.mistral_large4`) compose these blocks;
per-layer architecture choices are resolved once from the config into
`MistralLayerSpec`.
"""
