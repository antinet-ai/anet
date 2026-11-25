# SPDX-License-Identifier: Apache-2.0
"""FlyDSL sources of the Muse Spark decode monokernel (see ../README.md).

``k3.build_anet_rack_llm(S, W, next_rope)`` (8 / 16 rows), ``k5.build_anet_rack_llm`` (HA / HB)
and ``k5m.build_anet_rack_llm`` (HM) for 32-128 rows are the builds AnetRackLlm launches:
TP = EP = 8, the router output multiplier folded into the router weight, q
without the QK scale, bf16 KV pages in AnetRackLlm's LBHNC layout, and AnetRackLlm's
shuffled MXFP4 expert weights and scales read in place. With ``attn="swa"`` /
``"full"`` the K3 / HA builds also run the layer's verify attention at their
head (``attn_frag.make``: AnetRackLlm's bf16 KV cache, block table and seq_lens).
Importing these modules needs FlyDSL and AITER's FlyDSL
helpers.
"""
