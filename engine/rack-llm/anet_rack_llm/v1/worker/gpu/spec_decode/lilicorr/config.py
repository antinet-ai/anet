# SPDX-License-Identifier: Apache-2.0
from anet_rack_llm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig


class LiLiCorrSpeculatorConfig(DFlashSpeculatorConfig):
    speculator_class = (
        "anet_rack_llm.v1.worker.gpu.spec_decode.lilicorr.speculator.LiLiCorrSpeculator"
    )
    # Draft-side watermarking doesn't cover candidate-head drafting yet.
    supports_watermarking = False
