# SPDX-License-Identifier: Apache-2.0

import torch.nn as nn

from anet_rack_llm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from anet_rack_llm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class EagleSpeculator(TargetDependentARSpeculator):
    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        return load_eagle_model(target_model, self.anet_rack_llm_config)
