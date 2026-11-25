# SPDX-License-Identifier: Apache-2.0
import torch.nn as nn


class HpcModule(nn.Module):
    def __init__(self):
        super().__init__()

    @classmethod
    def support(cls, *args, **kwargs):
        return True

    def forward(self, *args, **kwargs):
        pass
