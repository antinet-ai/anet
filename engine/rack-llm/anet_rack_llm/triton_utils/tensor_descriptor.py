# SPDX-License-Identifier: Apache-2.0


def use_tensor_descriptor(override: bool | None = None) -> bool:
    """Tri-state ANET_RACK_LLM_TRITON_USE_TD: unset=auto (on for XPU), 1/0=force on/off."""
    from anet_rack_llm import envs
    from anet_rack_llm.platforms import current_platform

    if override is None:
        override = envs.ANET_RACK_LLM_TRITON_USE_TD
    if override is not None:
        return override
    return current_platform.is_xpu()
