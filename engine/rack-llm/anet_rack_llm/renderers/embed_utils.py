# SPDX-License-Identifier: Apache-2.0
from io import BytesIO
from typing import TYPE_CHECKING, Final

import numpy as np
import pybase64
import torch

from anet_rack_llm.exceptions import ANET_RACK_LLMValidationError
from anet_rack_llm.utils.async_utils import make_async

if TYPE_CHECKING:
    from anet_rack_llm.config import ModelConfig


# How much of torch's own reason is repeated back to the caller. The reason is
# built from bytes the caller sent, so it is bounded rather than echoed whole.
_MAX_EMBED_ERROR_REASON_CHARS: Final = 200


def _truncated_reason(exc: Exception) -> str:
    """`exc`'s message, capped, saying how much was left out when it is capped.

    Without the count a capped reason reads like the whole one, so a caller
    debugging a large payload cannot tell that torch said more than this.
    """
    reason: Final = str(exc).strip() or type(exc).__name__
    omitted: Final = len(reason) - _MAX_EMBED_ERROR_REASON_CHARS
    if omitted <= 0:
        return reason
    return (
        f"{reason[:_MAX_EMBED_ERROR_REASON_CHARS]}"
        f"... ({omitted} more characters truncated)"
    )


def safe_load_prompt_embeds(
    model_config: "ModelConfig",
    embed: bytes,
) -> torch.Tensor:
    if not model_config.enable_prompt_embeds:
        raise ANET_RACK_LLMValidationError(
            "You must set `--enable-prompt-embeds` to input `prompt_embeds`.",
            parameter="prompt_embeds",
        )

    # Decoded outside the try below so that a body which is not base64 keeps
    # raising binascii.Error, which is a ValueError and already answered 400.
    payload: Final = pybase64.b64decode(embed, validate=True)

    # Prompt embeddings arrive as NumPy .npy arrays only; pickled torch
    # tensors are refused (specs/0110 RLR-3).
    if payload[:6] != b"\x93NUMPY":
        raise ANET_RACK_LLMValidationError(
            "`prompt_embeds` are accepted only as a base64 NumPy .npy array; "
            "pickled torch tensors are refused",
            parameter="prompt_embeds",
        )
    try:
        with BytesIO(payload) as buffer:
            tensor = torch.from_numpy(np.load(buffer, allow_pickle=False))
    except (torch.OutOfMemoryError, MemoryError):
        raise
    except ValueError as exc:
        raise ANET_RACK_LLMValidationError(
            "`prompt_embeds` could not be read as a NumPy array: "
            f"{_truncated_reason(exc)}",
            parameter="prompt_embeds",
        ) from exc

    if tensor.dim() > 2:
        tensor = tensor.squeeze(0)
    if tensor.dim() != 2:
        raise ANET_RACK_LLMValidationError(
            "`prompt_embeds` must be a 2D tensor of shape "
            f"(num_tokens, hidden_size); got shape {tuple(tensor.shape)}.",
            parameter="prompt_embeds",
        )

    # Pin each tensor to the model's text embedding width. Validating here
    # also transitively guarantees cross-tensor consistency for requests that
    # include multiple `prompt_embeds` parts, which is required by downstream
    # concatenation in `_build_mixed_prompt_embeds`.
    # OPT projects token embeddings to hidden_size inside its decoder. CLIP
    # and SigLIP still accept text embeddings at hidden_size, not projection_dim.
    expected_hidden_size = getattr(
        model_config.hf_text_config,
        "word_embed_proj_dim",
        model_config.get_hidden_size(),
    )
    if tensor.shape[1] != expected_hidden_size:
        raise ANET_RACK_LLMValidationError(
            f"`prompt_embeds` hidden_size {tensor.shape[1]} does not match "
            f"the model's hidden_size {expected_hidden_size}.",
            parameter="prompt_embeds",
        )

    # Cast to the model's dtype so API clients don't need to know the server's
    # `--dtype` setting ahead of time. Only floating-point source dtypes are
    # allowed. integer / bool / complex inputs almost certainly indicate caller
    # error (e.g. quantized payloads, wrong tensor), and a silent `.to()`
    # could hide a real mistake.
    expected_dtype = model_config.dtype
    if tensor.dtype != expected_dtype:
        if not tensor.is_floating_point():
            raise ANET_RACK_LLMValidationError(
                f"`prompt_embeds` dtype {tensor.dtype} is not a floating-point "
                f"type, cannot safely cast to the model's dtype {expected_dtype}.",
                parameter="prompt_embeds",
            )
        tensor = tensor.to(expected_dtype)

    return tensor


safe_load_prompt_embeds_async = make_async(safe_load_prompt_embeds)
"""Async variant of `safe_load_prompt_embeds` that defers the decode to a
thread-pool executor, so the asyncio event loop is not blocked by the base64
decode + `torch.load` work."""
