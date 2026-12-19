"""Re-export the weight-transfer backend maintained by ModelExpress.

Install ModelExpress from the main branch's modelexpress_client/python
subdirectory.
"""

try:
    from modelexpress import configure_anet_rack_llm_logging
    from modelexpress_rl.inference.engines.anet_rack_llm.weight_transfer_engine import (
        ModelExpressWeightTransferEngine,
        ModelExpressWeightTransferInitInfo,
        ModelExpressWeightTransferUpdateInfo,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {
        "modelexpress",
        "modelexpress_rl",
        "modelexpress_rl.inference",
        "modelexpress_rl.inference.engines",
        "modelexpress_rl.inference.engines.anet_rack_llm",
        "modelexpress_rl.inference.engines.anet_rack_llm.weight_transfer_engine",
    }:
        raise
    raise ImportError(
        "The 'modelexpress' weight transfer backend requires ModelExpress. "
        "Install the ModelExpress Python client to use it."
    ) from exc

configure_anet_rack_llm_logging()

__all__ = [
    "ModelExpressWeightTransferEngine",
    "ModelExpressWeightTransferInitInfo",
    "ModelExpressWeightTransferUpdateInfo",
]
