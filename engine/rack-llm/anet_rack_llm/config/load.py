# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Literal, TypeAlias

from pydantic import Field, field_validator

from anet_rack_llm.config.utils import CompileFactors, config
from anet_rack_llm.logger import init_logger

DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS = 8
DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE = 16 * 1024 * 1024
SafetensorsLoadStrategy: TypeAlias = Literal["lazy", "eager", "prefetch", "torchao"]

if TYPE_CHECKING:
    from anet_rack_llm.model_executor.model_loader import LoadFormats
else:
    LoadFormats = str

logger = init_logger(__name__)


@config
class LoadConfig:
    """Configuration for loading the model weights."""

    load_format: str | LoadFormats = "safetensors"
    """
    The format of the model weights to load. "safetensors" reads the
    safetensors files of the verified model view that anet passes as file
    descriptors (specs/0110 RLR-4); "dummy" reads no file and fills the weights
    with random values, for profiling.
    """
    download_dir: str | None = None
    """Never set: the runtime downloads nothing. Any value is refused."""
    safetensors_load_strategy: SafetensorsLoadStrategy | None = None
    """
    Specifies the loading strategy for safetensors weights.

    - None (default): Uses memory-mapped (lazy) loading. When an NFS
      filesystem is detected and the total checkpoint size fits within 90%
      of available RAM, prefetching is enabled automatically.
    - "lazy": Weights are memory-mapped from the file. This enables
      on-demand loading and is highly efficient for models on local storage.
      Unlike the default (None), auto-prefetch on NFS is not performed.
    - "eager": The entire file is read into CPU memory upfront before loading.
      This is recommended for models on network filesystems (e.g., Lustre, NFS)
      as it avoids inefficient random reads, significantly speeding up model
      initialization. However, it uses more CPU RAM.
    - "prefetch": Checkpoint files are read into the OS page cache before
      workers load them, speeding up the model loading phase. Useful on
      network or high-latency storage.
    - "torchao": Weights are loaded in upfront and then reconstructed
      into torchao tensor subclasses. This is used when the checkpoint
      was quantized using torchao and saved using safetensors.
      Needs `torchao >= 0.14.0`.
    """
    safetensors_prefetch_num_threads: int = Field(
        default=DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS, ge=1
    )
    """Number of worker threads used to prefetch safetensors checkpoint files
    into the OS page cache when safetensors prefetching is enabled."""
    safetensors_prefetch_block_size: int = Field(
        default=DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE, ge=1
    )
    """Read size in bytes for each safetensors checkpoint file prefetch."""
    model_loader_extra_config: dict = Field(default_factory=dict)
    """Extra config for model loader. This will be passed to the model loader
    corresponding to the chosen load_format."""
    device: str | None = None
    """Device to which model weights will be loaded, default to
    device_config.device"""
    ignore_patterns: list[str] | str = Field(default_factory=lambda: ["original/**/*"])
    """The list of patterns to ignore when loading the model. Default to
    "original/**/*" to avoid repeated loading of llama's checkpoints."""
    use_tqdm_on_load: bool = True
    """Whether to enable tqdm for showing progress bar when loading model
    weights."""
    pt_load_map_location: str | dict[str, str] = "cpu"
    """
    The map location for loading pytorch checkpoint, to support loading
    checkpoints can only be loaded on certain devices like "cuda", this
    is equivalent to `{"": "cuda"}`. Another supported format is mapping
    from different devices like from GPU 1 to GPU 0: `{"cuda:1": "cuda:0"}`.
    Note that when passed from command line, the strings in dictionary
    need to be double quoted for json parsing. For more details, see
    the original doc for `map_location` parameter in [`torch.load`][] parameter.
    """
    shuffle_safetensors_files: bool = False
    """
    Whether to shuffle the safetensors checkpoint files during loading.
    When enabled, files are randomly shuffled based on the distributed rank,
    which can help with load balancing and improve weight loading speed in
    startup scenarios. This reduces I/O contention by ensuring different ranks
    load different files in a randomized order.
    Set to True to enable shuffling. Default is False.
    """

    def compile_factors(self) -> CompileFactors:
        """This config does not affect the compiled graph.

        If a field starts affecting it, return
        `get_compile_factors(self, ignored_factors)` with every other field in
        `ignored_factors`.
        """
        return {}

    @field_validator("load_format", mode="after")
    def _require_safetensors_load_format(cls, load_format: str) -> str:
        if load_format.lower() not in ("safetensors", "dummy"):
            raise ValueError(
                f"load format {load_format!r} refused: the runtime loads only "
                "safetensors from the verified model view"
            )
        return load_format.lower()

    @field_validator("download_dir", mode="after")
    def _refuse_download_dir(cls, download_dir: str | None) -> None:
        if download_dir is not None:
            raise ValueError(
                f"download directory {download_dir!r} refused: the runtime downloads nothing"
            )
        return None

    @field_validator("ignore_patterns", mode="after")
    def _validate_ignore_patterns(
        cls, ignore_patterns: list[str] | str
    ) -> list[str] | str:
        if ignore_patterns != ["original/**/*"] and len(ignore_patterns) > 0:
            logger.info(
                "Ignoring the following weight file patterns: %s",
                ignore_patterns,
            )

        return ignore_patterns
