# SPDX-License-Identifier: Apache-2.0

import asyncio
import atexit
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image, UnidentifiedImageError

import anet_rack_llm.envs as envs
from anet_rack_llm.exceptions import ANET_RACK_LLMValidationError
from anet_rack_llm.logger import init_logger
from anet_rack_llm.multimodal.video import get_video_loader_backend_for_processor

from .audio import AudioEmbeddingMediaIO, AudioMediaIO
from .base import MediaDecodedBudget, MediaIO, MediaWithBytes
from .image import ImageEmbeddingMediaIO, ImageMediaIO
from .video import VideoEmbeddingMediaIO, VideoMediaIO

logger = init_logger(__name__)

_M = TypeVar("_M")

global_thread_pool = ThreadPoolExecutor(
    max_workers=envs.ANET_RACK_LLM_MEDIA_LOADING_THREAD_COUNT
)
atexit.register(global_thread_pool.shutdown)

MODALITY_IO_MAP: dict[str, type[MediaIO]] = {
    "audio": AudioMediaIO,
    "image": ImageMediaIO,
    "video": VideoMediaIO,
}


def merge_media_io_kwargs(
    defaults: dict[str, dict[str, Any]] | None,
    overrides: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]] | None:
    """Merge config-level and per-request media_io_kwargs per modality.

    Each modality key is merged using the corresponding MediaIO subclass's
    ``merge_kwargs``, which may apply modality-specific logic (e.g.
    VideoMediaIO clears cross-dependent fps/num_frames fields).
    """
    if not defaults and not overrides:
        return None
    all_keys = set(defaults or {}) | set(overrides or {})
    merged = {}
    for key in all_keys:
        io_cls = MODALITY_IO_MAP.get(key, MediaIO)
        merged[key] = io_cls.merge_kwargs(
            (defaults or {}).get(key),
            (overrides or {}).get(key),
        )
    return merged or None


class MediaConnector:
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(
        self,
        media_io_kwargs: dict[str, dict[str, Any]] | None = None,
        *,
        decoded_budget: MediaDecodedBudget | None = None,
    ) -> None:
        """Args:
        media_io_kwargs: Additional args passed to process media
                         inputs, keyed by modalities. For example,
                         to set num_frames for video, set
                         `--media-io-kwargs '{"video":{"num_frames":40}}'`

        Media arrives only inline as base64 data URLs: the runtime fetches no
        URL and reads no local file (specs/0110 RLR-3).
        """
        super().__init__()

        self.media_io_kwargs: dict[str, dict[str, Any]] = (
            media_io_kwargs if media_io_kwargs else {}
        )
        self.decoded_budget = decoded_budget

    def _image_io(self, image_mode: str | None = "RGB") -> ImageMediaIO:
        return ImageMediaIO(
            **({"image_mode": image_mode} | self.media_io_kwargs.get("image", {})),
            decoded_budget=self.decoded_budget,
        )

    def _load_data_url(
        self,
        url: str,
        media_io: MediaIO[_M],
    ) -> _M:  # type: ignore[type-var]
        # Format per RFC 2397:
        # data:[<mediatype>][;<param>=<value>]*[;base64],<data>
        data_spec, sep, data = url[5:].partition(",")
        if not sep:
            msg = f"Invalid data URL {url[:32]!r}: missing ',' separator."
            raise ValueError(msg)

        media_type, sep, encoding = data_spec.rpartition(";")
        if not sep or encoding != "base64":
            msg = "Only base64 data URLs are supported for now."
            raise NotImplementedError(msg)

        media_type = media_type.partition(";")[0]
        return media_io.load_base64(media_type, data)

    def load_from_url(
        self,
        url: str,
        media_io: MediaIO[_M],
    ) -> _M:  # type: ignore[type-var]
        if url[:5].lower() == "data:":
            return self._load_data_url(url, media_io)
        raise ANET_RACK_LLMValidationError(
            "Media must be a base64 data URL; the runtime fetches no URL and "
            "reads no local file."
        )

    async def load_from_url_async(
        self,
        url: str,
        media_io: MediaIO[_M],
    ) -> _M:
        if url[:5].lower() != "data:":
            raise ANET_RACK_LLMValidationError(
                "Media must be a base64 data URL; the runtime fetches no URL and "
                "reads no local file."
            )
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            global_thread_pool, self._load_data_url, url, media_io
        )

    def fetch_audio(
        self,
        audio_url: str,
    ) -> tuple[np.ndarray, int | float]:
        """Load audio from a URL."""
        audio_io = AudioMediaIO(
            decoded_budget=self.decoded_budget, **self.media_io_kwargs.get("audio", {})
        )

        return self.load_from_url(
            audio_url,
            audio_io,
        )

    async def fetch_audio_async(
        self,
        audio_url: str,
    ) -> tuple[np.ndarray, int | float]:
        """Asynchronously fetch audio from a URL."""
        audio_io = AudioMediaIO(
            decoded_budget=self.decoded_budget, **self.media_io_kwargs.get("audio", {})
        )

        return await self.load_from_url_async(
            audio_url,
            audio_io,
        )

    def fetch_image(
        self,
        image_url: str,
        *,
        image_mode: str | None = "RGB",
    ) -> Image.Image:
        """Load a PIL image from an HTTP or base64 data URL.

        By default, the image is converted into RGB format. Set
        `media_io_kwargs={"image": {"image_mode": None}}` to keep the
        original image mode (e.g. preserving the alpha channel).
        """
        image_io = self._image_io(image_mode)

        try:
            return self.load_from_url(
                image_url,
                image_io,
            )
        except UnidentifiedImageError as e:
            # convert to ValueError to be properly caught upstream
            raise ValueError(str(e)) from e

    async def fetch_image_async(
        self,
        image_url: str,
        *,
        image_mode: str | None = "RGB",
    ) -> Image.Image:
        """Asynchronously load a PIL image from an HTTP or base64 data URL.

        By default, the image is converted into RGB format. Set
        `media_io_kwargs={"image": {"image_mode": None}}` to keep the
        original image mode (e.g. preserving the alpha channel).
        """
        image_io = self._image_io(image_mode)

        try:
            return await self.load_from_url_async(
                image_url,
                image_io,
            )
        except UnidentifiedImageError as e:
            # convert to ValueError to be properly caught upstream
            raise ValueError(str(e)) from e

    def fetch_video(
        self,
        video_url: str,
        *,
        image_mode: str | None = "RGB",
        video_processor: str | None = None,
    ) -> MediaWithBytes[tuple[npt.NDArray, dict[str, Any]]]:
        """Load video from an HTTP or base64 data URL."""
        image_io = self._image_io(image_mode)
        video_io_kwargs = dict(self.media_io_kwargs.get("video", {}))
        if "video_backend" not in video_io_kwargs and (
            video_backend := get_video_loader_backend_for_processor(video_processor)
        ):
            video_io_kwargs["video_backend"] = video_backend
        video_io = VideoMediaIO(image_io, **video_io_kwargs)

        return self.load_from_url(
            video_url,
            video_io,
        )

    async def fetch_video_async(
        self,
        video_url: str,
        *,
        image_mode: str | None = "RGB",
        video_processor: str | None = None,
    ) -> MediaWithBytes[tuple[npt.NDArray, dict[str, Any]]]:
        """Asynchronously load video from an HTTP or base64 data URL.

        By default, the image is converted into RGB format. Set
        `media_io_kwargs={"image": {"image_mode": None}}` to keep the
        original image mode (e.g. preserving the alpha channel).
        """
        image_io = self._image_io(image_mode)
        video_io_kwargs = dict(self.media_io_kwargs.get("video", {}))
        if "video_backend" not in video_io_kwargs and (
            video_backend := get_video_loader_backend_for_processor(video_processor)
        ):
            video_io_kwargs["video_backend"] = video_backend
        video_io = VideoMediaIO(image_io, **video_io_kwargs)

        return await self.load_from_url_async(
            video_url,
            video_io,
        )

    def fetch_image_embedding(
        self,
        data: str,
    ) -> torch.Tensor:
        """Load image embedding from a URL."""
        image_embedding_io = ImageEmbeddingMediaIO()

        return image_embedding_io.load_base64("", data)

    async def fetch_image_embedding_async(
        self,
        data: str,
    ) -> torch.Tensor:
        """Asynchronously load image embedding from a URL."""
        image_embedding_io = ImageEmbeddingMediaIO()
        loop = asyncio.get_running_loop()

        return await loop.run_in_executor(
            global_thread_pool, image_embedding_io.load_base64, "", data
        )

    def fetch_audio_embedding(
        self,
        data: str,
    ) -> torch.Tensor:
        """Load audio embedding from a URL."""
        audio_embedding_io = AudioEmbeddingMediaIO()

        return audio_embedding_io.load_base64("", data)

    async def fetch_audio_embedding_async(
        self,
        data: str,
    ) -> torch.Tensor:
        """Asynchronously load audio embedding from a URL."""
        audio_embedding_io = AudioEmbeddingMediaIO()
        loop = asyncio.get_running_loop()

        return await loop.run_in_executor(
            global_thread_pool, audio_embedding_io.load_base64, "", data
        )

    def fetch_video_embedding(
        self,
        data: str,
    ) -> torch.Tensor:
        """Load video embedding from a URL."""
        video_embedding_io = VideoEmbeddingMediaIO()

        return video_embedding_io.load_base64("", data)

    async def fetch_video_embedding_async(
        self,
        data: str,
    ) -> torch.Tensor:
        """Asynchronously load video embedding from a URL."""
        video_embedding_io = VideoEmbeddingMediaIO()
        loop = asyncio.get_running_loop()

        return await loop.run_in_executor(
            global_thread_pool, video_embedding_io.load_base64, "", data
        )
