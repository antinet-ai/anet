# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import logging
import sys

from transformers import __version__ as transformers_version
from packaging.version import Version

from conftest import convert_model, run_wwb
from test_cli_image import get_similarity


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_test(model_id, model_type, optimum_threshold, anet_lm_threshold, tmp_path):
    if sys.platform == 'darwin':
        pytest.xfail("Ticket 173169")
    if sys.platform == "win32":
        pytest.xfail("Ticket 178790")

    GT_FILE = tmp_path / "gt.csv"
    MODEL_PATH = convert_model(model_id)

    # Collect reference with HF model
    run_wwb([
        "--base-model",
        model_id,
        "--num-samples",
        "1",
        "--gt-data",
        GT_FILE,
        "--device",
        "CPU",
        "--model-type",
        model_type,
        "--hf",
    ])

    # test Optimum
    output = run_wwb([
        "--target-model",
        MODEL_PATH,
        "--num-samples",
        "1",
        "--gt-data",
        GT_FILE,
        "--device",
        "CPU",
        "--model-type",
        model_type,
    ])
    if optimum_threshold is not None:
        similarity = get_similarity(output)
        assert similarity >= optimum_threshold

    # test AnetLm
    output = run_wwb([
        "--target-model",
        MODEL_PATH,
        "--num-samples",
        "1",
        "--gt-data",
        GT_FILE,
        "--device",
        "CPU",
        "--model-type",
        model_type,
        "--anet_lm",
        "--output",
        tmp_path,
    ])
    if anet_lm_threshold is not None:
        similarity = get_similarity(output)
        assert similarity >= anet_lm_threshold

    # test w/o models
    run_wwb([
        "--target-data",
        tmp_path / "target.csv",
        "--num-samples",
        "1",
        "--gt-data",
        GT_FILE,
        "--device",
        "CPU",
        "--model-type",
        model_type,
        "--anet_lm",
    ])


def run_test_with_lora(
    model_id: str,
    model_type: str,
    lora_repo_id: str,
    lora_cache_subdir: str,
    hf_alpha: float,
    anet_lm_alpha: float,
    tmp_path,
    *,
    anet_lm_threshold: float,
):
    if sys.platform == "darwin":
        pytest.xfail("Ticket 173169")
    if sys.platform == "win32":
        pytest.xfail("Ticket 178790")

    gt_file = tmp_path / "gt.csv"
    model_path = convert_model(model_id)

    from ov_utils import get_ov_cache_dir
    from ov_utils import download_hf_files_to_cache

    lora_filenames = ["adapter_model.safetensors", "adapter_config.json"]
    lora_cache_dir = get_ov_cache_dir() / "test_data" / lora_cache_subdir
    lora_adapter_dir = download_hf_files_to_cache(lora_repo_id, lora_cache_dir, lora_filenames)
    lora_adapter_file = lora_adapter_dir / "adapter_model.safetensors"
    assert lora_adapter_file.exists(), f"LoRA adapter wasn't downloaded: {lora_adapter_file}"

    # 1) Generate GT using HF + LoRA.
    run_wwb(
        [
            "--base-model",
            model_id,
            "--num-samples",
            "1",
            "--gt-data",
            gt_file,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--hf",
            "--adapters",
            str(lora_adapter_dir),
            "--alphas",
            str(hf_alpha),
            "--max_new_tokens",
            "32",
        ]
    )
    assert gt_file.exists(), f"GT wasn't generated: {gt_file}"

    # 2) Target: AnetLm + LoRA
    outputs_anet_lm = tmp_path / "anet_lm_lora"
    out_anet_lm = run_wwb(
        [
            "--target-model",
            model_path,
            "--num-samples",
            "1",
            "--gt-data",
            gt_file,
            "--device",
            "CPU",
            "--model-type",
            model_type,
            "--anet_lm",
            "--max_new_tokens",
            "32",
            "--output",
            outputs_anet_lm,
            "--adapters",
            str(lora_adapter_file),
            "--alphas",
            str(anet_lm_alpha),
        ]
    )

    assert (outputs_anet_lm / "target.csv").exists()
    assert (outputs_anet_lm / "metrics_per_question.csv").exists()
    assert (outputs_anet_lm / "metrics.csv").exists()
    assert "Metrics for model" in out_anet_lm
    similarity_anet_lm = get_similarity(out_anet_lm)

    assert similarity_anet_lm >= anet_lm_threshold


@pytest.mark.parametrize(
    ("model_id", "model_type"),
    [
        ("optimum-intel-internal-testing/tiny-random-llava", "visual-text"),
    ],
)
def test_vlm_basic(model_id, model_type, tmp_path):
    run_test(model_id, model_type, None, None, tmp_path)


@pytest.mark.parametrize(
    ("model_id", "model_type"),
    [
        ("optimum-intel-internal-testing/tiny-random-llava", "visual-text-chat"),
    ],
)
def test_vlm_chat(model_id, model_type, tmp_path):
    run_test(model_id, model_type, None, None, tmp_path)


@pytest.mark.parametrize(
    ("model_id", "model_type"),
    [
        ("optimum-intel-internal-testing/tiny-random-llava", "visual-text-only"),
    ],
)
def test_vlm_text_only(model_id, model_type, tmp_path):
    run_test(model_id, model_type, None, None, tmp_path)


# The optimum-intel-internal-testing/tiny-random-qwen3-omni model has to be regenerated upstream
# its chat_template emits <|image_pad|> while image_token_id refers to <|IMAGE|>,
# and its tokenizer.json ships an empty BPE vocab.
# The config also requires transformers>=5.1.
@pytest.mark.xfail(
    reason=(
        "tiny-random-qwen3-omni HF model must be regenerated upstream "
        "(chat_template image placeholder mismatches image_token_id; empty tokenizer vocab) "
        "and requires transformers>=5.1"
    ),
)
@pytest.mark.parametrize(
    ("model_id", "model_type"),
    [
        ("optimum-intel-internal-testing/tiny-random-qwen3-omni", "visual-text"),
    ],
)
def test_vlm_qwen3_omni(model_id, model_type, tmp_path):
    run_test(model_id, model_type, None, None, tmp_path)


@pytest.mark.nanollava
@pytest.mark.parametrize(
    ("model_id", "model_type", "optimum_threshold", "anet_lm_threshold"),
    [
        ("qnguyen3/nanoLLaVA", "visual-text", 0.99, 0.88),
    ],
)
def test_vlm_nanollava(model_id, model_type, optimum_threshold, anet_lm_threshold, tmp_path):
    run_test(model_id, model_type, optimum_threshold, anet_lm_threshold, tmp_path)


if Version(transformers_version) < Version("5.0.0"):
    # llava_next_video is not supported yet by optimum-intel 423b423 with transformers 5.0
    # videochat_flash_qwen is incompatible with transformers >= 5.0.0
    VISUAL_VIDEO_TEXT_MODELS = [
        ("optimum-intel-internal-testing/tiny-random-llava-next-video", "visual-video-text"),
        ("optimum-intel-internal-testing/tiny-videochat-flash-qwen", "visual-video-text"),
    ]
else:
    VISUAL_VIDEO_TEXT_MODELS = [
        ("optimum-intel-internal-testing/tiny-random-qwen2vl", "visual-video-text"),
    ]


@pytest.mark.transformers_dependent(
    reason="llava_next_video is not supported yet by optimum-intel 423b423 with transformers 5.0"
)
@pytest.mark.parametrize(("model_id", "model_type"), VISUAL_VIDEO_TEXT_MODELS)
def test_vlm_video(model_id, model_type, tmp_path):
    run_test(model_id, model_type, 0.8, 0.8, tmp_path)


@pytest.mark.parametrize(
    (
        "model_id",
        "model_type",
        "lora_repo_id",
        "hf_alpha",
        "anet_lm_alpha",
        "anet_lm_threshold",
    ),
    [
        (
            "optimum-intel-internal-testing/tiny-random-qwen2vl",
            "visual-text",
            "likholat/tiny-random-qwen2vl-lora",
            1.0,
            2.0,
            0.99,
        ),
    ],
)
def test_vlm_lora(
    model_id,
    model_type,
    lora_repo_id,
    hf_alpha,
    anet_lm_alpha,
    anet_lm_threshold,
    tmp_path,
):
    run_test_with_lora(
        model_id=model_id,
        model_type=model_type,
        lora_repo_id=lora_repo_id,
        lora_cache_subdir="wwb_tiny_random_qwen2vl_lora",
        hf_alpha=hf_alpha,
        anet_lm_alpha=anet_lm_alpha,
        tmp_path=tmp_path,
        anet_lm_threshold=anet_lm_threshold,
    )
