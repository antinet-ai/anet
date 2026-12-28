"""specs/0189: the tool refuses a checkpoint that could run code here, with the model hub off."""

import subprocess
import sys
from pathlib import Path

import rerank_reference as tool

from huggingface_hub import constants as hub_settings


def test_a_checkpoint_that_names_code_is_refused_by_the_command(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_type": "lightglue", "trust_remote_code": true}', encoding="utf-8")
    output = tmp_path / "reference.json"
    completed = subprocess.run([sys.executable, tool.__file__, checkpoint, output], capture_output=True, text=True)
    assert completed.returncode != 0
    assert "remote code" in completed.stderr
    assert not output.exists()
    assert hub_settings.HF_HUB_OFFLINE
