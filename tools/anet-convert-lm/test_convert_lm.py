import json
import subprocess
import sys
from pathlib import Path

import pytest

import convert_lm


def test_a_checkpoint_naming_its_own_code_is_refused(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "custom", "auto_map": {"AutoModelForCausalLM": "modeling.Custom"}})
    )
    with pytest.raises(convert_lm.ConversionError, match="remote code is never run"):
        convert_lm.refuse_remote_code(tmp_path)


def test_a_tokenizer_naming_its_own_code_is_refused(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": ["x.T", None]}}))
    with pytest.raises(convert_lm.ConversionError, match="remote code is never run"):
        convert_lm.refuse_remote_code(tmp_path)


def test_a_folder_without_a_configuration_is_refused(tmp_path: Path) -> None:
    with pytest.raises(convert_lm.ConversionError, match="not a checkpoint"):
        convert_lm.refuse_remote_code(tmp_path)


def test_the_isolated_environment_declines_telemetry_and_stays_offline(tmp_path: Path) -> None:
    environment = convert_lm.isolated_environment(tmp_path)
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"
    assert not Path(environment["HOME"]).exists()
    declined = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(Path(convert_lm.__file__).parent)!r}); "
            "import convert_lm; print(convert_lm.telemetry_declined())",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert declined.stdout.strip() == "True"


def test_the_command_refuses_a_non_empty_output(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    out = tmp_path / "out"
    out.mkdir()
    (out / "left-over").write_text("x")
    completed = subprocess.run(
        [sys.executable, str(Path(convert_lm.__file__)), str(checkpoint), str(out), "--weights", "int4", "--name", "qwen3"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1
    assert "is not empty" in completed.stderr


@pytest.mark.parametrize("name", ["", "../up", "openvino_model", "has space", "-dash"])
def test_a_name_the_service_cannot_list_is_refused(name: str) -> None:
    with pytest.raises(convert_lm.ConversionError, match="is not a model name"):
        convert_lm.check_name(name)


def test_the_model_files_take_the_name(tmp_path: Path) -> None:
    for extension in ("xml", "bin"):
        (tmp_path / f"openvino_model.{extension}").write_text(extension)
    renamed = convert_lm.name_model_files(tmp_path, "qwen3-0.6b")
    assert renamed == {"openvino_model.xml": "qwen3-0.6b.xml", "openvino_model.bin": "qwen3-0.6b.bin"}
    assert (tmp_path / "qwen3-0.6b.xml").read_text() == "xml"
