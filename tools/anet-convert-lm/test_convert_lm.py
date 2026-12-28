import hashlib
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
    with pytest.raises(convert_lm.ConversionError, match="names custom classes"):
        convert_lm.require_safe_checkpoint(tmp_path)


def test_a_tokenizer_naming_its_own_code_is_refused(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": ["x.T", None]}}))
    with pytest.raises(convert_lm.ConversionError, match="names custom classes"):
        convert_lm.require_safe_checkpoint(tmp_path)


def test_a_folder_without_a_configuration_is_refused(tmp_path: Path) -> None:
    with pytest.raises(convert_lm.ConversionError, match="not a checkpoint"):
        convert_lm.require_safe_checkpoint(tmp_path)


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


def test_an_npu_platform_the_compiler_does_not_name_is_refused_naming_the_ones_it_does() -> None:
    with pytest.raises(convert_lm.ConversionError) as refused:
        convert_lm.check_npu_target("NPU9999", 1688, 1024, 128)
    for platform in convert_lm.NPU_PLATFORMS:
        assert platform in str(refused.value)


def test_the_command_refuses_an_unknown_npu_platform_before_converting(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(convert_lm.__file__)),
            str(checkpoint),
            str(tmp_path / "out"),
            "--weights",
            "int4",
            "--name",
            "qwen3",
            "--npu-platform",
            "NPU9999",
            "--npu-driver-version",
            "1688",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1
    assert "NPU4000" in completed.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("platform", "driver_version"), [("NPU4000", None), (None, 1688)]
)
def test_an_npu_platform_and_driver_version_come_together(platform, driver_version) -> None:
    with pytest.raises(convert_lm.ConversionError, match="given together"):
        convert_lm.check_npu_target(platform, driver_version, 1024, 128)


def test_no_npu_is_asked_for_without_its_options() -> None:
    assert convert_lm.check_npu_target(None, None, 1024, 128) is None


@pytest.mark.parametrize(("driver_version", "max_prompt", "min_response"), [(0, 1024, 128), (1688, 0, 128), (1688, 1024, -1)])
def test_counts_that_are_not_positive_are_refused(driver_version: int, max_prompt: int, min_response: int) -> None:
    with pytest.raises(convert_lm.ConversionError):
        convert_lm.check_npu_target("NPU4000", driver_version, max_prompt, min_response)


def test_the_compile_properties_are_the_runtimes_with_the_plugin_compiler_and_no_weights() -> None:
    target = convert_lm.check_npu_target("NPU4000", 1688, 2048, 256)
    properties = convert_lm.npu_compile_properties(target, 0, 2)
    assert properties == {
        "NPU_USE_NPUW": "YES",
        "NPUW_LLM": "YES",
        "NPUW_LLM_BATCH_DIM": "0",
        "NPUW_LLM_SEQ_LEN_DIM": "2",
        "NPUW_LLM_MAX_PROMPT_LEN": "2048",
        "NPUW_LLM_MIN_RESPONSE_LEN": "256",
        "NPU_COMPILER_TYPE": "PLUGIN",
        "NPU_PLATFORM": "NPU4000",
        "CACHE_MODE": "OPTIMIZE_SIZE",
    }


def model_with_a_cache_of_shape(dimensions: list[int]):
    import openvino
    from openvino import opset6
    from openvino.op.util import Variable, VariableInfo

    shape = openvino.PartialShape([openvino.Dimension() if size < 0 else openvino.Dimension(size) for size in dimensions])
    initial = opset6.parameter(shape, openvino.Type.f32, name="initial")
    information = VariableInfo()
    information.data_shape = shape
    information.data_type = openvino.Type.f32
    information.variable_id = "past_key_values.0.key"
    variable = Variable(information)
    read = opset6.read_value(initial, variable)
    assign = opset6.assign(read, variable)
    return openvino.Model([opset6.result(read)], [assign], [initial], "cache")


def test_the_cache_axes_are_read_from_the_model_as_the_runtime_reads_them() -> None:
    assert convert_lm.kv_cache_axes(model_with_a_cache_of_shape([-1, 4, 0, 64])) == (0, 2)
    assert convert_lm.kv_cache_axes(model_with_a_cache_of_shape([4, 0, -1, 64])) == (2, 1)


def test_a_model_without_a_cache_takes_the_usual_axes() -> None:
    import openvino
    from openvino import opset6

    plain = opset6.parameter([1, 3], openvino.Type.f32, name="x")
    assert convert_lm.kv_cache_axes(openvino.Model([opset6.result(plain)], [plain], "plain")) == (0, 2)


def test_the_provenance_records_what_the_site_checks(tmp_path: Path) -> None:
    blob = b"compiled schedule"
    (tmp_path / convert_lm.NPU_BLOB).write_bytes(blob)
    target = convert_lm.check_npu_target("NPU4000", 1688, 1024, 128)
    convert_lm.write_npu_provenance(tmp_path, target, "2026.4.1-22982", 458759)
    written = json.loads((tmp_path / convert_lm.NPU_PROVENANCE).read_text())
    assert written == {
        "platform": "NPU4000",
        "driver_version": 1688,
        "openvino_version": "2026.4.1-22982",
        "compiler_version": 458759,
        "max_prompt_len": 1024,
        "min_response_len": 128,
        "blob_sha256": hashlib.sha256(blob).hexdigest(),
    }


def test_the_command_refuses_a_template_name_that_leaves_the_output(tmp_path: Path) -> None:
    """specs/0189 DVF-3: the exporter's library writes each template under its name."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (checkpoint / "tokenizer_config.json").write_text(json.dumps({"chat_template": {"../../escaped": "x"}}))
    command = [sys.executable, convert_lm.__file__, checkpoint, tmp_path / "out", "--weights", "int4", "--name", "qwen3"]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert completed.returncode == 1
    assert "names a chat template" in completed.stderr
