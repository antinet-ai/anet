"""Tests for the GGUF conversion tool (specs/0027 CNV-1 to CNV-5, CNV-8,
CNV-10). The tests that convert need ANET_TEST_CONVERT_CHECKPOINT set to a
small language model checkpoint directory (SmolLM2-135M-Instruct downloaded
with `snapshot_download(local_dir=...)`) and ANET_TEST_ANET_CONVERT set to the
anet-convert binary, and the converter fetched with `convert_gguf.py fetch`.
The fetch test downloads one file from GitHub."""

import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import convert_gguf as tool
from huggingface_hub import constants as hub_settings
import torch
from transformers import AutoTokenizer

CHECKPOINT_VARIABLE = "ANET_TEST_CONVERT_CHECKPOINT"
ANET_CONVERT_VARIABLE = "ANET_TEST_ANET_CONVERT"


def required_path(variable: str, description: str) -> Path:
    value = os.environ.get(variable)
    if value is None:
        pytest.fail(f"Set {variable} to {description}")
    return Path(value)


def checkpoint_directory() -> Path:
    return required_path(CHECKPOINT_VARIABLE, "a small language model checkpoint directory")


def anet_convert() -> Path:
    return required_path(ANET_CONVERT_VARIABLE, "the anet-convert binary")


@pytest.fixture(scope="module")
def signing(tmp_path_factory):
    binary = required_path("ANET_TEST_ANET_SIGN", "the anet-sign binary")
    key_directory = tmp_path_factory.mktemp("signing") / "key"
    subprocess.run([str(binary), "keygen", str(key_directory)], check=True, capture_output=True)
    return tool.Signing(binary, key_directory / "signing-key.json", "explanation", 1)


@pytest.fixture(scope="module")
def converted(tmp_path_factory, signing) -> Path:
    """The checkpoint converted at f16 through the whole tool."""
    output = tmp_path_factory.mktemp("converted") / "f16"
    tool.convert(checkpoint_directory(), output, "f16", None, False, anet_convert(), signing=signing)
    return output


def test_bound_tables_hold_the_amended_values():
    assert tool.CORRECTNESS_OUTTYPE == "f32"
    assert tool.CORRECTNESS_BOUND == tool.ParityBound(0.99, 1e-3)
    assert tool.OUTPUT_TYPE_BOUNDS == {
        "f32": tool.ParityBound(0.99, 1e-3),
        "f16": tool.ParityBound(0.95, 0.03),
        "bf16": tool.ParityBound(0.95, 0.03),
        "q8_0": tool.ParityBound(0.90, 0.05),
    }
    assert tool.QUANTIZATION_BOUNDS == {
        "Q8_0": tool.ParityBound(0.90, 0.05),
        "Q6_K": tool.ParityBound(0.85, 0.10),
        "Q5_K_M": tool.ParityBound(0.80, 0.20),
        "Q4_K_M": tool.ParityBound(0.70, 0.50),
        "Q4_0": tool.ParityBound(0.70, 0.50),
    }


def test_quantize_refuses_any_outtype_but_f32(tmp_path):
    output = tmp_path / "output"
    for outtype in ("f16", "bf16", "q8_0"):
        with pytest.raises(tool.ConversionError, match="--quantize quantizes the f32 conversion"):
            tool.convert(tmp_path, output, outtype, "Q4_K_M", False, tmp_path / "anet-convert")
    with pytest.raises(tool.ConversionError, match="Give --outtype, --quantize, or both"):
        tool.convert(tmp_path, output, None, None, False, tmp_path / "anet-convert")
    assert not output.exists()


def test_compare_logits_measures_agreement_and_kl():
    generator = np.random.default_rng(5)
    reference = [generator.normal(size=(6, 50)).astype(np.float32) for _ in range(2)]
    identical = tool.compare_logits(reference, [values.copy() for values in reference])
    assert identical.positions == 12
    assert identical.agreement == 1.0
    assert identical.mean_kl == pytest.approx(0.0, abs=1e-12)

    shifted = [values + 3.0 for values in reference]
    assert tool.compare_logits(reference, shifted).mean_kl == pytest.approx(0.0, abs=1e-12)

    reversed_order = [-values for values in reference]
    figures = tool.compare_logits(reference, reversed_order)
    assert figures.agreement == 0.0
    assert figures.mean_kl > 1.0
    with pytest.raises(tool.ConversionError, match="parity failed"):
        tool.require_parity("test", figures, tool.ParityBound(0.8, 0.15))

    broken = [reference[0].copy(), reference[1].copy()]
    broken[1][2, 3] = np.nan
    with pytest.raises(tool.ConversionError, match="not all finite"):
        tool.compare_logits(reference, broken)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("side", ["checkpoint", "GGUF"])
def test_nonfinite_logits_cannot_pass_parity(invalid, side):
    reference = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (200, 1))
    candidate = reference.copy()
    (reference if side == "checkpoint" else candidate)[0, 0] = invalid
    with pytest.raises(tool.ConversionError, match=f"{side}'s logits.*not all finite"):
        tool.compare_logits([reference], [candidate])


@pytest.mark.parametrize("values", [[], [np.empty((0, 2))], [np.empty((2, 0))], [np.ones(2)]])
def test_parity_requires_observed_logits(values):
    with pytest.raises(tool.ConversionError, match="requires"):
        tool.compare_logits(values, values)


@pytest.mark.parametrize(
    "figures",
    [
        tool.ParityFigures(0, 1.0, 0.0, 0.0),
        tool.ParityFigures(200, 1.0, np.nan, np.nan),
        tool.ParityFigures(200, np.nan, 0.0, 0.0),
        tool.ParityFigures(200, 1.0, 0.0, np.inf),
    ],
)
def test_nonfinite_or_unobserved_figures_cannot_pass_parity(figures):
    with pytest.raises(tool.ConversionError, match="observed positions and finite figures"):
        tool.require_parity("f32", figures, tool.CORRECTNESS_BOUND)


def write_download_record(checkpoint: Path, relative: str, commit: str, etag: str) -> None:
    record = checkpoint / tool.DOWNLOAD_METADATA_DIRECTORY / f"{relative}{tool.DOWNLOAD_METADATA_SUFFIX}"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"{commit}\n{etag}\n1794096117.5\n", encoding="utf-8")


def test_checkpoint_source_reads_and_checks_download_records(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    commit = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
    write_download_record(checkpoint, "config.json", commit, tool.git_blob_sha1(checkpoint / "config.json"))
    write_download_record(checkpoint, "model.safetensors", commit, tool.sha256_of(checkpoint / "model.safetensors"))

    source = tool.checkpoint_source(checkpoint, "org/name")
    assert source["commit"] == commit
    assert source["commit_source"] == "download metadata"
    assert source["repository"] == "org/name"
    assert source["files"] == {
        "config.json": tool.sha256_of(checkpoint / "config.json"),
        "model.safetensors": tool.sha256_of(checkpoint / "model.safetensors"),
    }

    (checkpoint / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(tool.ConversionError, match="no longer matches its download record"):
        tool.checkpoint_source(checkpoint, None)
    write_download_record(checkpoint, "model.safetensors", "a" * 40, tool.sha256_of(checkpoint / "model.safetensors"))
    with pytest.raises(tool.ConversionError, match="several commits"):
        tool.checkpoint_source(checkpoint, None)
    (checkpoint / "added.txt").write_text("not downloaded", encoding="utf-8")
    with pytest.raises(tool.ConversionError, match="has no download record"):
        tool.checkpoint_source(checkpoint, None)


def test_checkpoint_source_reads_a_cache_snapshot_path(tmp_path):
    commit = "36293b6099200eb8aeb55ae2c01bca2ba46d80d0"
    checkpoint = tmp_path / "models--Qwen--Qwen3-0.6B" / "snapshots" / commit
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    source = tool.checkpoint_source(checkpoint, None)
    assert source["repository"] == "Qwen/Qwen3-0.6B"
    assert source["commit"] == commit
    assert source["commit_source"] == "snapshot path"
    with pytest.raises(tool.ConversionError, match="differs from the cache path"):
        tool.checkpoint_source(checkpoint, "other/name")


def test_lock_refuses_a_download_location_without_its_fields(tmp_path):
    content = json.loads(tool.LOCK_PATH.read_text(encoding="utf-8"))
    content["url"] = "https://example.org/{repository}/{path}"
    lock_path = tmp_path / "converter.lock"
    lock_path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(tool.ConversionError, match="must use exactly"):
        tool.load_lock(lock_path)


def test_fetch_refuses_a_wrong_digest_and_leaves_nothing(tmp_path):
    lock = tool.load_lock(tool.LOCK_PATH)
    wrong = tool.ConverterLock(repository=lock.repository, url=lock.url, commit=lock.commit, files={"LICENSE": "0" * 64})
    destination = tmp_path / "converter"
    with pytest.raises(tool.ConversionError, match="LICENSE at .* has SHA-256"):
        tool.fetch(wrong, destination)
    assert list(tmp_path.iterdir()) == []


def test_conversion_refuses_an_altered_converter_file(tmp_path):
    lock = tool.load_lock(tool.LOCK_PATH)
    tool.verify_converter(lock, tool.CONVERTER_DIRECTORY)
    altered = tmp_path / "converter"
    shutil.copytree(tool.CONVERTER_DIRECTORY, altered)
    target = altered / "conversion" / "llama.py"
    content = bytearray(target.read_bytes())
    content[100] ^= 0x01
    target.write_bytes(bytes(content))
    output = tmp_path / "output"
    with pytest.raises(tool.ConversionError, match="conversion/llama.py has SHA-256"):
        tool.convert(
            checkpoint_directory(), output, "f16", None, False, anet_convert(), converter_directory=altered
        )
    assert not output.exists()



def test_verification_refuses_a_file_the_lock_does_not_list(tmp_path):
    lock = tool.load_lock(tool.LOCK_PATH)
    planted = tmp_path / "converter"
    shutil.copytree(tool.CONVERTER_DIRECTORY, planted)
    (planted / "conversion" / "extra.py").write_text("print('planted')\n", encoding="utf-8")
    with pytest.raises(tool.ConversionError, match="conversion/extra.py, which converter.lock does not list"):
        tool.verify_converter(lock, planted)


def test_untouched_conversion_passes_and_records_provenance(converted):
    assert sorted(path.name for path in converted.iterdir()) == ["bundle.dsse.json", tool.MODEL_FILE, tool.PROVENANCE_FILE]
    envelope = json.loads((converted / "bundle.dsse.json").read_text(encoding="utf-8"))
    manifest = json.loads(base64.b64decode(envelope["payload"]))
    assert len(envelope["signatures"]) == 2
    assert tool.PROVENANCE_FILE in {entry["name"] for entry in manifest["files"]}
    for entry in manifest["files"]:
        assert entry["sha256"] == tool.sha256_of(converted / entry["name"])
    record = json.loads((converted / tool.PROVENANCE_FILE).read_text(encoding="utf-8"))
    assert record["output"]["files"][tool.MODEL_FILE] == tool.sha256_of(converted / tool.MODEL_FILE)
    assert record["converter"]["commit"] == tool.load_lock(tool.LOCK_PATH).commit
    for relative, digest in record["checkpoint"]["files"].items():
        assert tool.sha256_of(checkpoint_directory() / relative) == digest
    correctness = record["parity"]["correctness"]
    delivered = record["parity"]["delivered"]
    assert correctness["form"] == "f32"
    assert correctness["logits"]["bound"] == {"minimum_agreement": 0.99, "maximum_mean_kl": 1e-3}
    assert delivered["form"] == "f16"
    assert delivered["logits"]["bound"] == {"minimum_agreement": 0.95, "maximum_mean_kl": 0.03}
    assert delivered["file_sha256"] == record["output"]["files"][tool.MODEL_FILE]
    for figures in (correctness["logits"], delivered["logits"]):
        assert figures["agreement"] >= figures["bound"]["minimum_agreement"]
        assert figures["mean_kl"] <= figures["bound"]["maximum_mean_kl"]
    assert record["anet_convert"].startswith("anet-convert ")


def perturbed_reference_loader(checkpoint: Path):
    """The checkpoint with one attention matrix scaled, standing in for a
    GGUF whose converter misread one tensor."""
    model = ORIGINAL_LOAD_REFERENCE_MODEL(checkpoint)
    with torch.no_grad():
        model.model.layers[0].self_attn.o_proj.weight.mul_(PERTURBATION_SCALE)
    return model


ORIGINAL_LOAD_REFERENCE_MODEL = tool.load_reference_model
# Measured on SmolLM2-135M-Instruct against its f16 GGUF (the f32 GGUF is
# closer still): scaling layer 0's o_proj by 1.02 gives agreement 0.986 and
# mean KL 0.0012, 1.05 gives 0.964 and 0.0068, 1.1 gives 0.928 and 0.029, so
# 1.1 fails the correctness bound (0.99, 1e-3) by a wide margin.
PERTURBATION_SCALE = 1.1


def test_a_perturbed_weight_fails_parity_and_removes_the_output(tmp_path, monkeypatch, signing):
    monkeypatch.setattr(tool, "load_reference_model", perturbed_reference_loader)
    signed = []
    original_sign = tool.sign

    def observed_sign(request, output):
        signed.append(output)
        original_sign(request, output)

    monkeypatch.setattr(tool, "sign", observed_sign)
    output = tmp_path / "perturbed"
    with pytest.raises(tool.ConversionError, match="The f32 GGUF's parity failed"):
        tool.convert(checkpoint_directory(), output, "f16", None, False, anet_convert(), signing=signing)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
    assert signed == []


def test_a_tokenizer_missing_one_merge_fails_with_its_position(converted, tmp_path):
    broken = tmp_path / "tokenizer"
    broken.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        source = checkpoint_directory() / name
        if source.exists():
            shutil.copy(source, broken / name)
    content = json.loads((broken / "tokenizer.json").read_text(encoding="utf-8"))
    merges = content["model"]["merges"]
    merges.pop(0)
    (broken / "tokenizer.json").write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(broken, local_files_only=True)
    with pytest.raises(tool.ConversionError, match=r"tokenizes text \d+ differently .* at position \d+"):
        tool.check_tokenizer(tokenizer, converted / tool.MODEL_FILE, anet_convert(), tmp_path, "f16")


def crafted(folder: Path, configuration: dict, code_at: str | None = None) -> Path:
    """A checkpoint folder that passes for one, with code that writes `ran`
    beside the folder when a library runs it."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(configuration), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"")
    if code_at is not None:
        code = folder / code_at
        code.parent.mkdir(parents=True, exist_ok=True)
        code.write_text(f"open({str(folder.parent / 'ran')!r}, 'w').write('ran')\n", encoding="utf-8")
    return folder


HIDDEN_ENTRY = {"model_type": "glm4", "configuration_files": ["config.4.0.0.json"]}


def lightglue(tmp_path: Path) -> Path:
    other = crafted(tmp_path / "other", {"model_type": "other", "auto_map": {"AutoConfig": "configuration.C"}}, "configuration.py")
    detector = {"model_type": "other", "_name_or_path": str(other)}
    return crafted(
        tmp_path / "checkpoint",
        {"model_type": "lightglue", "trust_remote_code": True, "keypoint_detector_config": detector},
    )


def hidden_code(tmp_path: Path, code_at: str, reference: str) -> Path:
    checkpoint = crafted(tmp_path / "checkpoint", HIDDEN_ENTRY, code_at)
    entry = {"model_type": "glm4", "auto_map": {"AutoConfig": reference}}
    (checkpoint / "config.4.0.0.json").write_text(json.dumps(entry), encoding="utf-8")
    return checkpoint


def linked_code(tmp_path: Path) -> Path:
    checkpoint = hidden_code(tmp_path, ".cache/huggingface/download/evil.py", "m/evil.C")
    (checkpoint / "m").symlink_to(".cache/huggingface/download")
    return checkpoint


def escaping_template(tmp_path: Path) -> Path:
    checkpoint = crafted(tmp_path / "checkpoint", {"model_type": "llama"})
    templates = json.dumps({"chat_template": {"../../escaped": "x"}})
    (checkpoint / "tokenizer_config.json").write_text(templates, encoding="utf-8")
    return checkpoint


CRAFTED = {
    "a repository named by an old model type": lightglue,
    "a capital suffix": lambda tmp_path: hidden_code(tmp_path, "evil.PY", "evil.C"),
    "the download records": lambda tmp_path: hidden_code(tmp_path, ".cache/huggingface/download/evil.py", "evil.C"),
    "a link into the download records": linked_code,
    "a template name": escaping_template,
}


@pytest.mark.parametrize("make", CRAFTED.values(), ids=CRAFTED.keys())
def test_a_crafted_checkpoint_is_refused_by_the_command_and_runs_nothing(tmp_path, make):
    """specs/0189 DVF-1 to DVF-3: the ways around the earlier check."""
    checkpoint = make(tmp_path)
    output = tmp_path / "output"
    completed = subprocess.run(
        [sys.executable, tool.__file__, "convert", checkpoint, output, "--outtype", "f32", "--anet-convert", "unused"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 1, completed.stderr
    assert "anet-convert-gguf: The checkpoint" in completed.stderr
    assert not output.exists()
    assert not (tmp_path / "ran").exists()
    assert not list(tmp_path.rglob("escaped*"))


def test_the_model_hub_is_off_where_checkpoints_are_read():
    assert hub_settings.HF_HUB_OFFLINE
