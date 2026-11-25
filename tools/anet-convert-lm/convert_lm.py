"""Converts a local Hugging Face language-model checkpoint to OpenVINO IR on the build machine
(specs/0100 ILM-1, ILM-2), and with `--npu-platform` compiles it for an Intel NPU (specs/0108 INP-7).

    uv run --locked python convert_lm.py <checkpoint> <out> --weights int4|int8|f16 --name <name>
        [--npu-platform <platform> --npu-driver-version <version>
         [--npu-max-prompt 1024] [--npu-min-response 128]]

The export runs in a child process with no home directory, so the exporter's usage telemetry finds
no consent and stays off, and with the Hugging Face libraries offline; a checkpoint that names code
of its own is refused. The IR is then checked against the checkpoint: for each prefix of fixed
prompts, the greedy next token of the IR must equal the checkpoint's in the share the weight format
allows, and the figures are written to `<out>/agreement.json`. The model's files are then named
`<name>.xml` and `<name>.bin`, the name the service lists the model by (specs/0100 ILM-4).

With `--npu-platform`, the IR is compiled for that NPU with the NPU plugin's own compiler, with the
properties the runtime's NPU language-model path compiles it with, and the blob is written without
weights as `npu_model.blob` beside `npu_model.json`, which records what the site's worker checks
before importing it: the platform and the NPU driver version the blob is made for. The blob runs
only on that driver (specs/0108 INP-8), so a site whose driver changes needs the model compiled
again.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

WEIGHT_FORMATS = {"int4": "int4", "int8": "int8", "f16": "fp16"}
AGREEMENT_FLOOR = {"int4": 0.9, "int8": 0.9, "f16": 0.99}
PROMPTS = [
    "The pressure in the cooling loop rose because",
    "Write one sentence about checking a conveyor belt before a shift.",
    "Translate to German: the valve is closed.",
    "List three causes of a motor running hot:",
    "Q: What is 17 plus 25?\nA:",
    "The operator acknowledged the warning and then",
    "def add(a, b):\n    return",
    "A short note for the next shift: the filter",
]
ISOLATED = "ANET_CONVERT_LM_ISOLATED"
# A name the service can list and a file system can hold: the model names of anet's bundles.
MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
REQUIRED_OUTPUTS = [
    "openvino_model.xml",
    "openvino_model.bin",
    "openvino_tokenizer.xml",
    "openvino_tokenizer.bin",
    "openvino_detokenizer.xml",
    "openvino_detokenizer.bin",
    "config.json",
]


# The platforms the NPU plugin's compiler of OpenVINO 2026.4.1 names (specs/0108 Context).
NPU_PLATFORMS = ("NPU3720", "NPU4000", "NPU5010", "NPU5020", "NPU6010")
NPU_BLOB = "npu_model.blob"
NPU_PROVENANCE = "npu_model.json"
# The runtime's own prompt and answer lengths on the NPU (`get_npu_model_config` in engine/lm).
NPU_DEFAULT_MAX_PROMPT = 1024
NPU_DEFAULT_MIN_RESPONSE = 128


class ConversionError(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class NpuTarget:
    platform: str
    driver_version: int
    max_prompt_len: int
    min_response_len: int


def refuse_remote_code(checkpoint: Path) -> None:
    config_path = checkpoint / "config.json"
    if not config_path.is_file():
        raise ConversionError(f"{checkpoint} has no config.json; it is not a checkpoint")
    config = json.loads(config_path.read_text())
    if "auto_map" in config:
        raise ConversionError(
            f"{config_path} names code of its own (auto_map: {sorted(config['auto_map'])}); "
            "remote code is never run"
        )
    tokenizer_config = checkpoint / "tokenizer_config.json"
    if tokenizer_config.is_file() and "auto_map" in json.loads(tokenizer_config.read_text()):
        raise ConversionError(f"{tokenizer_config} names code of its own; remote code is never run")


def isolated_environment(scratch: Path) -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if key in {"PATH", "LANG", "LC_ALL", "TMPDIR", "VIRTUAL_ENV"}
    }
    environment.update(
        {
            # A home that does not exist: the telemetry library then finds no consent directory
            # and declines, where a missing consent file in a real home would count as consent.
            "HOME": str(scratch / "no-home"),
            "HF_HOME": str(scratch / "hf"),
            "TORCH_HOME": str(scratch / "torch"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            ISOLATED: "1",
        }
    )
    return environment


def export(checkpoint: Path, out: Path, weights: str) -> None:
    from optimum.commands.optimum_cli import main as optimum_cli

    sys.argv = [
        "optimum-cli",
        "export",
        "openvino",
        "--model",
        str(checkpoint),
        "--task",
        "text-generation-with-past",
        "--weight-format",
        WEIGHT_FORMATS[weights],
        str(out),
    ]
    optimum_cli()
    missing = [name for name in REQUIRED_OUTPUTS if not (out / name).is_file()]
    if missing:
        raise ConversionError(f"the export wrote no {', '.join(missing)}")


def telemetry_declined() -> bool:
    from openvino_telemetry.utils.opt_in_checker import ConsentCheckResult, OptInChecker

    return OptInChecker().check(enable_opt_in_dialog=False) == ConsentCheckResult.DECLINED


def greedy_next_tokens(generate, tokenizer, prompt: str) -> tuple[list[int], list[int]]:
    """The prompt's tokens, and for each prefix of at least one token the next token `generate`
    picks greedily."""
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    picks = []
    for end in range(1, ids.shape[1] + 1):
        prefix = ids[:, :end]
        produced = generate(prefix)
        picks.append(int(produced[0, end]))
    return ids[0].tolist(), picks


def agreement(checkpoint: Path, out: Path) -> dict:
    import torch
    from optimum.intel import OVModelForCausalLM
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    reference = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=torch.float32
    ).eval()
    converted = OVModelForCausalLM.from_pretrained(
        out,
        local_files_only=True,
        device="CPU",
        # The arm64 CPU plugin cannot build the f16 matrix multiply (specs/0083 finding).
        ov_config={"INFERENCE_PRECISION_HINT": "f32"},
    )

    def generate_with(model):
        def generate(prefix):
            with torch.no_grad():
                return model.generate(
                    prefix,
                    attention_mask=torch.ones_like(prefix),
                    max_new_tokens=1,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

        return generate

    agreeing = 0
    total = 0
    for prompt in PROMPTS:
        _, wanted = greedy_next_tokens(generate_with(reference), tokenizer, prompt)
        _, found = greedy_next_tokens(generate_with(converted), tokenizer, prompt)
        agreeing += sum(1 for a, b in zip(wanted, found) if a == b)
        total += len(wanted)
    return {"prompts": len(PROMPTS), "positions": total, "agreeing": agreeing, "share": agreeing / total}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_name(name: str) -> None:
    if not MODEL_NAME.match(name) or name.startswith("openvino_"):
        raise ConversionError(
            f"{name!r} is not a model name: letters, digits, dots, dashes and underscores, "
            "starting with a letter or digit, not openvino_"
        )


def name_model_files(out: Path, name: str) -> dict[str, str]:
    """Renames the model's IR and weights after the model; returns each file's final name."""
    renamed = {}
    for extension in ("xml", "bin"):
        source = out / f"openvino_model.{extension}"
        target = out / f"{name}.{extension}"
        source.rename(target)
        renamed[source.name] = target.name
    return renamed


def check_npu_target(
    platform: str | None, driver_version: int | None, max_prompt_len: int, min_response_len: int
) -> NpuTarget | None:
    """The NPU the blob is compiled for, or None when no NPU is asked for."""
    if platform is None and driver_version is None:
        return None
    if platform is None or driver_version is None:
        raise ConversionError("--npu-platform and --npu-driver-version are given together")
    if platform not in NPU_PLATFORMS:
        raise ConversionError(
            f"{platform!r} is not an NPU platform the compiler names; it names {', '.join(NPU_PLATFORMS)}"
        )
    if driver_version <= 0:
        raise ConversionError(f"--npu-driver-version {driver_version} is not a driver version")
    if max_prompt_len <= 0 or min_response_len <= 0:
        raise ConversionError("--npu-max-prompt and --npu-min-response are positive token counts")
    return NpuTarget(platform, driver_version, max_prompt_len, min_response_len)


def kv_cache_axes(model) -> tuple[int, int]:
    """The batch and sequence axes of the model's key-value cache, read as the runtime reads them
    (`get_kv_axes_pos` in engine/lm): from the first four-dimensional ReadValue, whose sequence
    axis is the one of length 0 and whose batch axis is the dynamic one; [batch, heads, sequence,
    head size] when the model has none."""
    batch, sequence = 0, 2
    for operation in model.get_ops():
        if operation.get_type_name() != "ReadValue" or operation.get_input_size() < 1:
            continue
        shape = operation.get_input_partial_shape(0)
        if shape.rank.is_dynamic or shape.rank.get_length() != 4:
            continue
        for axis in range(4):
            dimension = shape[axis]
            if dimension.is_static and dimension.get_length() == 0:
                sequence = axis
            elif dimension.is_dynamic:
                batch = axis
        break
    return batch, sequence


def npu_compile_properties(target: NpuTarget, batch_axis: int, sequence_axis: int) -> dict[str, str]:
    """The runtime's NPU language-model properties (`update_npu_config` in engine/lm), compiled by
    the plugin's own compiler for the named platform and exported without weights."""
    return {
        "NPU_USE_NPUW": "YES",
        "NPUW_LLM": "YES",
        "NPUW_LLM_BATCH_DIM": str(batch_axis),
        "NPUW_LLM_SEQ_LEN_DIM": str(sequence_axis),
        "NPUW_LLM_MAX_PROMPT_LEN": str(target.max_prompt_len),
        "NPUW_LLM_MIN_RESPONSE_LEN": str(target.min_response_len),
        "NPU_COMPILER_TYPE": "PLUGIN",
        "NPU_PLATFORM": target.platform,
        "CACHE_MODE": "OPTIMIZE_SIZE",
    }


def write_npu_provenance(
    out: Path, target: NpuTarget, openvino_version: str, compiler_version: int
) -> dict:
    provenance = {
        "platform": target.platform,
        "driver_version": target.driver_version,
        "openvino_version": openvino_version,
        "compiler_version": compiler_version,
        "max_prompt_len": target.max_prompt_len,
        "min_response_len": target.min_response_len,
        "blob_sha256": sha256_of(out / NPU_BLOB),
    }
    (out / NPU_PROVENANCE).write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def compile_for_npu(out: Path, name: str, target: NpuTarget) -> dict:
    import openvino

    core = openvino.Core()
    model = core.read_model(out / f"{name}.xml")
    batch_axis, sequence_axis = kv_cache_axes(model)
    properties = npu_compile_properties(target, batch_axis, sequence_axis)
    compiled = core.compile_model(model, "NPU", properties)
    (out / NPU_BLOB).write_bytes(compiled.export_model())
    compiler_version = int(
        core.get_property(
            "NPU", "NPU_COMPILER_VERSION", {"NPU_COMPILER_TYPE": "PLUGIN", "NPU_PLATFORM": target.platform}
        )
    )
    return write_npu_provenance(out, target, openvino.get_version(), compiler_version)


def child(checkpoint: Path, out: Path, weights: str, name: str, npu_target: NpuTarget | None) -> None:
    if not telemetry_declined():
        raise ConversionError("the exporter's telemetry is not declined in the isolated environment")
    export(checkpoint, out, weights)
    figures = agreement(checkpoint, out)
    figures["weights"] = weights
    figures["floor"] = AGREEMENT_FLOOR[weights]
    if figures["share"] >= AGREEMENT_FLOOR[weights]:
        renamed = name_model_files(out, name)
    else:
        renamed = {}
    figures["files"] = {
        renamed.get(file, file): sha256_of(out / renamed.get(file, file)) for file in REQUIRED_OUTPUTS
    }
    (out / "agreement.json").write_text(json.dumps(figures, indent=2) + "\n")
    if figures["share"] < AGREEMENT_FLOOR[weights]:
        raise ConversionError(
            f"the IR agrees with the checkpoint on {figures['share']:.3f} of next tokens, "
            f"below {AGREEMENT_FLOOR[weights]} for {weights}"
        )
    summary = {key: figures[key] for key in ("weights", "positions", "share")}
    if npu_target is not None:
        provenance = compile_for_npu(out, name, npu_target)
        summary["npu"] = {key: provenance[key] for key in ("platform", "driver_version", "blob_sha256")}
    print(json.dumps(summary))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights", choices=sorted(WEIGHT_FORMATS), required=True)
    parser.add_argument("--name", required=True, help="the name the service lists the model by")
    parser.add_argument("--npu-platform", help=f"compile for this Intel NPU: {', '.join(NPU_PLATFORMS)}")
    parser.add_argument("--npu-driver-version", type=int, help="the site's NPU driver version the blob is for")
    parser.add_argument("--npu-max-prompt", type=int, default=NPU_DEFAULT_MAX_PROMPT)
    parser.add_argument("--npu-min-response", type=int, default=NPU_DEFAULT_MIN_RESPONSE)
    arguments = parser.parse_args()
    checkpoint = arguments.checkpoint.resolve()
    out = arguments.out.resolve()
    try:
        refuse_remote_code(checkpoint)
        check_name(arguments.name)
        npu_target = check_npu_target(
            arguments.npu_platform,
            arguments.npu_driver_version,
            arguments.npu_max_prompt,
            arguments.npu_min_response,
        )
        if os.environ.get(ISOLATED) == "1":
            child(checkpoint, out, arguments.weights, arguments.name, npu_target)
            return 0
        if out.exists() and any(out.iterdir()):
            raise ConversionError(f"{out} is not empty")
        with tempfile.TemporaryDirectory(prefix="anet-convert-lm-") as scratch:
            completed = subprocess.run(
                [sys.executable, "-I", str(Path(__file__).resolve()), *sys.argv[1:]],
                env=isolated_environment(Path(scratch)),
                check=False,
            )
        return completed.returncode
    except ConversionError as error:
        print(f"anet-convert-lm: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
