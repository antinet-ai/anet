"""Compiles the micro tier's NPU test models (specs/0074 ETU-4).

Each source model is compiled by the pinned Vela for each NPU configuration the suite runs, on the
build machine. The compiled models and a provenance file with the command, versions and digests
are written to micro/tests/npu/ and committed, so a device build never runs a compiler.

Usage: uv run --locked python -I compile_npu_models.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

MICRO_ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "person_detect": MICRO_ROOT / "runtime" / "anet_runtime" / "micro" / "models" / "person_detect.tflite",
}
OUTPUT = MICRO_ROOT / "tests" / "npu"
CONFIGURATIONS = {
    "ethos-u55-128": ["--system-config", "Ethos_U55_High_End_Embedded", "--memory-mode", "Shared_Sram"],
    "ethos-u65-256": ["--system-config", "Ethos_U65_High_End", "--memory-mode", "Shared_Sram"],
    "ethos-u85-256": ["--system-config", "Ethos_U85_SYS_DRAM_Mid", "--memory-mode", "Shared_Sram"],
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_one(name: str, source: Path, accelerator: str, options: list[str]) -> dict:
    with tempfile.TemporaryDirectory() as scratch:
        command = [sys.executable, "-m", "ethosu.vela", str(source), "--accelerator-config", accelerator, *options, "--output-dir", scratch]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"Vela failed on {source.name} for {accelerator}:\n{completed.stdout}\n{completed.stderr}")
        produced = Path(scratch) / f"{source.stem}_vela.tflite"
        if not produced.is_file():
            raise RuntimeError(f"Vela wrote no {produced.name} for {accelerator}")
        target = OUTPUT / f"{name}.{accelerator}.tflite"
        shutil.copyfile(produced, target)
    return {
        "model": target.name,
        "sha256": sha256(target),
        "source": source.relative_to(MICRO_ROOT).as_posix(),
        "source_sha256": sha256(source),
        "accelerator": accelerator,
        "options": options,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = [compile_one(name, source, accelerator, options) for name, source in SOURCES.items() for accelerator, options in CONFIGURATIONS.items()]
    provenance = {"vela": version("ethos-u-vela"), "python": sys.version.split()[0], "models": records}
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    for record in records:
        print(f"{record['model']} {record['sha256'][:16]}")


if __name__ == "__main__":
    main()
