"""Converts a Hugging Face language model to GGUF for the anet engine (specs/0027).

`fetch` downloads the language-model runtime's converter at the commit and
from the location `converter.lock` pins, file by file against its digests. `convert` runs that converter on a checkpoint at
f32 and checks that the GGUF tokenizes like the checkpoint and that its
next-token distributions match the checkpoint's in PyTorch at f32 (the
correctness step). It then makes the delivered form, a converter output type
or an `anet-convert` quantization (the engine's own runtime) of the f32
file, holds it to that form's loss bound, writes `provenance.json`, and signs
the directory with `anet-sign` when asked.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import string
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from importlib.metadata import distributions
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
    MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
)

TOOL_DIRECTORY = Path(__file__).resolve().parent
LOCK_PATH = TOOL_DIRECTORY / "converter.lock"
CONVERTER_DIRECTORY = TOOL_DIRECTORY / "lm-converter-5f55650a"
CONVERTER_SCRIPT = "convert_hf_to_gguf.py"
RAW_FILE_URL_FIELDS = {"repository", "commit", "path"}
FETCH_TIMEOUT_SECONDS = 60
CONVERTER_MESSAGE_CHARACTERS = 4000

MODEL_FILE = "model.gguf"
PROJECTOR_FILE = "mmproj.gguf"
PROVENANCE_FILE = "provenance.json"
SIGNED_KIND = "base"

CHECKPOINT_CONFIG = "config.json"
CHECKPOINT_WEIGHT_PATTERNS = ("*.safetensors", "pytorch_model*.bin")
DOWNLOAD_METADATA_DIRECTORY = Path(".cache") / "huggingface" / "download"
DOWNLOAD_METADATA_SUFFIX = ".metadata"
COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
CACHE_REPOSITORY_PATTERN = re.compile(r"models--([^/]+?)--([^/]+)")


@dataclass(frozen=True)
class ParityBound:
    minimum_agreement: float
    maximum_mean_kl: float


# specs/0027 as amended from the record set's measurements: the converter
# at f32 matches the checkpoint almost exactly (Qwen3-0.6B, SmolVLM-256M:
# mean KL below 1e-4), so an f32 conversion that misses this bound is wrong.
# Every conversion passes it before any other form is made.
CORRECTNESS_OUTTYPE = "f32"
CORRECTNESS_BOUND = ParityBound(0.99, 1e-3)

# The loss each delivered form may add against the checkpoint. Half precision
# and quantization lose accuracy through the runtime's reduced-precision
# arithmetic and the quantization itself, more on sub-1B models (measured:
# SmolVLM-256M f16 mean KL 0.0146, Qwen3-0.6B Q4_K_M 0.297).
OUTPUT_TYPE_BOUNDS = {
    "f32": CORRECTNESS_BOUND,
    "f16": ParityBound(0.95, 0.03),
    "bf16": ParityBound(0.95, 0.03),
    "q8_0": ParityBound(0.90, 0.05),
}
QUANTIZATION_BOUNDS = {
    "Q8_0": ParityBound(0.90, 0.05),
    "Q6_K": ParityBound(0.85, 0.10),
    "Q5_K_M": ParityBound(0.80, 0.20),
    "Q4_K_M": ParityBound(0.70, 0.50),
    "Q4_0": ParityBound(0.70, 0.50),
}
# anet-convert does not quantize projectors, so a quantized bundle's projector
# is converted at f16.
QUANTIZED_PROJECTOR_OUTTYPE = "f16"

# CNV-4: several scripts, digits, whitespace runs, code and punctuation,
# tokenized without special tokens on both sides.
TOKENIZER_TEXTS = (
    "The quick brown fox jumps over the lazy dog.",
    "Grüße aus Köln: Straße, Maß und Fußgängerzone.",
    "Ça coûte 12,50 € — n'est-ce pas « cher » ?",
    "Привет, как дела? Всё хорошо, спасибо.",
    "日本語のテキストと漢字、ひらがな、カタカナ。",
    "中文分词测试：今天天气很好，我们去公园散步。",
    "مرحبا بالعالم، هذا اختبار للنص العربي.",
    "नमस्ते दुनिया, यह एक परीक्षण है।",
    "Türkçe: ılık rüzgâr, İstanbul, çğöşü ÇĞÖŞÜ.",
    "Ελληνικά: γειά σου κόσμε.",
    "한국어 문장을 토큰화합니다.",
    "0 1 12 123 1234 12345 123456 3.14159 -42 1e-5 0x1F 1,000,000 2026-11-08",
    "word    four spaces\ttab\t\ttwo tabs\nnewline\n\n\nthree newlines   ",
    "   leading spaces and trailing   ",
    "def mean(values: list[float]) -> float:\n    return sum(values) / len(values)  # average\n",
    "if (a != b && c <= d) { x->y[i] = *p++; } // C++",
    '{"key": [1, 2.5, null, true], "nested": {"a": "b"}}',
    "Punctuation!!! ??? ... --- ___ *** ### @@@ $$$ %%% ^^^ &&& ((( ))) [[[ ]]] {{{ }}} ||| \\\\ // ~~ `` '' \"\"",
    "Emoji 🙂 👍🏽 🇹🇷 ❤️ and symbols ©®™ ∑∫√∞ ≤≥≠",
    "MixedCASE camelCase snake_case kebab-case SCREAMING_CASE",
    "https://example.com/path?query=1&other=two#fragment user@example.org",
)

# CNV-5: fixed prompts of roughly 32 to 96 tokens in several languages; the
# figures are per position over all of them.
PARITY_PROMPTS = (
    "The history of the printing press begins in the fifteenth century, when movable metal type made it "
    "possible to reproduce books far faster than scribes could copy them. Within fifty years, presses were "
    "working in more than two hundred cities across Europe.",
    "Photosynthesis converts light energy into chemical energy. Plants absorb sunlight with chlorophyll, take "
    "in carbon dioxide through small openings in their leaves, and release oxygen as a by-product while "
    "storing energy in sugars.",
    "Die Stadtbibliothek öffnet werktags um neun Uhr und schließt um halb sechs. Am Wochenende ist sie nur "
    "samstags vormittags geöffnet, und ausgeliehene Bücher können jederzeit am Automaten zurückgegeben werden.",
    "Le marché du samedi matin rassemble des producteurs de toute la région. On y trouve des fromages, du "
    "pain encore chaud, des légumes de saison et, en automne, des champignons ramassés la veille.",
    "La receta tradicional lleva arroz, azafrán, judías verdes y garrofón. Se cocina a fuego vivo al "
    "principio y lento al final, para que se forme una capa tostada en el fondo de la paellera.",
    "def fibonacci(count):\n    sequence = [0, 1]\n    while len(sequence) < count:\n        sequence.append(sequence[-1] + "
    "sequence[-2])\n    return sequence[:count]\n\nprint(fibonacci(12))\n",
    "长城是中国古代的防御工程。现存的长城大多建于明代，全长超过两万公里。",
)


class ConversionError(Exception):
    """A step of the conversion did not hold; the message names it."""


@dataclass(frozen=True)
class ConverterLock:
    repository: str
    url: str
    commit: str
    files: dict[str, str]


@dataclass(frozen=True)
class Signing:
    anet_sign: Path
    key: Path
    role: str
    version: int


@dataclass(frozen=True)
class ParityFigures:
    positions: int
    agreement: float
    mean_kl: float
    max_kl: float


# Converter lock and fetch (CNV-1)


def load_lock(path: Path) -> ConverterLock:
    with path.open(encoding="utf-8") as handle:
        content = json.load(handle)
    repository = content.get("repository")
    url = content.get("url")
    commit = content.get("commit")
    files = content.get("files")
    if not isinstance(repository, str) or not repository:
        raise ConversionError(f"{path} names no repository: {repository!r}")
    if not isinstance(url, str) or not url.startswith("https://"):
        raise ConversionError(f"{path} gives no https download location: {url!r}")
    url_fields = {field for _, field, _, _ in string.Formatter().parse(url) if field is not None}
    if url_fields != RAW_FILE_URL_FIELDS:
        raise ConversionError(f"{path} gives the location {url!r}, which must use exactly {sorted(RAW_FILE_URL_FIELDS)}")
    if not isinstance(commit, str) or COMMIT_PATTERN.fullmatch(commit) is None:
        raise ConversionError(f"{path} names no full commit hash: {commit!r}")
    if not isinstance(files, dict) or not files:
        raise ConversionError(f"{path} lists no files")
    for relative, digest in files.items():
        parts = Path(relative).parts
        if Path(relative).is_absolute() or ".." in parts or relative != Path(relative).as_posix():
            raise ConversionError(f"{path} lists {relative!r}, which is not a plain relative path")
        if not isinstance(digest, str) or SHA256_PATTERN.fullmatch(digest) is None:
            raise ConversionError(f"{path} gives {relative} the digest {digest!r}, not a SHA-256")
    return ConverterLock(repository=repository, url=url, commit=commit, files=dict(files))


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(lock: ConverterLock, relative: str) -> bytes:
    url = lock.url.format(repository=lock.repository, commit=lock.commit, path=relative)
    try:
        with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_SECONDS) as response:
            return response.read()
    except urllib.error.URLError as error:
        raise ConversionError(f"Could not download {relative} at {lock.commit}: {error}") from error


def fetch(lock: ConverterLock, destination: Path) -> None:
    """Downloads every locked file into `destination`, which must not exist.
    The files land in a sibling staging directory that becomes `destination`
    only when every digest matched, and is removed otherwise."""
    if destination.exists():
        raise ConversionError(f"{destination} exists; remove it to fetch again")
    staging = destination.with_name(destination.name + ".partial")
    if staging.exists():
        raise ConversionError(f"{staging} exists from an earlier fetch; remove it first")
    staging.mkdir(parents=True)
    try:
        for relative, expected in sorted(lock.files.items()):
            content = download(lock, relative)
            actual = hashlib.sha256(content).hexdigest()
            if actual != expected:
                raise ConversionError(
                    f"{relative} at {lock.commit} has SHA-256 {actual}, not the locked {expected}"
                )
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging)
        raise


def verify_converter(lock: ConverterLock, directory: Path) -> None:
    """Refuses a converter directory that is not exactly the locked files:
    a file missing, added, linked or changed."""
    if not directory.is_dir():
        raise ConversionError(f"The converter is not at {directory}; run `fetch` first")
    present = set()
    for root, directory_names, file_names in os.walk(directory, followlinks=False):
        root_path = Path(root)
        for name in directory_names + file_names:
            if (root_path / name).is_symlink():
                raise ConversionError(f"{root_path / name} is a link; the converter holds only plain files")
        for name in file_names:
            present.add((root_path / name).relative_to(directory).as_posix())
    missing = sorted(set(lock.files) - present)
    if missing:
        raise ConversionError(f"The converter at {directory} lacks {missing[0]} (and {len(missing) - 1} more)")
    added = sorted(present - set(lock.files))
    if added:
        raise ConversionError(f"The converter at {directory} holds {added[0]}, which converter.lock does not list")
    for relative, expected in sorted(lock.files.items()):
        actual = sha256_of(directory / relative)
        if actual != expected:
            raise ConversionError(
                f"The converter's {relative} has SHA-256 {actual}, not the locked {expected}"
            )


# Checkpoint source (CNV-8)


def git_blob_sha1(path: Path) -> str:
    content = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def checkpoint_files(checkpoint: Path) -> dict[str, str]:
    """The SHA-256 of every file of the checkpoint, by relative path, leaving
    out the download records under `.cache`."""
    digests = {}
    for root, directory_names, file_names in os.walk(checkpoint, followlinks=False):
        root_path = Path(root)
        if root_path == checkpoint and ".cache" in directory_names:
            directory_names.remove(".cache")
        directory_names.sort()
        for name in sorted(file_names):
            path = root_path / name
            digests[path.relative_to(checkpoint).as_posix()] = sha256_of(path)
    return digests


def snapshot_source(checkpoint: Path) -> tuple[str | None, str | None]:
    """The repository and commit a Hugging Face cache path names:
    `models--<org>--<name>/snapshots/<commit>`."""
    path = checkpoint.absolute()
    if path.parent.name != "snapshots" or COMMIT_PATTERN.fullmatch(path.name) is None:
        return None, None
    repository_match = CACHE_REPOSITORY_PATTERN.fullmatch(path.parent.parent.name)
    repository = None if repository_match is None else f"{repository_match[1]}/{repository_match[2]}"
    return repository, path.name


def download_metadata_commit(checkpoint: Path, files: dict[str, str]) -> str | None:
    """The commit a `local_dir` download recorded for its files. Every file
    must have a record, all records must name one commit, and each file must
    still match the etag recorded for it: the SHA-256 for files stored with
    LFS, the git blob hash for the rest."""
    metadata_directory = checkpoint / DOWNLOAD_METADATA_DIRECTORY
    if not metadata_directory.is_dir():
        return None
    commits = set()
    recorded = set()
    for metadata_path in sorted(metadata_directory.rglob(f"*{DOWNLOAD_METADATA_SUFFIX}")):
        relative = metadata_path.relative_to(metadata_directory).as_posix()[: -len(DOWNLOAD_METADATA_SUFFIX)]
        lines = metadata_path.read_text(encoding="utf-8").splitlines()
        if len(lines) < 2 or COMMIT_PATTERN.fullmatch(lines[0]) is None:
            raise ConversionError(f"{metadata_path} does not hold a commit and an etag")
        if relative not in files:
            raise ConversionError(f"{metadata_path} records {relative}, which the checkpoint does not hold")
        commit, etag = lines[0], lines[1]
        file_path = checkpoint / relative
        if SHA256_PATTERN.fullmatch(etag):
            actual = files[relative]
        elif COMMIT_PATTERN.fullmatch(etag):
            actual = git_blob_sha1(file_path)
        else:
            raise ConversionError(f"{metadata_path} records the etag {etag!r}, neither a SHA-256 nor a git hash")
        if actual != etag:
            raise ConversionError(f"{relative} no longer matches its download record ({actual}, recorded {etag})")
        commits.add(commit)
        recorded.add(relative)
    unrecorded = sorted(set(files) - recorded)
    if unrecorded:
        raise ConversionError(
            f"{unrecorded[0]} (and {len(unrecorded) - 1} more) has no download record in {metadata_directory}, "
            "so the checkpoint's commit cannot be stated for it"
        )
    if len(commits) > 1:
        raise ConversionError(f"The download records of {checkpoint} name several commits: {sorted(commits)}")
    return commits.pop() if commits else None


def checkpoint_source(checkpoint: Path, repository: str | None) -> dict:
    files = checkpoint_files(checkpoint)
    snapshot_repository, snapshot_commit = snapshot_source(checkpoint)
    metadata_commit = download_metadata_commit(checkpoint, files)
    if snapshot_commit is not None and metadata_commit is not None and snapshot_commit != metadata_commit:
        raise ConversionError(
            f"{checkpoint} is snapshot {snapshot_commit} but its download records name {metadata_commit}"
        )
    if repository is not None and snapshot_repository is not None and repository != snapshot_repository:
        raise ConversionError(f"--repository {repository} differs from the cache path's {snapshot_repository}")
    if snapshot_commit is not None:
        commit, commit_source = snapshot_commit, "snapshot path"
    elif metadata_commit is not None:
        commit, commit_source = metadata_commit, "download metadata"
    else:
        commit, commit_source = None, None
    return {
        "directory": str(checkpoint.resolve()),
        "repository": repository if repository is not None else snapshot_repository,
        "repository_source": "--repository" if repository is not None else ("snapshot path" if snapshot_repository else None),
        "commit": commit,
        "commit_source": commit_source,
        "files": files,
    }


# The pinned converter loads some tokenizers with `trust_remote_code=True`,
# which would run Python shipped in the checkpoint on the build machine; a
# checkpoint that ships code or names custom classes is refused instead
# (specs/0027, CNV-15).
CHECKPOINT_CODE_KEY = "auto_map"
CHECKPOINT_CODE_CONFIGS = ("config.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json")


def require_checkpoint(checkpoint: Path) -> None:
    if not (checkpoint / CHECKPOINT_CONFIG).is_file():
        raise ConversionError(f"The checkpoint directory {checkpoint} has no {CHECKPOINT_CONFIG}")
    if not any(any(checkpoint.glob(pattern)) for pattern in CHECKPOINT_WEIGHT_PATTERNS):
        raise ConversionError(f"The checkpoint directory {checkpoint} has no safetensors or pytorch_model.bin")
    require_no_checkpoint_code(checkpoint)


def require_no_checkpoint_code(checkpoint: Path) -> None:
    for path in sorted(checkpoint.rglob("*.py")):
        if path.is_relative_to(checkpoint / DOWNLOAD_METADATA_DIRECTORY):
            continue
        raise ConversionError(
            f"The checkpoint ships Python code ({path.relative_to(checkpoint)}), which the converter "
            "could run on this machine; convert only checkpoints whose classes transformers provides"
        )
    for name in CHECKPOINT_CODE_CONFIGS:
        path = checkpoint / name
        if not path.is_file():
            continue
        content = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(content, dict) and CHECKPOINT_CODE_KEY in content:
            raise ConversionError(
                f"The checkpoint's {name} names custom classes ({CHECKPOINT_CODE_KEY}), which the converter "
                "could load as code on this machine; convert only checkpoints whose classes transformers provides"
            )


# The converter and anet-convert (CNV-2, CNV-3)


def run_converter(converter_directory: Path, checkpoint: Path, outfile: Path, outtype: str, projector: bool) -> list[str]:
    """Runs the fetched converter offline, with its own gguf-py first on the
    path (NO_LOCAL_GGUF unset) and no bytecode written into its directory,
    and returns the options it ran with besides the two paths."""
    options = ["--outtype", outtype]
    if projector:
        options.append("--mmproj")
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in ("NO_LOCAL_GGUF", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")
    }
    environment.update({"HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"})
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            str(converter_directory / CONVERTER_SCRIPT),
            str(checkpoint.absolute()),
            "--outfile",
            str(outfile.absolute()),
            *options,
        ],
        env=environment,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        message = completed.stderr.strip()[-CONVERTER_MESSAGE_CHARACTERS:]
        raise ConversionError(f"The GGUF converter failed on {checkpoint} (exit {completed.returncode}):\n{message}")
    if not outfile.is_file():
        raise ConversionError(f"The GGUF converter exited cleanly but wrote no {outfile}")
    return options


def run_anet_convert(anet_convert: Path, arguments: list[str]) -> str:
    completed = subprocess.run([str(anet_convert), *arguments], capture_output=True, text=True)
    if completed.returncode != 0:
        raise ConversionError(f"anet-convert {arguments[0]} failed: {completed.stderr.strip()}")
    return completed.stdout


def anet_convert_version(anet_convert: Path) -> str:
    if not anet_convert.is_file() or not os.access(anet_convert, os.X_OK):
        raise ConversionError(f"{anet_convert} is not an executable anet-convert")
    return run_anet_convert(anet_convert, ["--version"]).strip()


def quantize(anet_convert: Path, source: Path, destination: Path, quantization: str, threads: int | None) -> None:
    arguments = ["quantize", str(source), str(destination), "--type", quantization]
    if threads is not None:
        arguments += ["--threads", str(threads)]
    run_anet_convert(anet_convert, arguments)


def gguf_token_ids(anet_convert: Path, gguf: Path, texts: list[str], work: Path, label: str) -> list[list[int]]:
    texts_path = work / f"{label}-texts.json"
    ids_path = work / f"{label}-ids.json"
    texts_path.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    run_anet_convert(anet_convert, ["tokenize", str(gguf), str(texts_path), str(ids_path)])
    with ids_path.open(encoding="utf-8") as handle:
        sequences = json.load(handle)
    if len(sequences) != len(texts):
        raise ConversionError(f"anet-convert tokenized {len(sequences)} texts, not {len(texts)}")
    return sequences


def gguf_logits(
    anet_convert: Path, gguf: Path, sequences: list[list[int]], work: Path, label: str, threads: int | None
) -> list[np.ndarray]:
    tokens_path = work / f"{label}-tokens.json"
    logits_path = work / f"{label}-logits.bin"
    tokens_path.write_text(json.dumps(sequences), encoding="utf-8")
    arguments = ["logits", str(gguf), str(tokens_path), str(logits_path)]
    if threads is not None:
        arguments += ["--threads", str(threads)]
    run_anet_convert(anet_convert, arguments)
    with Path(f"{logits_path}.json").open(encoding="utf-8") as handle:
        header = json.load(handle)
    n_vocab = header["n_vocab"]
    expected_positions = [len(sequence) for sequence in sequences]
    if header["positions"] != expected_positions:
        raise ConversionError(f"anet-convert evaluated positions {header['positions']}, not {expected_positions}")
    values = np.fromfile(logits_path, dtype="<f4")
    if values.size != sum(expected_positions) * n_vocab:
        raise ConversionError(
            f"{logits_path} holds {values.size} values, not {sum(expected_positions)} positions of {n_vocab}"
        )
    logits_path.unlink()
    rows = values.reshape(-1, n_vocab)
    boundaries = np.cumsum(expected_positions)[:-1]
    return np.split(rows, boundaries)


# Parity (CNV-4, CNV-5)


def check_tokenizer(
    tokenizer: PreTrainedTokenizerBase, gguf: Path, anet_convert: Path, work: Path, label: str
) -> dict:
    texts = list(TOKENIZER_TEXTS)
    expected = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
    actual = gguf_token_ids(anet_convert, gguf, texts, work, label)
    for index, (expected_ids, actual_ids) in enumerate(zip(expected, actual)):
        if expected_ids == actual_ids:
            continue
        position = next(
            (
                position
                for position, (expected_id, actual_id) in enumerate(zip(expected_ids, actual_ids))
                if expected_id != actual_id
            ),
            min(len(expected_ids), len(actual_ids)),
        )
        expected_at = expected_ids[position] if position < len(expected_ids) else "the end"
        actual_at = actual_ids[position] if position < len(actual_ids) else "the end"
        raise ConversionError(
            f"The {label} GGUF tokenizes text {index} differently from the checkpoint: at position {position} "
            f"the checkpoint gives {expected_at} and the GGUF gives {actual_at}"
        )
    return {"texts": len(texts), "tokens": sum(len(ids) for ids in expected), "identical": True}


def load_reference_model(checkpoint: Path) -> PreTrainedModel:
    """The checkpoint at f32 in eval mode. A vision-language checkpoint is
    loaded whole and run on text ids alone, which exercises the language
    model the converter writes into the GGUF."""
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        model_class = AutoModelForCausalLM
    elif config.model_type in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES:
        model_class = AutoModelForImageTextToText
    else:
        raise ConversionError(
            f"transformers has no causal or image-text-to-text model for {config.model_type!r}, "
            "so the checkpoint's own logits cannot be computed"
        )
    model = model_class.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    )
    return model.eval()


def prompt_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[list[int]]:
    """The prompts as the checkpoint's tokenizer encodes them for the model,
    with its own special tokens; both sides then read the same ids."""
    return [tokenizer(prompt, add_special_tokens=True)["input_ids"] for prompt in PARITY_PROMPTS]


def reference_logits(model: PreTrainedModel, sequences: list[list[int]]) -> list[np.ndarray]:
    outputs = []
    with torch.no_grad():
        for sequence in sequences:
            logits = model(input_ids=torch.tensor([sequence], dtype=torch.long)).logits[0]
            outputs.append(logits.to(torch.float32).numpy().copy())
    return outputs


def log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def compare_logits(reference: list[np.ndarray], candidate: list[np.ndarray]) -> ParityFigures:
    """Agreement of the most likely token and KL(checkpoint ‖ GGUF) at every
    position, in float64."""
    if len(reference) != len(candidate):
        raise ConversionError(f"{len(candidate)} sequences of logits for {len(reference)} prompts")
    if not reference:
        raise ConversionError("Parity requires at least one prompt with logits")
    agreeing = 0
    divergences = []
    for index, (expected, actual) in enumerate(zip(reference, candidate)):
        if expected.ndim != 2 or expected.size == 0:
            raise ConversionError(f"Prompt {index} requires a nonempty positions-by-vocabulary matrix of logits")
        if expected.shape != actual.shape:
            raise ConversionError(
                f"Prompt {index} gives logits of shape {actual.shape} from the GGUF and {expected.shape} "
                "from the checkpoint"
            )
        if not np.all(np.isfinite(expected)):
            raise ConversionError(f"The checkpoint's logits for prompt {index} are not all finite")
        if not np.all(np.isfinite(actual)):
            raise ConversionError(f"The GGUF's logits for prompt {index} are not all finite")
        expected_log = log_softmax(expected.astype(np.float64))
        actual_log = log_softmax(actual.astype(np.float64))
        divergences.append(np.sum(np.exp(expected_log) * (expected_log - actual_log), axis=-1))
        agreeing += int(np.sum(expected.argmax(axis=-1) == actual.argmax(axis=-1)))
    every_position = np.concatenate(divergences)
    return ParityFigures(
        positions=int(every_position.size),
        agreement=agreeing / every_position.size,
        mean_kl=float(every_position.mean()),
        max_kl=float(every_position.max()),
    )


def require_parity(label: str, figures: ParityFigures, bound: ParityBound) -> None:
    if figures.positions < 1 or not all(
        np.isfinite(value) for value in (figures.agreement, figures.mean_kl, figures.max_kl)
    ):
        raise ConversionError(f"The {label} GGUF's parity requires observed positions and finite figures: {figures}")
    if figures.agreement < bound.minimum_agreement or figures.mean_kl > bound.maximum_mean_kl:
        raise ConversionError(
            f"The {label} GGUF's parity failed over {figures.positions} positions: most likely token agreement "
            f"{figures.agreement:.4f} (bound ≥ {bound.minimum_agreement}), mean KL {figures.mean_kl:.6f} "
            f"(bound ≤ {bound.maximum_mean_kl}), largest KL {figures.max_kl:.6f}"
        )


def logits_parity(
    label: str,
    gguf: Path,
    sequences: list[list[int]],
    reference: list[np.ndarray],
    bound: ParityBound,
    anet_convert: Path,
    work: Path,
    threads: int | None,
) -> dict:
    figures = compare_logits(reference, gguf_logits(anet_convert, gguf, sequences, work, label, threads))
    require_parity(label, figures, bound)
    return {**asdict(figures), "bound": asdict(bound)}


# The whole conversion (CNV-2 to CNV-5, CNV-8, CNV-9)


def python_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for distribution in sorted(distributions(), key=lambda item: item.metadata["Name"].lower()):
        versions[distribution.metadata["Name"]] = distribution.version
    return versions


def sign(signing: Signing, output: Path) -> None:
    completed = subprocess.run(
        [
            str(signing.anet_sign),
            "bundle",
            str(output),
            "--key",
            str(signing.key),
            "--role",
            signing.role,
            "--kind",
            SIGNED_KIND,
            "--version",
            str(signing.version),
            "--entry",
            MODEL_FILE,
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise ConversionError(f"anet-sign could not sign {output}: {completed.stderr.strip()}")


def check_form(
    label: str,
    gguf: Path,
    bound: ParityBound,
    tokenizer: PreTrainedTokenizerBase,
    sequences: list[list[int]],
    reference: list[np.ndarray],
    anet_convert: Path,
    work: Path,
    threads: int | None,
) -> dict:
    return {
        "form": label,
        "tokenizer": check_tokenizer(tokenizer, gguf, anet_convert, work, label),
        "logits": logits_parity(label, gguf, sequences, reference, bound, anet_convert, work, threads),
    }


def build(
    checkpoint: Path,
    output: Path,
    work: Path,
    outtype: str,
    quantization: str | None,
    projector: bool,
    anet_convert: Path,
    threads: int | None,
    repository: str | None,
    lock: ConverterLock,
    converter_directory: Path,
) -> dict:
    """Converts at f32 and proves it right against the checkpoint, then makes
    the delivered form (the f32 file itself, a second converter run at
    `outtype`, or an anet-convert quantization of the f32 file) and holds it
    to its loss bound."""
    version = anet_convert_version(anet_convert)
    source = checkpoint_source(checkpoint, repository)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    sequences = prompt_token_ids(tokenizer)
    model = load_reference_model(checkpoint)
    reference = reference_logits(model, sequences)
    del model

    def checked(label: str, gguf: Path, bound: ParityBound) -> dict:
        return check_form(label, gguf, bound, tokenizer, sequences, reference, anet_convert, work, threads)

    correct = work / f"converted-{CORRECTNESS_OUTTYPE}.gguf"
    converter_options = {
        CORRECTNESS_OUTTYPE: run_converter(converter_directory, checkpoint, correct, CORRECTNESS_OUTTYPE, projector=False)
    }
    correctness = checked(CORRECTNESS_OUTTYPE, correct, CORRECTNESS_BOUND)

    if quantization is not None:
        delivered_label = quantization
        delivered_path = work / f"quantized-{quantization}.gguf"
        quantize(anet_convert, correct, delivered_path, quantization, threads)
        delivered = checked(quantization, delivered_path, QUANTIZATION_BOUNDS[quantization])
    elif outtype == CORRECTNESS_OUTTYPE:
        delivered_label = outtype
        delivered_path = correct
        delivered = {**correctness, "same_file_as_correctness": True}
    else:
        delivered_label = outtype
        delivered_path = work / f"converted-{outtype}.gguf"
        converter_options[outtype] = run_converter(converter_directory, checkpoint, delivered_path, outtype, projector=False)
        delivered = checked(outtype, delivered_path, OUTPUT_TYPE_BOUNDS[outtype])

    projector_path = work / PROJECTOR_FILE
    projector_options = None
    if projector:
        projector_outtype = QUANTIZED_PROJECTOR_OUTTYPE if quantization is not None else outtype
        projector_options = run_converter(converter_directory, checkpoint, projector_path, projector_outtype, projector=True)

    os.replace(delivered_path, output / MODEL_FILE)
    output_files = {MODEL_FILE: sha256_of(output / MODEL_FILE)}
    delivered["file_sha256"] = output_files[MODEL_FILE]
    if projector:
        os.replace(projector_path, output / PROJECTOR_FILE)
        output_files[PROJECTOR_FILE] = sha256_of(output / PROJECTOR_FILE)

    return {
        "checkpoint": source,
        "converter": {
            "repository": lock.repository,
            "commit": lock.commit,
            "files": lock.files,
            "options": {"model": converter_options, "projector": projector_options},
        },
        "anet_convert": version,
        "versions": python_versions(),
        "output": {
            "form": delivered_label,
            "outtype": outtype,
            "quantization": quantization,
            "files": output_files,
            "projector_parity": "not checked here; anet-coverage's media checks cover the projector (specs/0026)"
            if projector
            else None,
        },
        "parity": {
            "prompts": len(sequences),
            "prompt_positions": [len(sequence) for sequence in sequences],
            "reference": "the checkpoint in PyTorch at float32, eager attention",
            "kl": "KL(checkpoint ‖ GGUF) of the next-token distributions, in float64",
            "correctness": correctness,
            "delivered": delivered,
        },
    }


def convert(
    checkpoint: Path,
    output: Path,
    outtype: str | None,
    quantization: str | None,
    projector: bool,
    anet_convert: Path,
    threads: int | None = None,
    repository: str | None = None,
    signing: Signing | None = None,
    converter_directory: Path = CONVERTER_DIRECTORY,
    lock_path: Path = LOCK_PATH,
) -> dict:
    """Writes `model.gguf`, `mmproj.gguf` when asked, and `provenance.json`
    into the new directory `output`, and signs it when asked. Any failure
    removes `output`, so nothing half-checked is left to sign. With
    `quantization`, `outtype` is omitted or f32: the quantization is made
    from the f32 file."""
    if quantization is not None:
        if quantization not in QUANTIZATION_BOUNDS:
            raise ConversionError(f"--quantize {quantization} is not one of {sorted(QUANTIZATION_BOUNDS)}")
        if outtype not in (None, CORRECTNESS_OUTTYPE):
            raise ConversionError(
                f"--quantize quantizes the {CORRECTNESS_OUTTYPE} conversion; omit --outtype or give "
                f"{CORRECTNESS_OUTTYPE}, not {outtype}"
            )
        outtype = CORRECTNESS_OUTTYPE
    elif outtype is None:
        raise ConversionError("Give --outtype, --quantize, or both")
    if outtype not in OUTPUT_TYPE_BOUNDS:
        raise ConversionError(f"--outtype {outtype} is not one of {sorted(OUTPUT_TYPE_BOUNDS)}")
    lock = load_lock(lock_path)
    verify_converter(lock, converter_directory)
    require_checkpoint(checkpoint)
    if output.exists():
        raise ConversionError(f"The output directory {output} exists; the tool writes a new one")

    output.mkdir(parents=True)
    try:
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.work-") as work:
            record = build(
                checkpoint,
                output,
                Path(work),
                outtype,
                quantization,
                projector,
                anet_convert,
                threads,
                repository,
                lock,
                converter_directory,
            )
        with (output / PROVENANCE_FILE).open("x", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        if signing is not None:
            sign(signing, output)
    except BaseException:
        shutil.rmtree(output)
        raise
    return record


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help=f"download the GGUF converter into {CONVERTER_DIRECTORY.name}")
    converting = commands.add_parser("convert", help="convert, check, record and optionally sign one checkpoint")
    converting.add_argument("checkpoint", type=Path, help="the Hugging Face checkpoint directory")
    converting.add_argument("output", type=Path, help="a new directory for model.gguf and provenance.json")
    converting.add_argument(
        "--outtype",
        choices=sorted(OUTPUT_TYPE_BOUNDS),
        help="the delivered converter form; with --quantize omit it or give f32",
    )
    converting.add_argument(
        "--quantize",
        action="append",
        choices=sorted(QUANTIZATION_BOUNDS),
        help="quantize the f32 conversion; model.gguf is then the quantized one",
    )
    converting.add_argument("--mmproj", action="store_true", help="also write the projector as mmproj.gguf")
    converting.add_argument("--anet-convert", type=Path, required=True, help="the anet-convert binary")
    converting.add_argument("--threads", type=int, help="threads for anet-convert (default: every core)")
    converting.add_argument("--repository", help="the Hugging Face repository the checkpoint came from")
    converting.add_argument("--sign", action="store_true", help="sign the output with anet-sign after every check")
    converting.add_argument("--anet-sign", type=Path)
    converting.add_argument("--key", type=Path)
    converting.add_argument("--role")
    converting.add_argument("--version", type=int)
    arguments = parser.parse_args(argv)

    if arguments.command == "fetch":
        lock = load_lock(LOCK_PATH)
        fetch(lock, CONVERTER_DIRECTORY)
        print(f"Fetched the GGUF converter at {lock.commit} into {CONVERTER_DIRECTORY}")
        return 0

    if arguments.quantize is not None and len(arguments.quantize) > 1:
        parser.error("--quantize names one type: one bundle holds one form of the model")
    signing_options = (arguments.anet_sign, arguments.key, arguments.role, arguments.version)
    if arguments.sign and any(option is None for option in signing_options):
        parser.error("--sign needs --anet-sign, --key, --role and --version")
    if not arguments.sign and any(option is not None for option in signing_options):
        parser.error("--anet-sign, --key, --role and --version are only for --sign")
    if arguments.threads is not None and arguments.threads < 1:
        parser.error("--threads must be at least 1")
    signing = (
        Signing(arguments.anet_sign, arguments.key, arguments.role, arguments.version) if arguments.sign else None
    )
    record = convert(
        arguments.checkpoint,
        arguments.output,
        arguments.outtype,
        arguments.quantize[0] if arguments.quantize else None,
        arguments.mmproj,
        arguments.anet_convert,
        threads=arguments.threads,
        repository=arguments.repository,
        signing=signing,
    )
    summary = {
        "checkpoint": record["checkpoint"]["commit"],
        "correctness": record["parity"]["correctness"],
        "delivered": record["parity"]["delivered"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except ConversionError as error:
        print(f"anet-convert-gguf: {error}", file=sys.stderr)
        sys.exit(1)
