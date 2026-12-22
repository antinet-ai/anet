"""Writes a GGUF model as split parts, for the split-model checks (specs/0154).

Usage, after `convert_gguf.py fetch`:

    uv run --locked python split_gguf.py <model.gguf> <output directory> --parts 3

The parts are `<stem>-00001-of-00003.gguf` onwards, with the model's
metadata in the first part and the tensors shared out in order, as
published split models are written. With `--metadata-first` the first part
holds the metadata alone and ends where it ends, without the padding a data
section would need, the other form split models are published in.
"""

import argparse
import math
import os
import sys
from pathlib import Path

from convert_gguf import CONVERTER_DIRECTORY

SKIPPED_KEYS = ("GGUF.", "split.")


def split_model(
    model: Path, output_directory: Path, parts: int, metadata_first: bool = False
) -> list[Path]:
    if parts < 2:
        raise ValueError(f"a split model needs at least 2 parts, not {parts}")
    library = CONVERTER_DIRECTORY / "gguf-py"
    if not library.is_dir():
        raise FileNotFoundError(f"{library} is missing; run `convert_gguf.py fetch` first")
    sys.path.insert(0, str(library))
    from gguf import GGUFReader, GGUFValueType, GGUFWriter

    reader = GGUFReader(model)
    parts_with_tensors = parts - 1 if metadata_first else parts
    if len(reader.tensors) < parts_with_tensors:
        raise ValueError(
            f"{model} holds {len(reader.tensors)} tensors, fewer than {parts_with_tensors} parts"
        )
    architecture = reader.fields["general.architecture"].contents()
    output_directory.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(
        output_directory / f"{model.stem}.gguf",
        arch=architecture,
        split_max_tensors=math.ceil(len(reader.tensors) / parts_with_tensors),
        small_first_shard=metadata_first,
    )
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith(SKIPPED_KEYS):
            continue
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == GGUFValueType.ARRAY else None
        if field.name == "general.alignment":
            writer.data_alignment = field.contents()
        writer.add_key_value(field.name, field.contents(), value_type, sub_type=sub_type)
    for tensor in reader.tensors:
        writer.add_tensor(
            tensor.name,
            tensor.data,
            raw_shape=tensor.data.shape,
            raw_dtype=tensor.tensor_type,
        )
    written = writer.format_shard_names(writer.path)
    if len(written) != parts:
        raise ValueError(f"the tensors were shared into {len(written)} parts, not {parts}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    metadata_end = writer.fout[0].tell()
    writer.write_tensors_to_file()
    writer.close()
    if metadata_first:
        os.truncate(written[0], metadata_end)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--parts", type=int, required=True)
    parser.add_argument("--metadata-first", action="store_true")
    arguments = parser.parse_args()
    for path in split_model(
        arguments.model, arguments.output_directory, arguments.parts, arguments.metadata_first
    ):
        print(path)


if __name__ == "__main__":
    main()
