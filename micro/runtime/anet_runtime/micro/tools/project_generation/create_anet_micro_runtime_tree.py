"""Starting point for writing scripts to integrate ANET_MICRO_RUNTIME with external IDEs.

This script can be used to output a tree containing only the sources and headers
needed to use ANET_MICRO_RUNTIME for a specific configuration (e.g. target and
optimized_kernel_implementation). This should serve as a starting
point to integrate ANET_MICRO_RUNTIME with external IDEs.

The goal is for this script to be an interface that is maintained by the ANET_MICRO_RUNTIME
team and any additional scripting needed for integration with a particular IDE
should be written external to the ANET_MICRO_RUNTIME repository and built to work on top of
the output tree generated with this script.

We will add more documentation for a desired end-to-end integration workflow as
we get further along in our prototyping. See this github issue for more details:
  removed-link
"""

import argparse
import fileinput
import os
import re
import shutil
import subprocess


def _get_dirs(file_list):
  dirs = set()
  for filepath in file_list:
    dirs.add(os.path.dirname(filepath))
  return dirs


def _get_file_list(key, makefile_options, anet_framework_root):
  params_list = [
    "make",
    "-f",
    anet_framework_root + "anet_runtime/micro/tools/make/Makefile",
    key,
  ] + makefile_options.split()
  process = subprocess.Popen(
    params_list, stdout=subprocess.PIPE, stderr=subprocess.PIPE
  )
  stdout, stderr = process.communicate()

  if process.returncode != 0:
    raise RuntimeError(
      "%s failed with \n\n %s" % (" ".join(params_list), stderr.decode())
    )

  return [bytepath.decode() for bytepath in stdout.split()]


def _third_party_src_and_dest_files(
  prefix_dir, makefile_options, anet_framework_root
):
  src_files = []
  src_files.extend(
    _get_file_list(
      "list_third_party_sources", makefile_options, anet_framework_root
    )
  )
  src_files.extend(
    _get_file_list(
      "list_third_party_headers", makefile_options, anet_framework_root
    )
  )

  # The list_third_party_* rules give path relative to the root of the git repo.
  # However, in the output tree, we would like for the third_party code to be a
  # tree under prefix_dir/third_party, with the path to the anet_micro_runtime_download
  # directory removed. The path manipulation logic that follows removes the
  # downloads directory prefix, and adds the third_party prefix to create a
  # list of destination directories for each of the third party files.
  # The only exception are third party files outside the downloads folder
  # with absolute paths.
  anet_micro_runtime_download_path = (
    anet_framework_root + "anet_runtime/micro/tools/make/downloads"
  )
  dest_files = []
  third_party_path = os.path.join(prefix_dir, "third_party")
  for f in src_files:
    if os.path.isabs(f):
      dest_files.append(os.path.normpath(third_party_path + f))
    else:
      dest_files.append(
        os.path.join(third_party_path, os.path.relpath(f, anet_micro_runtime_download_path))
      )

  return src_files, dest_files


def _anet_micro_runtime_src_and_dest_files(prefix_dir, makefile_options, anet_framework_root):
  src_files = []
  src_files.extend(
    _get_file_list("list_library_sources", makefile_options, anet_framework_root)
  )
  src_files.extend(
    _get_file_list("list_library_headers", makefile_options, anet_framework_root)
  )
  dest_files = [os.path.join(prefix_dir, src) for src in src_files]
  return src_files, dest_files


def _get_src_and_dest_files(prefix_dir, makefile_options, anet_framework_root):
  anet_micro_runtime_src_files, anet_micro_runtime_dest_files = _anet_micro_runtime_src_and_dest_files(
    prefix_dir, makefile_options, anet_framework_root
  )
  third_party_srcs, third_party_dests = _third_party_src_and_dest_files(
    prefix_dir, makefile_options, anet_framework_root
  )

  all_src_files = anet_micro_runtime_src_files + third_party_srcs
  all_dest_files = anet_micro_runtime_dest_files + third_party_dests
  return all_src_files, all_dest_files


def _copy(src_files, dest_files):
  for dirname in _get_dirs(dest_files):
    os.makedirs(dirname, exist_ok=True)

  for src, dst in zip(src_files, dest_files):
    shutil.copy(src, dst)


def _get_anet_micro_runtime_generator_path(anet_framework_root):
  return _get_file_list(
    "list_generator_dir", "ANET_FRAMEWORK_ROOT=" + anet_framework_root, anet_framework_root
  )[0]


# For examples, we are explicitly making a deicision to not have any source
# specialization based on the TARGET and OPTIMIZED_KERNEL_DIR. The thinking
# here is that any target-specific sources should not be part of the ANET_MICRO_RUNTIME
# tree. Rather, this function will return an examples directory structure for
# x86 and it will be the responsibility of the target-specific examples
# repository to provide all the additional sources (and remove the unnecessary
# sources) for the examples to run on that specific target.
def _create_examples_tree(prefix_dir, examples_list, anet_framework_root):
  files = []
  for e in examples_list:
    files.extend(
      _get_file_list(
        "list_%s_example_sources" % (e),
        "ANET_FRAMEWORK_ROOT=" + anet_framework_root,
        anet_framework_root,
      )
    )
    files.extend(
      _get_file_list(
        "list_%s_example_headers" % (e),
        "ANET_FRAMEWORK_ROOT=" + anet_framework_root,
        anet_framework_root,
      )
    )

  # The get_file_list gives path relative to the root of the git repo (where the
  # examples are in anet_runtime/micro/examples). However, in the output
  # tree, we would like for the examples to be under prefix_dir/examples.
  anet_micro_runtime_examples_path = anet_framework_root + "anet_runtime/micro/examples"
  anet_micro_runtime_downloads_path = (
    anet_framework_root + "anet_runtime/micro/tools/make/downloads"
  )
  anet_micro_runtime_generator_path = _get_anet_micro_runtime_generator_path(anet_framework_root)

  # Some non-example source and headers will be in the {files} list. They need
  # special handling or they will end up outside the {prefix_dir} tree.
  dest_file_list = []
  for f in files:
    if anet_micro_runtime_generator_path in f:
      # file is generated during the build.
      relative_path = os.path.relpath(f, anet_micro_runtime_generator_path)
      full_filename = os.path.join(prefix_dir, relative_path)
      # Allow generated example sources to be placed with their example.
      f = relative_path
    if anet_micro_runtime_examples_path in f:
      # file is in examples tree
      relative_path = os.path.relpath(f, anet_micro_runtime_examples_path)
      full_filename = os.path.join(prefix_dir, "examples", relative_path)
    elif anet_micro_runtime_downloads_path in f:
      # is third-party file
      relative_path = os.path.relpath(f, anet_micro_runtime_downloads_path)
      full_filename = os.path.join(prefix_dir, "third_party", relative_path)
    else:
      # not third-party and not examples, don't modify file name
      full_filename = os.path.join(prefix_dir, f)
    dest_file_list.append(full_filename)

  for dest_file, filepath in zip(dest_file_list, files):
    dest_dir = os.path.dirname(dest_file)
    os.makedirs(dest_dir, exist_ok=True)
    shutil.copy(filepath, dest_dir)

  # Since we are changing the directory structure for the examples, we will also
  # need to modify the paths in the code.
  anet_micro_runtime_examples_include_path = "anet_runtime/micro/examples"
  examples_gen_include_path = anet_framework_root + "anet_runtime/micro/examples"
  for filepath in dest_file_list:
    with fileinput.FileInput(filepath, inplace=True) as f:
      for line in f:
        include_match = re.match(
          r'.*#include.*"' + anet_micro_runtime_examples_include_path + r'/([^/]+)/.*"', line
        )
        examples_gen_include_match = re.match(
          r'.*#include.*"' + examples_gen_include_path + r'/([^/]+)/.*"', line
        )
        if include_match:
          # We need a trailing forward slash because what we care about is
          # replacing the include paths.
          text_to_replace = (
            os.path.join(anet_micro_runtime_examples_include_path, include_match.group(1))
            + "/"
          )
          line = line.replace(text_to_replace, "")
        elif examples_gen_include_match:
          # We need a trailing forward slash because what we care about is
          # replacing the include paths.
          text_to_replace_1 = (
            os.path.join(
              examples_gen_include_path, examples_gen_include_match.group(1)
            )
            + "/"
          )
          line = line.replace(text_to_replace_1, "")
        # end="" prevents an extra newline from getting added as part of the
        # in-place find and replace.
        print(line, end="")


def _rename_cc_to_cpp(output_dir):
  for path, _, files in os.walk(output_dir):
    for name in files:
      if name.endswith(".cc"):
        base_name_with_path = os.path.join(path, os.path.splitext(name)[0])
        os.rename(base_name_with_path + ".cc", base_name_with_path + ".cpp")


def main():
  parser = argparse.ArgumentParser(
    description="Starting script for ANET_MICRO_RUNTIME project generation"
  )
  parser.add_argument(
    "output_dir", help="Output directory for generated ANET_MICRO_RUNTIME tree"
  )
  parser.add_argument(
    "--no_copy",
    action="store_true",
    help="Do not copy files to output directory",
  )
  parser.add_argument(
    "--print_src_files",
    action="store_true",
    help="Print the src files (i.e. files in the ANET_MICRO_RUNTIME tree)",
  )
  parser.add_argument(
    "--print_dest_files",
    action="store_true",
    help="Print the dest files (i.e. files in the output tree)",
  )
  parser.add_argument(
    "--makefile_options",
    default="",
    help="Additional ANET_MICRO_RUNTIME Makefile options. For example: "
    "--makefile_options=\"TARGET=<target> "
    "OPTIMIZED_KERNEL_DIR=<optimized_kernel_dir> "
    "TARGET_ARCH=corex-m4\"",
  )
  parser.add_argument(
    "--examples",
    "-e",
    action="append",
    help="Examples to add to the output tree. For example: "
    "-e hello_world -e micro_speech",
  )
  parser.add_argument(
    "--rename_cc_to_cpp",
    action="store_true",
    help="Rename all .cc files to .cpp in the destination files location.",
  )

  args = parser.parse_args()

  makefile_options = args.makefile_options

  make_entries = makefile_options.split()
  anet_framework_root = ""
  for make_entry in make_entries:
    key_value = make_entry.split("=")
    if key_value[0] == "ANET_FRAMEWORK_ROOT":
      anet_framework_root = key_value[1]

  # TODO(b/143904317): Explicitly call make third_party_downloads. This will
  # no longer be needed once all the downloads are switched over to bash
  # scripts.
  params_list = [
    "make",
    "-f",
    anet_framework_root + "anet_runtime/micro/tools/make/Makefile",
    "third_party_downloads",
  ] + makefile_options.split()
  process = subprocess.Popen(
    params_list, stdout=subprocess.PIPE, stderr=subprocess.PIPE
  )
  _, stderr = process.communicate()
  if process.returncode != 0:
    raise RuntimeError(
      "%s failed with \n\n %s" % (" ".join(params_list), stderr.decode())
    )

  src_files, dest_files = _get_src_and_dest_files(
    args.output_dir, makefile_options, anet_framework_root
  )

  if args.print_src_files:
    print(" ".join(src_files))

  if args.print_dest_files:
    print(" ".join(dest_files))

  if args.no_copy is False:
    _copy(src_files, dest_files)

  if args.examples is not None:
    _create_examples_tree(args.output_dir, args.examples, anet_framework_root)

  if args.rename_cc_to_cpp:
    _rename_cc_to_cpp(args.output_dir)


if __name__ == "__main__":
  main()
