#!/usr/bin/env bash
set -e
set -u
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
cd "${ROOT_DIR}"

USE_DOCKER=0
BASE_REF=""
PASSTHROUGH_ARGS=()

for arg in "$@"; do
  case "${arg}" in
    --docker)
      USE_DOCKER=1
      ;;
    *)
      if [ -z "${BASE_REF}" ]; then
        BASE_REF="${arg}"
      else
        PASSTHROUGH_ARGS+=("${arg}")
      fi
      ;;
  esac
done

# If --docker was requested and we are not already inside a container,
# delegate execution to run_in_docker.sh
if [[ ${USE_DOCKER} -eq 1 ]]; then
  if [[ -f /.dockerenv ]]; then
    # Already running inside Docker; do not recurse.
    :
  else
    CACHE_DIR="${HOME}/.cache/anet_micro_runtime_docker_bazel"
    mkdir -p "${CACHE_DIR}"
    export DOCKER_RUN_OPTS="${DOCKER_RUN_OPTS:-} -v ${CACHE_DIR}:/tmp/.cache"
    exec "${SCRIPT_DIR}/run_in_docker.sh" "${BASH_SOURCE[0]}" ${BASE_REF:+"${BASE_REF}"} "${PASSTHROUGH_ARGS[@]}"
  fi
fi

if ! command -v clang-tidy > /dev/null 2>&1; then
  echo "Error: clang-tidy command not found." >&2
  if [[ ! -f /.dockerenv && -z "${GITHUB_ACTIONS:-}" ]]; then
    echo "Tip: Run with --docker to use the CI container:" >&2
    echo "  ${BASH_SOURCE[0]} --docker" >&2
  fi
  exit 1
fi

if [ -z "${BASE_REF}" ]; then
  if git rev-parse --verify upstream/main >/dev/null 2>&1; then
    BASE_REF="upstream/main"
  elif git rev-parse --verify origin/main >/dev/null 2>&1; then
    BASE_REF="origin/main"
  elif [ -n "${GITHUB_ACTIONS:-}" ]; then
    echo "Fetching origin main for differential check..."
    git fetch origin main --depth=100 2>/dev/null || true
    if git rev-parse --verify origin/main >/dev/null 2>&1; then
      BASE_REF="origin/main"
    elif git rev-parse --verify HEAD~1 >/dev/null 2>&1; then
      BASE_REF="HEAD~1"
    else
      BASE_REF="HEAD"
    fi
  elif git rev-parse --verify HEAD~1 >/dev/null 2>&1; then
    BASE_REF="HEAD~1"
  else
    BASE_REF="HEAD"
  fi
fi

MERGE_BASE=$(git merge-base "${BASE_REF}" HEAD 2>/dev/null || echo "${BASE_REF}")

if [ "${MERGE_BASE}" = "$(git rev-parse HEAD 2>/dev/null)" ] && [ -z "$(git status --porcelain)" ]; then
  echo "HEAD is at ${BASE_REF} with clean working directory. No changes to check."
  exit 0
fi

# Generate compilation database if not present, invalid, or external symlink broken
REGEN_DB=0
if [ ! -f "compile_commands.json" ]; then
  REGEN_DB=1
elif ! grep -q "\"directory\": \"${ROOT_DIR}\"" compile_commands.json 2>/dev/null; then
  echo "compile_commands.json was generated for a different directory. Regenerating..."
  REGEN_DB=1
elif [ ! -e "external" ]; then
  echo "external symlink is missing or broken. Regenerating..."
  REGEN_DB=1
fi

if [ "${REGEN_DB}" -eq 1 ]; then
  echo "Generating compilation database..."
  python3 "${SCRIPT_DIR}/generate_compile_commands.py"
fi

echo "Running clang-tidy diff against ${BASE_REF} (merge-base: ${MERGE_BASE})..."
git diff -U0 --diff-filter=d "${MERGE_BASE}" -- \
    anet_runtime/micro signal \
    ':(exclude)*.inc' \
    ':(exclude)*_generated.h' \
    ':(exclude)*/downloads/*' \
    ':(exclude)*_model_data.h' \
    ':(exclude)*_test_data.h' \
    ':(exclude)signal/lite/register/*' \
    ':(exclude)anet_runtime/micro/arc_custom/*' \
    ':(exclude)anet_runtime/micro/arc_emsdp/*' \
    ':(exclude)anet_runtime/micro/ceva/*' \
    ':(exclude)anet_runtime/micro/chre/*' \
    ':(exclude)anet_runtime/micro/cortex_m_corstone_300/*' \
    ':(exclude)anet_runtime/micro/cortex_m_generic/*' \
    ':(exclude)anet_runtime/micro/hexagon/*' \
    ':(exclude)anet_runtime/micro/riscv32_generic/*' \
    ':(exclude)anet_runtime/micro/python/*' \
    ':(exclude)anet_runtime/micro/tools/toolchains/*' \
    ':(exclude)anet_runtime/micro/tools/anet_runtime_flatbuffer_align_wrapper.cc' \
    ':(exclude)anet_runtime/micro/tools/anet_runtime_size/*' \
    ':(exclude)anet_runtime/micro/examples/*' \
    ':(exclude)anet_runtime/micro/integration_tests/*' \
    ':(exclude)anet_runtime/micro/benchmarks/*' \
    ':(exclude)anet_runtime/micro/kernels/arc_mli/*' \
    ':(exclude)anet_runtime/micro/kernels/ceva/*' \
    ':(exclude)anet_runtime/micro/kernels/cmsis_nn/*' \
    ':(exclude)anet_runtime/micro/kernels/ethos_u/*' \
    ':(exclude)anet_runtime/micro/kernels/ethosu.*' \
    ':(exclude)anet_runtime/micro/kernels/hexagon/*' \
    ':(exclude)anet_runtime/micro/kernels/xtensa/*' \
    ':(exclude)anet_runtime/micro/kernels/internal/*' \
    ':(exclude)anet_runtime/micro/c/*' \
    ':(exclude)anet_runtime/micro/micro_common.*' \
    ':(exclude)anet_runtime/micro/builtin_op_data.h' | \
  clang-tidy-diff.py -p1 -path . -iregex '.*\.(cpp|cc|c\+\+|cxx|c|h|hpp)$'
