#!/usr/bin/env bash
set -euo pipefail

# Default pinned reference framework release (v2.20.0).
DEFAULT_TF_COMMIT="72fbba3d20f4616d7312b5e2b7f79daf6e82f2fa"
TF_COMMIT="${DEFAULT_TF_COMMIT}"
TF_COMMIT_EXPLICIT=0
TF_DIR=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [--commit <git-ref>] [--tf-dir <path>]

Options:
  --commit <git-ref>  reference framework commit SHA, tag, or branch to sync from
                      (default: ${DEFAULT_TF_COMMIT} / v2.20.0).
  --tf-dir <path>     Local reference framework git checkout to read files from instead
                      of downloading from GitHub.
  -h, --help          Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --commit)
      TF_COMMIT="$2"
      TF_COMMIT_EXPLICIT=1
      shift 2
      ;;
    --tf-dir)
      TF_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

DEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Each entry maps "<upstream-anet_framework-path>:<local-dest-path>".
# All files are copied verbatim without modifying #include paths.
HEADERS=(
  "anet_framework/c/c_api.h:anet_framework/c/c_api.h"
  "anet_framework/c/c_api_macros.h:anet_framework/c/c_api_macros.h"
  "anet_framework/c/experimental/stream_executor/stream_executor.h:anet_framework/c/experimental/stream_executor/stream_executor.h"
  "anet_framework/c/kernels.h:anet_framework/c/kernels.h"
  "anet_framework/c/ops.h:anet_framework/c/ops.h"
  "anet_framework/c/tf_attrtype.h:anet_framework/c/tf_attrtype.h"
  "anet_framework/c/tf_buffer.h:anet_framework/c/tf_buffer.h"
  "anet_framework/c/tf_datatype.h:anet_framework/c/tf_datatype.h"
  "anet_framework/c/tf_status.h:anet_framework/c/tf_status.h"
  "anet_framework/c/tf_tensor.h:anet_framework/c/tf_tensor.h"
  "anet_framework/c/tf_tstring.h:anet_framework/c/tf_tstring.h"
  "anet_framework/core/platform/ctstring.h:anet_framework/core/platform/ctstring.h"
  "third_party/xla/xla/tsl/c/tsl_status.h:xla/tsl/c/tsl_status.h"
  "third_party/xla/third_party/tsl/tsl/platform/ctstring.h:tsl/platform/ctstring.h"
  "third_party/xla/third_party/tsl/tsl/platform/ctstring_internal.h:tsl/platform/ctstring_internal.h"
  "third_party/xla/third_party/tsl/tsl/platform/platform.h:tsl/platform/platform.h"
)

rm -rf "${DEST_DIR}/anet_framework" "${DEST_DIR}/tsl" "${DEST_DIR}/xla"

fetch_file() {
  local src="$1"
  local dst="${DEST_DIR}/$2"
  mkdir -p "$(dirname "${dst}")"

  if [[ -n "${TF_DIR}" ]]; then
    if [[ "${TF_COMMIT_EXPLICIT}" -eq 1 ]]; then
      git -C "${TF_DIR}" show "${TF_COMMIT}:${src}" > "${dst}"
    else
      cp "${TF_DIR}/${src}" "${dst}"
    fi
  else
    local url="removed-link"
    curl -fsSL "${url}" -o "${dst}"
  fi
}

for entry in "${HEADERS[@]}"; do
  src="${entry%%:*}"
  dst="${entry#*:}"
  fetch_file "${src}" "${dst}"
done

if [[ -n "${TF_DIR}" && "${TF_COMMIT_EXPLICIT}" -eq 0 ]]; then
  RESOLVED_REF="$(git -C "${TF_DIR}" rev-parse HEAD 2>/dev/null || echo "working-tree")"
  echo "Synced ${#HEADERS[@]} reference framework C headers from ${TF_DIR} (${RESOLVED_REF})."
else
  echo "Synced ${#HEADERS[@]} reference framework C headers at ${TF_COMMIT}."
fi
