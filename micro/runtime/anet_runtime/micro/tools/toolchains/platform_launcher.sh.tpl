#!/usr/bin/env bash
set -euo pipefail

runfiles_dir=""
for base in \
  "${TEST_SRCDIR:-}" \
  "${RUNFILES_DIR:-}" \
  "$0.runfiles" \
  "${0%%.runfiles/*}.runfiles" \
  "${0%%/runfiles/*}/runfiles"; do
  if [[ -n "${base}" && -e "${base}/{{RUNNER_RLOCATION}}" && -e "${base}/{{GUEST_RLOCATION}}" ]]; then
    runfiles_dir="${base}"
    break
  fi
done

if [[ -z "${runfiles_dir}" ]]; then
  echo "ERROR: Could not locate runfiles for {{TARGET_NAME}}." >&2
  exit 2
fi

export RUNFILES_DIR="${runfiles_dir}"
export TEST_SRCDIR="${TEST_SRCDIR:-${runfiles_dir}}"
exec "${runfiles_dir}/{{RUNNER_RLOCATION}}" "${runfiles_dir}/{{GUEST_RLOCATION}}" "$@"
