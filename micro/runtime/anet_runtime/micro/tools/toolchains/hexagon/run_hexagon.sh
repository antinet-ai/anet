#!/usr/bin/env bash
set -euo pipefail

# Execute non-ELF targets (such as py_test or sh_test) directly on the host.
if [[ -f "${1:-}" ]]; then
  magic=""
  LC_ALL=C IFS= read -r -N 4 magic < "$1" || true
  if [[ "${magic}" != $'\x7fELF' ]]; then
    exec "$@"
  fi
fi

if [[ -z "${HEXAGON_SIM:-}" ]]; then
  for root in "${TEST_SRCDIR:-}" "${RUNFILES_DIR:-}" "$0.runfiles"; do
    if [[ -n "${root}" && -d "${root}" ]]; then
      for cand in "${root}"/*hexagon_toolchain*/bin/hexagon-sim; do
        if [[ -s "${cand}" && -x "${cand}" ]]; then
          HEXAGON_SIM="$(readlink -f "${cand}")"
          break 2
        fi
      done
    fi
  done
  if [[ -z "${HEXAGON_SIM:-}" ]] && command -v hexagon-sim >/dev/null 2>&1; then
    HEXAGON_SIM="$(command -v hexagon-sim)"
  fi
  if [[ -z "${HEXAGON_SIM:-}" || ! -x "${HEXAGON_SIM}" ]]; then
    echo "ERROR: hexagon-sim not found in runfiles or PATH." >&2
    exit 2
  fi
fi

exec "${HEXAGON_SIM}" --simulated_returnval "$@"
