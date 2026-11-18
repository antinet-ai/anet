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

SCRIPT_NAME="$(basename "$0")"
if [[ -z "${QEMU_ARCH:-}" || -z "${QEMU_CPU:-}" ]]; then
  case "${SCRIPT_NAME}" in
    *m0*)
      : "${QEMU_ARCH:=arm}"
      : "${QEMU_CPU:=cortex-m0}"
      ;;
    *m4*)
      : "${QEMU_ARCH:=arm}"
      : "${QEMU_CPU:=cortex-m4}"
      ;;
    *m55*)
      : "${QEMU_ARCH:=arm}"
      : "${QEMU_CPU:=cortex-m55}"
      ;;
    *)
      echo "ERROR: Cannot infer QEMU architecture/CPU from runner '${SCRIPT_NAME}'. Set QEMU_ARCH and QEMU_CPU." >&2
      exit 2
      ;;
  esac
fi

if [[ -z "${QEMU_BIN:-}" ]]; then
  RUNFILES_ROOT=""
  for root in "${TEST_SRCDIR:-}" "${RUNFILES_DIR:-}" "$0.runfiles"; do
    if [[ -n "${root}" && -d "${root}/google3" ]]; then
      RUNFILES_ROOT="${root}/google3"
      break
    fi
  done

  if [[ -n "${RUNFILES_ROOT}" && -x "${RUNFILES_ROOT}/third_party/qemu/qemu-${QEMU_ARCH}-for-host" ]]; then
    QEMU_BIN="${RUNFILES_ROOT}/third_party/qemu/qemu-${QEMU_ARCH}-for-host"
  elif [[ -n "${RUNFILES_ROOT}" && -x "${RUNFILES_ROOT}/third_party/anet_runtime_micro/anet_runtime/micro/tools/toolchains/qemu-${QEMU_ARCH}-for-host" ]]; then
    QEMU_BIN="${RUNFILES_ROOT}/third_party/anet_runtime_micro/anet_runtime/micro/tools/toolchains/qemu-${QEMU_ARCH}-for-host"
  elif command -v "qemu-${QEMU_ARCH}" >/dev/null 2>&1; then
    QEMU_BIN="$(command -v "qemu-${QEMU_ARCH}")"
  else
    echo "ERROR: qemu-${QEMU_ARCH} not found in runfiles or PATH." >&2
    exit 2
  fi
fi

exec "${QEMU_BIN}" -cpu "${QEMU_CPU}" "$@"
