#!/bin/sh

if [ -z "${_ANET_RACK_LLM_INTERNAL_NUMACTL_ARGS:-}" ]; then
    echo "_ANET_RACK_LLM_INTERNAL_NUMACTL_ARGS is not set" >&2
    exit 1
fi

if [ -z "${_ANET_RACK_LLM_INTERNAL_NUMACTL_PYTHON_EXECUTABLE:-}" ]; then
    echo "_ANET_RACK_LLM_INTERNAL_NUMACTL_PYTHON_EXECUTABLE is not set" >&2
    exit 1
fi

if ! command -v numactl >/dev/null 2>&1; then
    echo "numactl is not available on PATH" >&2
    exit 1
fi

case "${_ANET_RACK_LLM_INTERNAL_NUMACTL_ARGS}" in
    *[![:alnum:]\ _=,./-]*)
        echo "Invalid characters in _ANET_RACK_LLM_INTERNAL_NUMACTL_ARGS" >&2
        exit 1
        ;;
esac

# shellcheck disable=SC2086  # word splitting is intentional: this expands into multiple numactl flags
exec numactl ${_ANET_RACK_LLM_INTERNAL_NUMACTL_ARGS} "${_ANET_RACK_LLM_INTERNAL_NUMACTL_PYTHON_EXECUTABLE}" "$@"
