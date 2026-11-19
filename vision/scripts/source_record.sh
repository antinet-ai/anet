#!/usr/bin/env bash
# Writes share/anet_vision/source.json into a vision install: the target it
# was built for, the commit it was built from and whether the tree had local
# changes (specs/0036, VRL-9). An engine release takes the install only when
# the record names the release's own commit with no changes.
#
#   source scripts/source_record.sh
#   write_source_record <install directory> <vision target> <source checkout>
#
# A copy without Git metadata (a container build) names its source with
# ANET_VISION_SOURCE_COMMIT (40 hex digits) and ANET_VISION_SOURCE_CLEAN
# (true or false).

write_source_record() {
    local install_dir="$1" target="$2" checkout="$3" commit clean
    case "${target}" in
        bm1688 | cv186x | rk3576 | rv1126b | x86-64) ;;
        *)
            echo "ERROR: ${target} is not a vision target (bm1688, cv186x, rk3576, rv1126b, x86-64)" >&2
            return 1
            ;;
    esac
    if git -C "${checkout}" rev-parse --git-dir >/dev/null 2>&1; then
        commit="$(git -C "${checkout}" rev-parse HEAD)"
        if [ -z "$(git -C "${checkout}" status --porcelain --untracked-files=no)" ]; then
            clean=true
        else
            clean=false
        fi
    elif [ -n "${ANET_VISION_SOURCE_COMMIT:-}" ] && [ -n "${ANET_VISION_SOURCE_CLEAN:-}" ]; then
        commit="${ANET_VISION_SOURCE_COMMIT}"
        clean="${ANET_VISION_SOURCE_CLEAN}"
    else
        echo "ERROR: ${checkout} has no Git metadata; set ANET_VISION_SOURCE_COMMIT and ANET_VISION_SOURCE_CLEAN to the commit this copy is of" >&2
        return 1
    fi
    if [[ ! "${commit}" =~ ^[0-9a-f]{40}$ ]]; then
        echo "ERROR: the source commit ${commit} is not 40 lowercase hex digits" >&2
        return 1
    fi
    if [ "${clean}" != true ] && [ "${clean}" != false ]; then
        echo "ERROR: ANET_VISION_SOURCE_CLEAN must be true or false, not ${clean}" >&2
        return 1
    fi
    mkdir -p "${install_dir}/share/anet_vision"
    printf '{"target":"%s","commit":"%s","clean":%s}\n' "${target}" "${commit}" "${clean}" \
        > "${install_dir}/share/anet_vision/source.json"
}
