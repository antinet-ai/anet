# Where the codec projects read their source archives (specs/0107 NAB-7). An offline build names
# the folder of verified archives that engine/npu-lm/scripts/fetch-externals keeps, each named
# `<lock name>-<sha256>.tar`; each project then reads its archive there, still checked against its
# SHA-256, instead of being downloaded.
include_guard(GLOBAL)

set(ANET_NPU_LM_ARCHIVE_DIR "" CACHE PATH
    "The folder of verified source archives for an offline build; empty downloads from the source URLs")

function(anet_npu_lm_archive_url out_var lock_name sha256 source_urls)
    if(ANET_NPU_LM_ARCHIVE_DIR)
        set(_archive "${ANET_NPU_LM_ARCHIVE_DIR}/${lock_name}-${sha256}.tar")
        if(NOT EXISTS "${_archive}")
            message(FATAL_ERROR "ANET_NPU_LM_ARCHIVE_DIR holds no ${lock_name}-${sha256}.tar")
        endif()
        set(${out_var} "${_archive}" PARENT_SCOPE)
    else()
        set(${out_var} "${source_urls}" PARENT_SCOPE)
    endif()
endfunction()
