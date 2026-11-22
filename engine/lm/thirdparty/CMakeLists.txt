# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

option(BUILD_TOKENIZERS "Build Anet LM Tokenizers together with Anet LM" ON)

if(BUILD_TOKENIZERS)
    add_subdirectory(./anet_lm_tokenizers/ "${CMAKE_BINARY_DIR}/anet_lm_tokenizers/")
    # Put binaries to a single dir to mimic package structure.
    set_target_properties(anet_lm_tokenizers PROPERTIES
        # Generator expressions to disable appending a per-configuration subdirectory (Release, Debug).
        # ARCHIVE_OUTPUT is irrelevant. It's here just to keep all the artifacts in one place.
        ARCHIVE_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/anet_lm/>"
        LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/anet_lm/>"
        RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/anet_lm/>"
    )
endif()
