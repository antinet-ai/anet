// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>

#include "anet_lm/visibility.hpp"

// Returns an absolute path. The path is this library's directory
// concatenated with anet_lm_tokenizers OS specific
// * name (.so, .dll, .dylib, lib prefix). This is part of the interface
// because it's reused in Python bindings.
// tokenizers_relative_to_anet_lm() and ScopedVar allow passing a path to
// anet_lm_tokenizers through env var removing one argument from
// Tokenizer's constructor.
ANET_LM_EXPORTS
std::filesystem::path tokenizers_relative_to_anet_lm();

namespace {
// Sets ENVIRONMENT_VARIABLE_NAME to environment_variable_value
// and unsets in destructor. Does nothing if ENVIRONMENT_VARIABLE_NAME
// was already defined.
class ScopedVar {
    bool was_already_set{false};
public:
    static constexpr char ENVIRONMENT_VARIABLE_NAME[] = "ANET_LM_TOKENIZERS_PATH_ANET_LM";
    static constexpr wchar_t ENVIRONMENT_VARIABLE_NAME_W[] = L"ANET_LM_TOKENIZERS_PATH_ANET_LM";

    explicit ScopedVar(const std::filesystem::path& environment_variable_value) {

#ifdef _WIN32
        wchar_t* value = nullptr;
        size_t len = 0;
        _wdupenv_s(&value, &len, ENVIRONMENT_VARIABLE_NAME_W);
        if (value == nullptr) {
            _wputenv_s(ENVIRONMENT_VARIABLE_NAME_W, environment_variable_value.wstring().c_str());
        } else {
            was_already_set = true;
            free(value);
        }
#else
        if (!getenv(ENVIRONMENT_VARIABLE_NAME)) {
            setenv(ENVIRONMENT_VARIABLE_NAME, environment_variable_value.string().c_str(), 1);
        } else {
            was_already_set = true;
        }
#endif
    }
    
    ~ScopedVar() {
        if (!was_already_set) {
#ifdef _WIN32
            _wputenv_s(ENVIRONMENT_VARIABLE_NAME_W, L"");
#else
            unsetenv(ENVIRONMENT_VARIABLE_NAME);
#endif
        }
    }
};
}
