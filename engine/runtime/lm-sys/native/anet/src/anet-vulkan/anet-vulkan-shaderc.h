#pragma once

#include <cstddef>
#include <cstdint>

// ANET_VULKAN_SHADERC_SHARED builds Shaderc into its own shared library, so its symbols stay private when anet-vulkan is a static library.
#if defined(ANET_VK_SHADERC_SHARED)
#    if defined(_WIN32)
#        if defined(ANET_VK_SHADERC_BUILD)
#            define ANET_VK_SHADERC_API __declspec(dllexport)
#        else
#            define ANET_VK_SHADERC_API __declspec(dllimport)
#        endif
#    else
#        define ANET_VK_SHADERC_API __attribute__((visibility("default")))
#    endif
#else
#    define ANET_VK_SHADERC_API
#endif

const char * anet_vk_embedded_shader_source(const char * name, size_t * size);

// Compile a recipe with an optional epilogue. The SPIR-V or error is valid during the callback.
extern "C" ANET_VK_SHADERC_API void anet_vk_compile_shader_variant(size_t size, const char * data, bool optimize, const char * epilogue,
    size_t epilogue_size, size_t n_slots, void (*receive)(void *, const uint32_t *, size_t, const char *), void * user);
