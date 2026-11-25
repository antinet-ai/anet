#pragma once

#if defined(_WIN32)
#define ANET_EDGE_LLM_SAFETY_PLUGIN_EXPORT __declspec(dllexport)
#else
#define ANET_EDGE_LLM_SAFETY_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif
