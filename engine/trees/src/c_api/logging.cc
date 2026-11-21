/*!
 * Copyright (c) 2023 by Contributors
 * \file logging.cc
 * \brief C API for logging functions
 */

#include <anet_trees/c_api.h>
#include <anet_trees/c_api_error.h>
#include <anet_trees/logging.h>

int AnetTreesRegisterLogCallback(void (*callback)(char const*)) {
  API_BEGIN();
  auto* registry = anet_trees::LogCallbackRegistryStore::Get();
  registry->RegisterCallBackLogInfo(callback);
  API_END();
}

int AnetTreesRegisterWarningCallback(void (*callback)(char const*)) {
  API_BEGIN();
  auto* registry = anet_trees::LogCallbackRegistryStore::Get();
  registry->RegisterCallBackLogWarning(callback);
  API_END();
}
