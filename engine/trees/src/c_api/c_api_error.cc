/*!
 * Copyright (c) 2017-2023 by Contributors
 * \file c_api_error.cc
 * \brief C error handling
 */
#include <string>

#include <anet_trees/c_api.h>
#include <anet_trees/c_api_error.h>
#include <anet_trees/thread_local.h>
#include <anet_trees/version.h>

namespace anet_trees::c_api {

struct APIErrorEntry {
  std::string last_error;
  std::string version_str;
};

using APIErrorStore = ThreadLocalStore<APIErrorEntry>;

}  // namespace anet_trees::c_api

char const* AnetTreesGetLastError() {
  return anet_trees::c_api::APIErrorStore::Get()->last_error.c_str();
}

void AnetTreesAPISetLastError(char const* msg) {
  anet_trees::c_api::APIErrorStore::Get()->last_error = msg;
}

char const* AnetTreesQueryAnetTreesVersion() {
  auto& version_str = anet_trees::c_api::APIErrorStore::Get()->version_str;
  version_str = ANET_TREES_VERSION_STR;
  return version_str.c_str();
}

char const* ANET_TREES_VERSION = "ANET_TREES_VERSION_" ANET_TREES_VERSION_STR;
