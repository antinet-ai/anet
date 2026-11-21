/*!
 * Copyright (c) 2017-2023 by Contributors
 * \file logging.cc
 * \brief logging facility for anet_trees
 */

#include <anet_trees/logging.h>

namespace anet_trees {

void LogMessage::Log(std::string const& msg) {
  LogCallbackRegistry const* registry = LogCallbackRegistryStore::Get();
  auto callback = registry->GetCallbackLogInfo();
  callback(msg.c_str());
}

void LogMessageWarning::Log(std::string const& msg) {
  LogCallbackRegistry const* registry = LogCallbackRegistryStore::Get();
  auto callback = registry->GetCallbackLogWarning();
  callback(msg.c_str());
}

}  // namespace anet_trees
