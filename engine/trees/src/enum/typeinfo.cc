/*!
 * Copyright (c) 2017-2023 by Contributors
 * \file typeinfo.cc
 * \brief Utilities for TypeInfo enum
 */

#include <string>

#include <anet_trees/enum/typeinfo.h>
#include <anet_trees/logging.h>

namespace anet_trees {

std::string TypeInfoToString(anet_trees::TypeInfo info) {
  switch (info) {
  case anet_trees::TypeInfo::kInvalid:
    return "invalid";
  case anet_trees::TypeInfo::kUInt32:
    return "uint32";
  case anet_trees::TypeInfo::kFloat32:
    return "float32";
  case anet_trees::TypeInfo::kFloat64:
    return "float64";
  default:
    ANET_TREES_LOG(FATAL) << "Unrecognized type";
    return "";
  }
}

TypeInfo TypeInfoFromString(std::string const& str) {
  if (str == "uint32") {
    return TypeInfo::kUInt32;
  } else if (str == "float32") {
    return TypeInfo::kFloat32;
  } else if (str == "float64") {
    return TypeInfo::kFloat64;
  } else {
    ANET_TREES_LOG(FATAL) << "Unrecognized type: " << str;
    return TypeInfo::kInvalid;
  }
}

}  // namespace anet_trees
