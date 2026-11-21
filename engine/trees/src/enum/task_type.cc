/*!
 * Copyright (c) 2023 by Contributors
 * \file task_type.cc
 * \brief Utilities for TaskType enum
 */

#include <string>

#include <anet_trees/enum/task_type.h>
#include <anet_trees/logging.h>

namespace anet_trees {

std::string TaskTypeToString(TaskType type) {
  switch (type) {
  case TaskType::kBinaryClf:
    return "kBinaryClf";
  case TaskType::kRegressor:
    return "kRegressor";
  case TaskType::kMultiClf:
    return "kMultiClf";
  case TaskType::kLearningToRank:
    return "kLearningToRank";
  case TaskType::kIsolationForest:
    return "kIsolationForest";
  default:
    return "";
  }
}

TaskType TaskTypeFromString(std::string const& str) {
  if (str == "kBinaryClf") {
    return TaskType::kBinaryClf;
  } else if (str == "kRegressor") {
    return TaskType::kRegressor;
  } else if (str == "kMultiClf") {
    return TaskType::kMultiClf;
  } else if (str == "kLearningToRank") {
    return TaskType::kLearningToRank;
  } else if (str == "kIsolationForest") {
    return TaskType::kIsolationForest;
  } else {
    ANET_TREES_LOG(FATAL) << "Unknown task type: " << str;
    return TaskType::kBinaryClf;  // to avoid compiler warning
  }
}

}  // namespace anet_trees
