/*!
 * Copyright (c) 2023 by Contributors
 * \file task_type.h
 * \brief Define enum type TaskType
 */

#ifndef ANET_TREES_ENUM_TASK_TYPE_H_
#define ANET_TREES_ENUM_TASK_TYPE_H_

#include <cstdint>
#include <string>

namespace anet_trees {

/*!
 * \brief Enum type representing the task type.
 */
enum class TaskType : std::uint8_t {
  kBinaryClf = 0,
  kRegressor = 1,
  kMultiClf = 2,
  kLearningToRank = 3,
  kIsolationForest = 4
};

/*! \brief Get string representation of TaskType */
std::string TaskTypeToString(TaskType type);

/*! \brief Get TaskType from string */
TaskType TaskTypeFromString(std::string const& str);

}  // namespace anet_trees

#endif  // ANET_TREES_ENUM_TASK_TYPE_H_
