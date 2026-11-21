/*!
 * Copyright (c) 2022 by Contributors
 * \file error.h
 * \brief Exception class used throughout the AnetTrees codebase
 */
#ifndef ANET_TREES_ERROR_H_
#define ANET_TREES_ERROR_H_

#include <stdexcept>
#include <string>

namespace anet_trees {

/*!
 * \brief Exception class that will be thrown by AnetTrees
 */
struct Error : public std::runtime_error {
  explicit Error(std::string const& s) : std::runtime_error(s) {}
};

}  // namespace anet_trees

#endif  // ANET_TREES_ERROR_H_
