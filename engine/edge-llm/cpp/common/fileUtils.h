#pragma once

#include <string>

namespace anet_edge_llm
{
namespace file_io
{

/*!
 * @brief Copy a file from source to destination
 *
 * @param srcPath Source file path
 * @param dstPath Destination file path
 * @return True on success, false on failure
 * @note This function catches std::filesystem::filesystem_error internally and returns false
 */
bool copyFile(std::string const& srcPath, std::string const& dstPath) noexcept;

} // namespace file_io
} // namespace anet_edge_llm
