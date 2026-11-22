/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file filesystem.cpp
 * @brief Filesystem wrapper std::filesystem Windows implementation
 **/

#include "common/filesystem.hpp"

namespace anet_accel_rt
{

Expected<TempFile> TempFile::create(const std::string &, const std::string &)
{
    return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED);
}

TempFile::TempFile(const char *file_path, const char *dir_path) :
    m_file_path(file_path), m_dir_path(dir_path)
{}

TempFile::~TempFile()
{
}

std::string TempFile::path() const
{
    return m_file_path;
}

std::string TempFile::dir() const
{
    return m_dir_path;
}

Expected<LockedFile> LockedFile::create(const std::string &, const std::string &)
{
    return make_unexpected(ANET_ACCEL_NOT_IMPLEMENTED);
}

int LockedFile::get_fd() const
{
    return -1;
}

const std::string &LockedFile::path() const
{
    return m_file_path;
}

anet_accel_status LockedFile::lock()
{
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status LockedFile::try_lock_for(std::chrono::milliseconds)
{
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

anet_accel_status LockedFile::unlock()
{
    return ANET_ACCEL_NOT_IMPLEMENTED;
}

} /* namespace anet_accel_rt */
