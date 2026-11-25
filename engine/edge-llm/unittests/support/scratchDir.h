#pragma once

#include "platformCompat.h"
#include <gtest/gtest.h>

#include <filesystem>
#include <string>

//! An empty scratch directory for the test that is running, to be removed in TearDown.
//!
//! The name carries the process id and the test name because neither alone is enough. The temp directory is shared
//! between users and between the ctest groups, which run concurrently, so without the pid one run's `remove_all`
//! deletes the directory another run is reading, or fails outright on a directory owned by another uid. Without the
//! test name, a suite whose fixture stages files in SetUp has the same collision between its own tests when the
//! group is sharded.
inline std::filesystem::path makeScratchDir(std::string const& suite)
{
    auto const* const info = ::testing::UnitTest::GetInstance()->current_test_info();
    auto const dir = std::filesystem::temp_directory_path()
        / ("anet_edge_llm." + suite + "." + std::to_string(anet_edge_llm::test::processId()) + "."
            + (info != nullptr ? info->name() : "static"));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}
