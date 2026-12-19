# Description:
#
#   Find / build GTest. Prefers a system install if one is found,
#   otherwise downloads the pinned googletest release archive and builds GTest.
#
# Targets:
#
#   GTest::gtest
#   Gtest::mock
#
# Usage:
#
#   include(FetchGTest.cmake)
#

function(_anet_trees_find_gtest gtest_version)

  # Prefer a system-installed GTest if one is found
  find_package(GTest ${gtest_version})
  if(GTEST_FOUND)
    return()
  endif()

  message(STATUS "GTest not found, fetching googletest ${gtest_version}.")

  # prefer statically linking GTest, so test executables are relocatable
  set(BUILD_GMOCK ON CACHE BOOL "" FORCE)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/releases/download/v${gtest_version}/googletest-${gtest_version}.tar.gz
    URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
  )
  FetchContent_MakeAvailable(googletest)
endfunction()

_anet_trees_find_gtest(1.18.0)
