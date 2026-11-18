cmake_minimum_required(VERSION 3.25)
project(anet_micro VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ANET_MICRO_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/micro"
    CACHE PATH "Folder filled by micro/scripts/fetch-third-party")
set(ANET_MICRO_KERNELS "reference" CACHE STRING "Kernel library: reference or cmsis_nn")
set_property(CACHE ANET_MICRO_KERNELS PROPERTY STRINGS reference cmsis_nn)
option(ANET_MICRO_BUILD_TESTS "Build the anet-micro test program" ON)
option(ANET_MICRO_FUZZ "Build the libFuzzer target (clang only)" OFF)
option(ANET_MICRO_DEVICE "Build for a device without an operating system (set by a toolchain)" OFF)

if(ANET_MICRO_DEVICE)
  enable_language(ASM)
  include("${ANET_MICRO_TARGET_SUPPORT}")
endif()

foreach(item runtime flatbuffers kissfft)
  if(NOT IS_DIRECTORY "${ANET_MICRO_THIRD_PARTY}/${item}")
    message(FATAL_ERROR
      "${ANET_MICRO_THIRD_PARTY}/${item} is missing: run micro/scripts/fetch-third-party")
  endif()
endforeach()

if(ANET_MICRO_KERNELS STREQUAL "cmsis_nn")
  if(NOT IS_DIRECTORY "${ANET_MICRO_THIRD_PARTY}/cmsis-nn")
    message(FATAL_ERROR "cmsis-nn is missing: run micro/scripts/fetch-third-party")
  endif()
  add_subdirectory("${ANET_MICRO_THIRD_PARTY}/cmsis-nn" cmsis-nn EXCLUDE_FROM_ALL SYSTEM)
  set(TFLM_OPTIMIZED_KERNELS "cmsis_nn" CACHE STRING "" FORCE)
elseif(NOT ANET_MICRO_KERNELS STREQUAL "reference")
  message(FATAL_ERROR "ANET_MICRO_KERNELS must be reference or cmsis_nn")
endif()

set(TFLM_FLATBUFFERS_DIR "${ANET_MICRO_THIRD_PARTY}/flatbuffers" CACHE PATH "" FORCE)
set(TFLM_KISSFFT_DIR "${ANET_MICRO_THIRD_PARTY}/kissfft" CACHE PATH "" FORCE)
set(TFLM_ENABLE_SIGNAL ON CACHE BOOL "" FORCE)
set(TFLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TFLM_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${ANET_MICRO_THIRD_PARTY}/runtime" runtime EXCLUDE_FROM_ALL SYSTEM)

set(ANET_MICRO_WARNINGS -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion -Werror)

add_library(anet_micro STATIC
  src/anet_micro.cc
  src/model_check.cc
  src/operators.cc
  src/sha256.cc)
target_include_directories(anet_micro PUBLIC include PRIVATE src)
target_link_libraries(anet_micro PUBLIC tflm::micro tflm::signal)
target_compile_options(anet_micro PRIVATE ${ANET_MICRO_WARNINGS}
  $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions -fno-rtti>)

if(ANET_MICRO_BUILD_TESTS)
  add_subdirectory(tests)
endif()

if(ANET_MICRO_FUZZ)
  add_subdirectory(fuzz)
endif()
