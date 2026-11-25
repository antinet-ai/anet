#pragma once

#include "safetyStatus.h"

#include <NvInferSafeRuntime.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

namespace anet_edge_llm::safety
{

//! Converts a TRT Safety result; every reported error is fatal.
//! errMsg is copied into bounded status storage. printError enables optional stderr diagnostics.
SafetyStatus fromTrtError(
    nvinfer2::safe::ErrorCode code, std::string_view errMsg = {}, bool printError = false) noexcept;

//! Converts a CUDA runtime result; every reported error is fatal.
//! errMsg may be empty. Error conversion and printing make no CUDA API calls.
SafetyStatus fromCudaError(cudaError_t code, std::string_view errMsg = {}, bool printError = false) noexcept;

//! Converts a CUDA driver result without calling the driver during error containment.
SafetyStatus fromCudaDriverError(CUresult code, std::string_view errMsg = {}, bool printError = false) noexcept;

} // namespace anet_edge_llm::safety
