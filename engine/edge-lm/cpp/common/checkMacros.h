#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#include "stringUtils.h"

namespace anet_edge_lm
{

namespace check
{

/*!
 * @brief Check condition and throw exception if false
 *
 * @param condition Condition to check
 * @param errorMsg Error message to include in exception
 * @throws std::runtime_error If condition is false
 */
inline void check(bool condition, std::string errorMsg)
{
    if (!condition)
    {
        throw std::runtime_error(errorMsg);
    }
}

/*!
 * @brief Internal helper to check CUDA runtime errors
 *
 * @param result CUDA error code
 * @param func Function name string
 * @param file Source file name
 * @param line Source line number
 * @throws std::runtime_error If CUDA error occurred
 */
inline void _checkCuda(cudaError_t result, char const* const func, [[maybe_unused]] char const* const file,
    [[maybe_unused]] int const line)
{
    if (result)
    {
        throw std::runtime_error(format::fmtstr("CUDA runtime error in %s: %s", func, cudaGetErrorString(result)));
    }
}

/*!
 * @brief Internal helper to check CUDA driver API errors
 *
 * @param result CUDA driver error code
 * @param func Function name string
 * @param file Source file name
 * @param line Source line number
 * @throws std::runtime_error If CUDA driver error occurred
 */
inline void _checkCudaDriver(
    CUresult result, char const* const func, [[maybe_unused]] char const* const file, [[maybe_unused]] int const line)
{
    if (result)
    {
        char const* errorName = nullptr;
        if (cuGetErrorName(result, &errorName) != CUDA_SUCCESS)
        {
            errorName = "CUDA driver API error happened, but we failed to get error name.";
        }
        throw std::runtime_error(format::fmtstr("CUDA driver API error in %s: %s", func, errorName));
    }
}

} // namespace check

// Stringify helpers for embedding __LINE__ as a string literal at preprocessor time.
#define ANET_EDGE_LM_STRINGIFY_IMPL(x) #x
#define ANET_EDGE_LM_STRINGIFY(x) ANET_EDGE_LM_STRINGIFY_IMPL(x)

/*!
 * @brief Lazy-message precondition check
 *
 * Throws std::runtime_error if @p cond is false. The @p msg expression is only
 * evaluated on failure, which matters when the message uses string concatenation
 * (e.g. std::to_string, ostringstream) on hot paths. The thrown message is
 * prefixed with __FILE__:__LINE__ to aid debugging.
 *
 * Usage: EDGE_LM_CHECK(ptr != nullptr, "ptr must not be null");
 *        EDGE_LM_CHECK(n > 0, "n must be positive, got " + std::to_string(n));
 */
#define EDGE_LM_CHECK(cond, msg)                                                                                          \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            throw std::runtime_error(std::string(__FILE__ ":" ANET_EDGE_LM_STRINGIFY(__LINE__) ": ") + (msg));          \
        }                                                                                                              \
    } while (0)

/*!
 * @brief Check CUDA runtime API calls
 *
 * Wraps CUDA runtime API calls and throws exception on error.
 * Usage: CUDA_CHECK(cudaMalloc(&ptr, size));
 */
#define CUDA_CHECK(stat)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        anet_edge_lm::check::_checkCuda((stat), #stat, __FILE__, __LINE__);                                             \
    } while (0)

/*!
 * @brief Check CUDA driver API calls
 *
 * Wraps CUDA driver API calls and throws exception on error.
 * Usage: CUDA_DRIVER_CHECK(cuMemAlloc(&dptr, size));
 */
#define CUDA_DRIVER_CHECK(stat)                                                                                        \
    do                                                                                                                 \
    {                                                                                                                  \
        anet_edge_lm::check::_checkCudaDriver((stat), #stat, __FILE__, __LINE__);                                       \
    } while (0)

} // namespace anet_edge_lm
