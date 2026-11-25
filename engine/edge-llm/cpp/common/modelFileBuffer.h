#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace anet_edge_llm
{

//! A model file held in memory the caller owns, such as the verified sealed copy the service hands a worker.
//! The bytes are borrowed: they must stay mapped and unchanged until the call that reads them returns.
struct ModelFileBuffer
{
    void const* data{nullptr};
    std::size_t size{0};
    //! The file's name in its bundle; log lines and errors name the file by it.
    std::string name;

    void requireContent() const
    {
        if (data == nullptr || size == 0)
        {
            throw std::invalid_argument("Model file buffer is empty: " + name);
        }
    }
};

} // namespace anet_edge_llm
