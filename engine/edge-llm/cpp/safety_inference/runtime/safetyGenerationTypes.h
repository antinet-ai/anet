#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace anet_edge_llm::safety
{

struct Message
{
    struct MessageContent
    {
        std::string type; //!< "text" or "image"; image bytes are supplied through imageBuffers.
        std::string content;
    };
    std::string role;
    std::vector<MessageContent> contents;
};

//! Borrowed, tightly packed RGB UINT8 host pixels; storage outlives handleRequest().
struct ImageData
{
    uint8_t const* data{nullptr};
    std::size_t sizeInBytes{0};
    int32_t width{0};
    int32_t height{0};
};

//! Caller prepares input containers before handleRequest(); the runtime only reads them.
//! The initial InternVL recipe admits one request with one image and uses greedy decoding.
struct LLMGenerationRequest
{
    struct Request
    {
        std::vector<Message> messages;
        std::vector<ImageData> imageBuffers;
    };
    std::vector<Request> requests;
    int64_t maxGenerateLength{0};
};

//! Caller sizes the outer vectors to one and reserves token/text capacity before handleRequest().
//! Operational processing writes within that capacity; outputs are valid only on success.
struct LLMGenerationResponse
{
    std::vector<std::vector<int32_t>> outputIds;
    std::vector<std::string> outputTexts;
};

} // namespace anet_edge_llm::safety
