/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file speech2text.cpp
 * @brief AnetAccelRT GenAI Speech2Text implementation of client side.
 **/

#include "common/utils.hpp"
#include "speech2text_internal.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "common/filesystem.hpp"
#include "common/genai/connection_ports.hpp"
#include "common/genai/serializer/serializer.hpp"
#include "genai/genai_common.hpp"
#include <filesystem>
#include <future>

namespace anet_accel_rt
{
namespace genai
{

Speech2TextParams::Speech2TextParams(std::string_view hef_path) :
    m_hef_path(hef_path)
{}

anet_accel_status Speech2TextParams::set_model(std::string_view hef_path)
{
    m_hef_path = hef_path;

    CHECK(std::filesystem::exists(hef_path), ANET_ACCEL_OPEN_FILE_FAILURE,"Hef file '{}' does not exist", hef_path);

    return ANET_ACCEL_SUCCESS;
}

anet_accel_status Speech2TextParams::set_model_buffer(const MemoryView &hef_buffer)
{
    CHECK(!hef_buffer.empty(), ANET_ACCEL_INVALID_ARGUMENT, "The model buffer is empty.");
    m_hef_path.clear();
    m_hef_buffer = hef_buffer;
    return ANET_ACCEL_SUCCESS;
}

const MemoryView& Speech2TextParams::hef_buffer() const
{
    return m_hef_buffer;
}

std::string_view Speech2TextParams::hef() const
{
    return m_hef_path;
}

Speech2TextGeneratorParams::Speech2TextGeneratorParams(Speech2TextTask task, std::string_view language, float32_t repetition_penalty) :
    m_task(task), m_language(language), m_repetition_penalty(repetition_penalty)
{}

anet_accel_status Speech2TextGeneratorParams::set_task(Speech2TextTask task)
{
    m_task = task;
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status Speech2TextGeneratorParams::set_language(std::string_view language)
{
    m_language = language;
    return ANET_ACCEL_SUCCESS;
}

anet_accel_status Speech2TextGeneratorParams::set_repetition_penalty(float32_t repetition_penalty)
{
    m_repetition_penalty = repetition_penalty;
    return ANET_ACCEL_SUCCESS;
}

Speech2TextTask Speech2TextGeneratorParams::task() const
{
    return m_task;
}

std::string_view Speech2TextGeneratorParams::language() const
{
    return m_language;
}

float32_t Speech2TextGeneratorParams::repetition_penalty() const
{
    return m_repetition_penalty;
}

Speech2Text::Speech2Text(std::unique_ptr<Impl> pimpl) :
    m_pimpl(std::move(pimpl))
{}

Expected<Speech2Text> Speech2Text::create(std::shared_ptr<anet_accel_rt::VDevice> vdevice, const Speech2TextParams &speech2text_params)
{
    TRY(auto pimpl, Impl::create_unique(vdevice, speech2text_params));
    return Speech2Text(std::move(pimpl));
}

Expected<Speech2TextGeneratorParams> Speech2Text::create_generator_params()
{
    return m_pimpl->create_generator_params();
}

Expected<std::string> Speech2Text::generate_all_text(MemoryView audio_buffer, const Speech2TextGeneratorParams &generator_params, std::chrono::milliseconds timeout)
{
    return m_pimpl->generate_all_text(audio_buffer, generator_params, timeout);
}

Expected<std::string> Speech2Text::generate_all_text(MemoryView audio_buffer, std::chrono::milliseconds timeout)
{
    TRY(auto generator_params, create_generator_params());
    return m_pimpl->generate_all_text(audio_buffer, generator_params, timeout);
}

Expected<std::vector<Speech2Text::SegmentInfo>> Speech2Text::generate_all_segments(MemoryView audio_buffer, const Speech2TextGeneratorParams &generator_params, std::chrono::milliseconds timeout)
{
    return m_pimpl->generate_all_segments(audio_buffer, generator_params, timeout);
}

Expected<std::vector<Speech2Text::SegmentInfo>> Speech2Text::generate_all_segments(MemoryView audio_buffer, std::chrono::milliseconds timeout)
{
    TRY(auto generator_params, create_generator_params());
    return m_pimpl->generate_all_segments(audio_buffer, generator_params, timeout);
}

Expected<std::vector<int>> Speech2Text::tokenize(const std::string &text)
{
    return m_pimpl->tokenize(text);
}

Speech2Text::Impl::Impl(std::shared_ptr<SessionWrapper> session, const Speech2TextParams &speech2text_params, Speech2TextGeneratorParams &&default_generator_params) :
    m_session(session), m_speech2text_params(speech2text_params), m_default_generator_params(std::move(default_generator_params))
{}

Speech2Text::Impl::~Impl()
{
    auto release_request = Speech2TextReleaseSerializer::serialize_request();
    DTOR_LOG_ON_FAILURE(release_request, "Failed to serialize Speech2Text release request with status {}");
    auto release_reply = m_session->execute(MemoryView(release_request.value()));
    DTOR_LOG_ON_FAILURE(release_reply, "Failed to execute Speech2Text release request with status {}");
    auto status = Speech2TextReleaseSerializer::deserialize_reply(MemoryView(*release_reply));
    DTOR_LOG_ON_FAILURE(status, "Failed to deserialize Speech2Text release reply with status {}");
}

Expected<std::unique_ptr<Speech2Text::Impl>> Speech2Text::Impl::create_unique(std::shared_ptr<anet_accel_rt::VDevice> vdevice, const Speech2TextParams &speech2text_params)
{
    // A model held in memory is sent from that memory, never read from a file (specs/0097 CST-1).
    const bool is_in_memory = !speech2text_params.hef_buffer().empty();
    CHECK(is_in_memory || !speech2text_params.hef().empty(), ANET_ACCEL_INVALID_OPERATION, "Failed to create Speech2Text. HEF was not set.");

    auto vdevice_params = vdevice->get_params();
    TRY(auto session_wrapper, GenAICommon::create_session_wrapper(vdevice, DEFAULT_SPEECH2TEXT_CONNECTION_PORT));

    TRY(auto create_speech2text_request, Speech2TextCreateSerializer::serialize_request(vdevice_params));
    std::vector<MemoryView> write_buffers = { MemoryView(create_speech2text_request) };
    const auto model_bytes = [&]() -> Expected<Buffer> {
        if (is_in_memory) {
            const auto &hef_buffer = speech2text_params.hef_buffer();
            return Buffer::create(hef_buffer.data(), hef_buffer.size(), BufferStorageParams::create_dma());
        }
        return read_binary_file(std::string(speech2text_params.hef()), BufferStorageParams::create_dma());
    };
    TRY(auto hef_data, model_bytes());
    write_buffers.push_back(MemoryView(hef_data));
    TRY(auto create_speech2text_reply, session_wrapper->execute(write_buffers));
    TRY(auto default_generator_params, Speech2TextCreateSerializer::deserialize_reply(MemoryView(*create_speech2text_reply)));

    auto speech2text_ptr = make_unique_nothrow<Impl>(session_wrapper, speech2text_params, std::move(default_generator_params));
    CHECK_NOT_NULL_AS_EXPECTED(speech2text_ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);
    return speech2text_ptr;
}

Expected<Speech2TextGeneratorParams> Speech2Text::Impl::create_generator_params()
{
    Speech2TextGeneratorParams generator_params = m_default_generator_params;
    return generator_params;
}

Expected<std::string> Speech2Text::Impl::generate_all_text(MemoryView audio_buffer, const Speech2TextGeneratorParams &generator_params, std::chrono::milliseconds timeout)
{
    TRY(auto segments, generate_all_segments(audio_buffer, generator_params, timeout));

    size_t total_text_size = 0;
    for (const auto &segment : segments) {
        total_text_size += segment.text.size();
    }

    std::string all_text;
    all_text.reserve(total_text_size);
    for (const auto &segment : segments) {
        all_text += segment.text;
    }
    return all_text;
}

Expected<std::vector<Speech2Text::SegmentInfo>> Speech2Text::Impl::generate_all_segments(MemoryView audio_buffer, const Speech2TextGeneratorParams &generator_params, std::chrono::milliseconds timeout)
{
    return generate_impl(audio_buffer, generator_params, timeout);
}

Expected<std::vector<Speech2Text::SegmentInfo>> Speech2Text::Impl::generate_impl(MemoryView audio_buffer,
    const Speech2TextGeneratorParams &generator_params, std::chrono::milliseconds timeout)
{
    CHECK(generator_params.repetition_penalty() > 0.0f, ANET_ACCEL_INVALID_ARGUMENT, "Repetition penalty must be greater than 0. Got {}", generator_params.repetition_penalty());

    TRY(auto generate_request, Speech2TextGenerateSerializer::serialize_request(generator_params));
    std::vector<MemoryView> write_buffers = { MemoryView(generate_request) };
    write_buffers.push_back(audio_buffer);

    // Run server communication in a background thread
    BufferPtr generate_reply;
    auto generate_future = std::async(std::launch::async, [this, &write_buffers, &generate_reply]() {
        auto reply = m_session->execute(write_buffers);
        if (!reply) {
            return reply.status();
        }
        else {
            generate_reply = reply.value();
            return ANET_ACCEL_SUCCESS;
        }
    });

    // Wait with timeout
    auto wait_status = generate_future.wait_for(timeout);
    CHECK(wait_status == std::future_status::ready, ANET_ACCEL_TIMEOUT,
        "Speech2Text generation timed out after {} milliseconds. Server is still processing", timeout.count());

    auto status = generate_future.get();
    CHECK_SUCCESS(status, "Failed to generate Speech2Text");
    CHECK_NOT_NULL_AS_EXPECTED(generate_reply, ANET_ACCEL_INTERNAL_FAILURE);
    TRY(auto segments, Speech2TextGenerateSerializer::deserialize_reply(MemoryView(*generate_reply)));

    return segments;
}

Expected<std::vector<int>> Speech2Text::Impl::tokenize(const std::string &text)
{
    TRY(auto request, Speech2TextTokenizeSerializer::serialize_request(text));
    TRY(auto reply, m_session->execute(MemoryView(request)));
    TRY(auto tokens, Speech2TextTokenizeSerializer::deserialize_reply(MemoryView(*reply)));
    return tokens;
}


// https://stackoverflow.com/questions/71104545/constructor-and-destructor-in-c-when-using-the-pimpl-idiom
// All member functions shoud be implemented in the cpp module
Speech2Text::~Speech2Text() = default;
Speech2Text::Speech2Text(Speech2Text &&) = default;

} /* namespace genai */
} /* namespace anet_accel_rt */
