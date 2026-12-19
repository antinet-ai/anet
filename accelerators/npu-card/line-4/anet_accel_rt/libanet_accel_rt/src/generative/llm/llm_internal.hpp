/**
 * @file llm_internal.hpp
 * @brief AnetAccelRT Generative LLM (Large Language Models) internal API.
 * This API is currently in preview and may undergo further changes.
 **/

#ifndef _ANET_ACCEL_GENERATIVE_LLM_INTERNAL_HPP_
#define _ANET_ACCEL_GENERATIVE_LLM_INTERNAL_HPP_

#include "anet_accel/generative/llm/llm.hpp"

#include "anet_accel/expected.hpp"
#include "anet_accel/vdevice.hpp"
#include "anet_accel/generative/vdevice_generative.hpp"

namespace anet_accel_rt
{
namespace generative
{


class LLMGeneratorCompletion::Impl final
{
public:
    Impl(std::shared_ptr<GenerativeSession> session);

    Expected<size_t> read(char *output, size_t output_size, std::chrono::milliseconds timeout);
    Expected<std::string> read(std::chrono::milliseconds timeout);
    Status generation_status() const;

private:
    std::shared_ptr<GenerativeSession> m_session;
    std::mutex m_mutex;
    Status m_generation_status;
};


class LLMGenerator::Impl final
{
public:
    Impl(std::shared_ptr<GenerativeSession> session);

    anet_accel_status write(const std::string &prompt);
    Expected<LLMGeneratorCompletion> generate();

private:
    std::shared_ptr<GenerativeSession> m_session;
    std::vector<std::string> m_prompts;
    std::mutex m_mutex;
    bool m_should_stop_write;
};


class LLM::Impl final
{
public:

    static Expected<std::unique_ptr<Impl>> create_unique(std::shared_ptr<VDevice> vdevice, const LLMParams &llm_params);

    Expected<LLMGenerator> create_generator(const LLMGeneratorParams &params);
    Expected<LLMGeneratorParams> create_generator_params();

private:
    Impl(std::shared_ptr<GenerativeSession> session, const LLMParams &llm_params,
        const LLMGeneratorParams &default_generator_params);
    anet_accel_status validate_generator_params(const LLMGeneratorParams &params);

    std::shared_ptr<GenerativeSession> m_session;
    LLMParams m_llm_params;
    LLMGeneratorParams m_default_generator_params;
};

} /* namespace generative */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_GENERATIVE_LLM_INTERNAL_HPP_ */
