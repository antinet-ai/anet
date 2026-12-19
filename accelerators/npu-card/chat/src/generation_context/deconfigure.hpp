/**
 * @file deconfigure.hpp
 * @brief Class for releasing AnetAccel Device when idle
 **/

#pragma once

#include <memory>

#include "generation_context/generation_context.hpp"

namespace anet_card_chat
{

class Deconfigure
{
public:
    explicit Deconfigure(const std::shared_ptr<SyncGenerationContext> &context);
    void deconfigure_loop();

private:
    std::shared_ptr<SyncGenerationContext> m_context;
};

} // namespace anet_card_chat
