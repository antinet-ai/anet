/**
 * @file deconfigure.cpp
 * @brief Class for releasing AnetAccel Device when idle
 **/

#include "generation_context/deconfigure.hpp"

#include <memory>

#include "generation_context/generation_context.hpp"

namespace anet_card_chat
{

Deconfigure::Deconfigure(const std::shared_ptr<SyncGenerationContext> &context) : m_context(context) {}

void Deconfigure::deconfigure_loop()
{
    auto generation_context = m_context->lock();
    auto &lock = generation_context.get_deleter().as_lock();
    while (true) {
        const auto status = generation_context->wait_expiry(lock);
        if (status != ExpiryWaitStatus::SUCCESS) {
            break;
        }
        generation_context->reset();
    }
}

} // namespace anet_card_chat
