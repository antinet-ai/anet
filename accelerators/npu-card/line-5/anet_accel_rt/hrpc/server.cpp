/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file server.cpp
 * @brief RPC Server
 **/

#include "server.hpp"

namespace anet_accel_rt
{

Expected<ClientConnectionPtr> ClientConnection::create(std::shared_ptr<Session> session, uint32_t client_id)
{
    constexpr size_t ACTION_THREAD_QUEUE_SIZE = 128;
    TRY(auto conn_params, RpcConnection::Params::create(session));
    TRY(auto shutdown_event, Event::create_shared(Event::State::not_signalled));
    TRY(auto action_thread_queue, SpscQueue<std::function<anet_accel_status()>>::create(ACTION_THREAD_QUEUE_SIZE, shutdown_event, DEFAULT_TRANSFER_TIMEOUT));
    auto ptr = make_shared_nothrow<ClientConnection>(std::move(conn_params), client_id, std::move(action_thread_queue), std::move(shutdown_event));
    CHECK_NOT_NULL(ptr, ANET_ACCEL_OUT_OF_HOST_MEMORY);
    return ptr;
}

ClientConnection::ClientConnection(RpcConnection::Params &&params, uint32_t client_id,
    SpscQueue<std::function<anet_accel_status()>> action_thread_queue, EventPtr shutdown_event)
    : RpcConnection(std::move(params)), m_client_id(client_id),
        m_action_thread_queue(std::move(action_thread_queue)), m_shutdown_event(shutdown_event)
{
    m_action_thread = std::thread([this] () {
        while (true) {
            auto action = m_action_thread_queue.dequeue(std::chrono::milliseconds(ANET_ACCEL_INFINITE));
            if (action.status() == ANET_ACCEL_SHUTDOWN_EVENT_SIGNALED) {
                break;
            }
            if (ANET_ACCEL_SUCCESS != action.status()) {
                LOGGER__ERROR("Failed to dequeue action from queue. status: {}", action.status());
                break;
            }
            (void)action.release()();
        }
    });
}

ClientConnection::~ClientConnection()
{
    auto status = shutdown_action_thread();
    if (ANET_ACCEL_SUCCESS != status) {
        LOGGER__CRITICAL("Failed to shutdown action thread, status: {}", status);
    }
}

uint32_t ClientConnection::client_id() const
{
    return m_client_id;
}

anet_accel_status ClientConnection::enqueue_action(std::function<anet_accel_status()> action)
{
    return m_action_thread_queue.enqueue(action);
}

anet_accel_status ClientConnection::shutdown_action_thread()
{
    auto status = m_shutdown_event->signal();
    if (ANET_ACCEL_SUCCESS != status) {
        LOGGER__ERROR("Failed to signal shutdown event, status = {}", status);
    }

    if (m_action_thread.joinable()) {
        m_action_thread.join();
    }

    return status;
}

void Dispatcher::register_handler(uint32_t action_id, std::function<Expected<std::shared_ptr<ActionHandler>>()> handler)
{
    m_handlers[action_id] = handler;
}

Expected<std::shared_ptr<ActionHandler>> Dispatcher::create_handler(uint32_t action_id)
{
    CHECK(m_handlers.count(action_id), ANET_ACCEL_RPC_FAILED, "Failed to find RPC action {}", static_cast<int>(action_id));
    return m_handlers[action_id]();
}

anet_accel_status Server::serve()
{
    TRY(auto server_connection, SessionListener::create_shared(m_connection_context, ANET_ACCEL_RT_SERVER_PORT));
    while (true) {
        TRY(auto client_connection, create_client_connection(server_connection));
        auto th = std::thread([this, client_connection]() { (void)serve_client(client_connection); });
        th.detach();
    }
    return ANET_ACCEL_SUCCESS;
}

void Server::set_dispatcher(Dispatcher dispatcher)
{
    m_dispatcher = dispatcher;
}

Expected<ClientConnectionPtr> Server::create_client_connection(std::shared_ptr<SessionListener> server_connection)
{
    TRY(auto session, server_connection->accept());
    TRY(auto connection, ClientConnection::create(session, ++m_client_count));
    return connection;
}

anet_accel_status Server::serve_client(ClientConnectionPtr client_connection)
{
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
    while (true) {
        // We hold the handler so that is will be freed AFTER we mark the client as waiting for close, in case of a failed request,
        // because destructing the handler may take some time (big buffers, etc.) - we want to mark as fast as possible.
        std::shared_ptr<ActionHandler> handler = nullptr;
        status = handle_client_request(client_connection, handler);
        if (ANET_ACCEL_SUCCESS != status) {
            m_client_waiting_for_close_callback(client_connection->client_id());
            break;
        }
    }
    if (ANET_ACCEL_COMMUNICATION_CLOSED != status) {
        LOGGER__ERROR("handle request failed with status: {}", status);
    }

    status = client_connection->shutdown_action_thread();
    if (ANET_ACCEL_SUCCESS != status) {
        LOGGER__ERROR("Failed to shutdown action thread, status: {}", status);
    }

    status = cleanup_client_resources(client_connection);
    if (ANET_ACCEL_SUCCESS != status) {
        LOGGER__ERROR("client cleanup failed with status: {}", status);
    }

    std::unique_lock<std::mutex> lock(*m_write_mutex);
    return client_connection->close();
}

anet_accel_status Server::handle_client_request(ClientConnectionPtr client_connection, std::shared_ptr<ActionHandler> &handler)
{
    TRY_WITH_ACCEPTABLE_STATUS(ANET_ACCEL_COMMUNICATION_CLOSED, auto request_buffer, client_connection->read_message());
    auto [request_header, request_body] = client_connection->parse_message(request_buffer);

    TRY(handler, m_dispatcher.create_handler(request_header.action_id));

    auto status = handler->parse_request(request_body, client_connection);
    if (ANET_ACCEL_COMMUNICATION_CLOSED == status) {
        LOGGER__INFO("Client communication closed, client id: {}", client_connection->client_id());
        return ANET_ACCEL_COMMUNICATION_CLOSED;
    }

    ResponseWriter response_writer(request_header, client_connection, m_write_mutex);
    if (ANET_ACCEL_SUCCESS != status) {
        // If the read buffers failed for some reason, try to write the unsuccessful status back to the client.
        return response_writer.write(status);
    }

    status = client_connection->enqueue_action([handler, response_writer, buffer = request_buffer] () mutable -> anet_accel_status {
        // Capturing buffer here to prevent it from being freed before do_action, because on some actions we deserialize the request there.
        auto status = handler->do_action(response_writer);
        if (ANET_ACCEL_SUCCESS != status) {
            // If the action failed for some reason, try to write the unsuccessful status back to the client.
            return response_writer.write(status);
        }
        return ANET_ACCEL_SUCCESS;
    });
    CHECK_SUCCESS(status);

    return ANET_ACCEL_SUCCESS;
}

} // namespace anet_accel_rt
