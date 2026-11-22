/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file server_main.cpp
 * @brief AnetAccel Server main function
 **/

#include "anet_accel_rt_server.hpp"
#include "anet_accel/anet_accel_rt.h"
#include "utils/anet_accel_rt_logger.hpp"

#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#ifdef __unix__
#include <spdlog/sinks/syslog_sink.h>
#endif

#ifdef ANET_ACCEL_GENAI_SERVER
#include "llm/llm_server.hpp"
#include "vlm/vlm_server.hpp"
#include "speech2text/speech2text_server.hpp"
#include "common/genai/connection_ports.hpp"
#endif // ANET_ACCEL_GENAI_SERVER

#include <iostream>

using namespace anet_accel_rt;

#define LOGGER_PATTERN ("[%Y-%m-%d %X.%e] [%P] [%t] [%n] [%^%l%$] [%s:%#] [%!] %v")

static void init_logger(const std::string &name)
{
    auto console_sink = anet_accel_rt::make_shared_nothrow<spdlog::sinks::stderr_color_sink_mt>();
    if (nullptr == console_sink) {
        std::cerr << "Failed to create console sink for anet_accel_rt server log!" << std::endl;
        return;
    }
    console_sink->set_level(spdlog::level::info);
    console_sink->set_pattern(LOGGER_PATTERN);

    std::vector<std::shared_ptr<spdlog::sinks::sink>> sink_vector = { console_sink };
#ifdef __unix__
    auto syslog_sink = anet_accel_rt::make_shared_nothrow<spdlog::sinks::syslog_sink_mt>(name, 0, LOG_USER, true);
    if (nullptr == syslog_sink) {
        std::cerr << "Failed to create syslog sink for anet_accel_rt server log!" << std::endl;
        return;
    }
    auto syslog_level_env_var = get_env_variable(ANET_ACCEL_RT_SYSLOG_LOGGER_LEVEL_ENV_VAR);
    if (syslog_level_env_var) {
        auto syslog_level = AnetAccelRTLogger::get_console_logger_level_from_string(syslog_level_env_var.value());
        if (syslog_level) {
            syslog_sink->set_level(syslog_level.value());
        }
    } else {
        syslog_sink->set_level(spdlog::level::info);
    }
    syslog_sink->set_pattern(ANET_ACCEL_RT_SYSLOG_LOGGER_PATTERN);
    sink_vector.push_back(syslog_sink);
#endif
    auto logger = anet_accel_rt::make_shared_nothrow<spdlog::logger>(name, sink_vector.begin(), sink_vector.end());
    if (nullptr == logger) {
        std::cerr << "Failed to create logger for anet_accel_rt server!" << std::endl;
        return;
    }

    // Setting loggr level to min active level, as traces will only show if the sink level is set to their level
    logger->set_level(static_cast<spdlog::level::level_enum>(SPDLOG_ACTIVE_LEVEL));
    spdlog::set_default_logger(logger);
}

int main(int argc, char* argv[])
{
    init_logger("AnetAccelRT-Server");

    if (2 != argc) {
        LOGGER__ERROR("Usage: {} <pcie/usb/<ip_address>>", argv[0]);
        return 1;
    }

    // Create classic AnetAccelRT-server
    const std::string device_id = argv[1];
    TRY(auto server, AnetAccelRTServer::create_unique(device_id));
    TRY(auto dispatcher, server->create_dispatcher());
    server->set_dispatcher(dispatcher);
    auto anet_accel_rt_server_th = std::thread([&server]() {
        auto status = server->serve();
        if (status != ANET_ACCEL_SUCCESS) {
            LOGGER__ERROR("Error in serve, status = {}", status);
        }
    });

#ifdef ANET_ACCEL_GENAI_SERVER
    // Create GenAI server
    auto llm_thread = std::thread([device_id, &server]() {
        TRY(auto server_connection, SessionListener::create_shared(genai::DEFAULT_LLM_CONNECTION_PORT, device_id));
        while (true) {
            TRY(auto session, server_connection->accept());
            auto th = std::thread([session, &server]() {
                auto llm_server = genai::LLMServerManager::create(session, server->vdevice_manager());
                if (!llm_server) {
                    LOGGER__ERROR("Failed to create LLMServer, status = {}", llm_server.status());
                    return;
                }
                llm_server.value()->flow();
            });
            th.detach();
        }
    });
    llm_thread.detach();

    auto vlm_thread = std::thread([device_id, &server]() {
        TRY(auto server_connection, SessionListener::create_shared(genai::DEFAULT_VLM_CONNECTION_PORT, device_id));
        while (true) {
            TRY(auto session, server_connection->accept());
            auto th = std::thread([session, &server]() {
                auto vlm_server = genai::VLMServerManager::create(session, server->vdevice_manager());
                if (!vlm_server) {
                    LOGGER__ERROR("Failed to create VLMServer, status = {}", vlm_server.status());
                    return;
                }
                vlm_server.value()->flow();
            });
            th.detach();
        }
    });
    vlm_thread.detach();

    auto speech2text_thread = std::thread([device_id, &server]() {
        TRY(auto server_connection, SessionListener::create_shared(genai::DEFAULT_SPEECH2TEXT_CONNECTION_PORT, device_id));
        while (true) {
            TRY(auto session, server_connection->accept());
            auto th = std::thread([session, &server]() {
                auto speech2text_server = genai::Speech2TextServerManager::create(session, server->vdevice_manager());
                if (!speech2text_server) {
                    LOGGER__ERROR("Failed to create Speech2TextServer, status = {}", speech2text_server.status());
                    return;
                }
                speech2text_server.value()->flow();
            });
            th.detach();
        }
    });
    speech2text_thread.detach();

#endif // ANET_ACCEL_GENAI_SERVER

    anet_accel_rt_server_th.join();
    return 0;
}
