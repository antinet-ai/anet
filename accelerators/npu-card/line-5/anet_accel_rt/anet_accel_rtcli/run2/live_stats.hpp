/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file live_stats.hpp
 * @brief Live stats
 **/

#ifndef _ANET_ACCEL_ANET_ACCEL_RTCLI_RUN2_LIVE_STATS_HPP_
#define _ANET_ACCEL_ANET_ACCEL_RTCLI_RUN2_LIVE_STATS_HPP_

#include "common/os_utils.hpp"
#include "anet_accel/event.hpp"
#include "anet_accel/expected.hpp"

#include <nlohmann/json.hpp>
#include <stdint.h>
#include <chrono>
#include <mutex>
#include <thread>
#include <atomic>
#include <map>

class LiveStats final
{
public:
    class Track
    {
    public:
        Track() : m_started(false)
        {}

        anet_accel_status start();
        std::string get_text() const;
        std::string get_summary_text() const;
        void push_json(nlohmann::ordered_json &json);
        virtual anet_accel_rt::Expected<double> get_last_measured_fps();
        virtual void measure() = 0;

    protected:
        virtual anet_accel_status start_impl() = 0;
        virtual std::string get_text_impl() const = 0;
        virtual std::string get_summary_text_impl() const { return ""; }
        virtual void push_json_impl(nlohmann::ordered_json &json) = 0;

        bool m_started;
    };

    LiveStats(std::chrono::milliseconds interval, bool should_print);
    ~LiveStats();
    void add(std::shared_ptr<Track> track, uint8_t level); // prints tracks in consecutive order from low-to-high levels
    anet_accel_status dump_stats(const std::string &json_path, const std::string &inference_mode);
    anet_accel_status start();
    void stop();
    anet_accel_rt::Expected<std::vector<double>> get_last_measured_fps_per_network_group();

private:
    void measure_and_print();
    void measure();
    void print_measurements();
    void print_summary();

    bool m_running;
    std::chrono::milliseconds m_interval;
    bool m_should_print;
    anet_accel_rt::EventPtr m_stop_event;
    std::map<uint8_t, std::vector<std::shared_ptr<Track>>> m_tracks;
    std::thread m_thread;
    std::mutex m_mutex;
    size_t m_prev_line_count;
    anet_accel_rt::CursorAdjustment m_enable_ansi_escape_sequences;
};

#endif /* _ANET_ACCEL_ANET_ACCEL_RTCLI_RUN2_LIVE_STATS_HPP_ */
