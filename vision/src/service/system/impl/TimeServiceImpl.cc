// TimeServiceImpl.cc — Implementation of TimeServiceImpl (NTP sync, timezone, config).

#include "service/system/impl/TimeServiceImpl.h"

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <utility>

#include "service/detail/ServiceRegistry.h"
#include "service/system/impl/NtpHelpers.h"
#include "util/DateTimeFormat.h"
#include "util/ErrorCode.h"
#include "util/JsonStructUtil.h"
#include "util/LimitedTypeJson.h"
#include "util/PathUtil.h"
#include "util/RefusedFeatures.h"
#include "util/TimeUtil.h"

namespace anet::vision::service {

// City 35 of the embedded table, "(UTC+00:00) Coordinated Universal Time".
static constexpr int kDefaultTimeZoneCityId = 35;

// ---------------------------------------------------------------------------
// Embedded timezone city list (previously loaded from TimeZoneCitys.json)
// ---------------------------------------------------------------------------

static constexpr const char* kTimeZoneCitysJson = R"json(
{
    "timezonelist":[
        {"name":"(UTC-12:00) International Date Line West","tz":"-12:00","areaID":1},
        {"name":"(UTC-11:00) Coordinated Universal Time-11","tz":"-11:00","areaID":2},
        {"name":"(UTC-10:00) Hawaii","tz":"-10:00","areaID":3},
        {"name":"(UTC-09:00) Anchorage","tz":"-09:00","areaID":4},
        {"name":"(UTC-08:00) Baja California","tz":"-08:00","areaID":5},
        {"name":"(UTC-08:00) Pacific Time (US and Canada)","tz":"-08:00","areaID":6},
        {"name":"(UTC-07:00) Chihuahua, La Paz, Mazatlan","tz":"-07:00","areaID":7},
        {"name":"(UTC-07:00) Arizona","tz":"-07:00","areaID":8},
        {"name":"(UTC-07:00) Mountain Time (US and Canada)","tz":"-07:00","areaID":9},
        {"name":"(UTC-06:00) Central America","tz":"-06:00","areaID":10},
        {"name":"(UTC-06:00) Central Time (US and Canada)","tz":"-06:00","areaID":11},
        {"name":"(UTC-06:00) Saskatchewan","tz":"-06:00","areaID":12},
        {"name":"(UTC-06:00) Guadalajara, Mexico City, Monterrey","tz":"-06:00","areaID":13},
        {"name":"(UTC-05:00) Bogota, Lima, Quito","tz":"-05:00","areaID":14},
        {"name":"(UTC-05:00) Indiana (East)","tz":"-05:00","areaID":15},
        {"name":"(UTC-05:00) Eastern Time (US and Canada)","tz":"-05:00","areaID":16},
        {"name":"(UTC-04:30) Caracas","tz":"-04:30","areaID":17},
        {"name":"(UTC-04:00) Atlantic Time (Canada)","tz":"-04:00","areaID":18},
        {"name":"(UTC-04:00) Asuncion","tz":"-04:00","areaID":19},
        {"name":"(UTC-04:00) Georgetown, La Paz, Manaus, San Juan","tz":"-04:00","areaID":20},
        {"name":"(UTC-04:00) Cuiaba","tz":"-04:00","areaID":21},
        {"name":"(UTC-04:00) Santiago","tz":"-04:00","areaID":22},
        {"name":"(UTC-03:30) Newfoundland","tz":"-03:30","areaID":23},
        {"name":"(UTC-03:00) Brasilia","tz":"-03:00","areaID":24},
        {"name":"(UTC-03:00) Greenland","tz":"-03:00","areaID":25},
        {"name":"(UTC-03:00) Cayenne, Fortaleza","tz":"-03:00","areaID":26},
        {"name":"(UTC-03:00) Buenos Aires","tz":"-03:00","areaID":27},
        {"name":"(UTC-03:00) Montevideo","tz":"-03:00","areaID":28},
        {"name":"(UTC-02:00) Coordinated Universal Time-02","tz":"-02:00","areaID":29},
        {"name":"(UTC-01:00) Cape Verde Islands","tz":"-01:00","areaID":30},
        {"name":"(UTC-01:00) Azores","tz":"-01:00","areaID":31},
        {"name":"(UTC+00:00) Casablanca","tz":"+00:00","areaID":32},
        {"name":"(UTC+00:00) Monrovia, Reykjavik","tz":"+00:00","areaID":33},
        {"name":"(UTC+00:00) Dublin, Edinburgh, Lisbon, London","tz":"+00:00","areaID":34},
        {"name":"(UTC+00:00) Coordinated Universal Time","tz":"+00:00","areaID":35},
        {"name":"(UTC+01:00) Amsterdam, Berlin, Bern, Rome, Stockholm, Vienna","tz":"+01:00","areaID":36},
        {"name":"(UTC+01:00) Brussels, Copenhagen, Madrid, Paris","tz":"+01:00","areaID":37},
        {"name":"(UTC+01:00) West Central Africa","tz":"+01:00","areaID":38},
        {"name":"(UTC+01:00) Belgrade, Bratislava, Budapest, Ljubljana, Prague","tz":"+01:00","areaID":39},
        {"name":"(UTC+01:00) Sarajevo, Skopje, Warsaw, Zagreb","tz":"+01:00","areaID":40},
        {"name":"(UTC+01:00) Windhoek","tz":"+01:00","areaID":41},
        {"name":"(UTC+02:00) Athens, Bucharest, Istanbul","tz":"+02:00","areaID":42},
        {"name":"(UTC+02:00) Helsinki, Kyiv, Riga, Sofia, Tallinn, Vilnius","tz":"+02:00","areaID":43},
        {"name":"(UTC+02:00) Cairo","tz":"+02:00","areaID":44},
        {"name":"(UTC+02:00) Damascus","tz":"+02:00","areaID":45},
        {"name":"(UTC+02:00) Amman","tz":"+02:00","areaID":46},
        {"name":"(UTC+02:00) Harare, Pretoria","tz":"+02:00","areaID":47},
        {"name":"(UTC+02:00) Jerusalem","tz":"+02:00","areaID":48},
        {"name":"(UTC+02:00) Beirut","tz":"+02:00","areaID":49},
        {"name":"(UTC+03:00) Baghdad","tz":"+03:00","areaID":50},
        {"name":"(UTC+03:00) Minsk","tz":"+03:00","areaID":51},
        {"name":"(UTC+03:00) Riyadh","tz":"+03:00","areaID":52},
        {"name":"(UTC+03:00) Nairobi","tz":"+03:00","areaID":53},
        {"name":"(UTC+03:30) Tehran","tz":"+03:30","areaID":54},
        {"name":"(UTC+04:00) Moscow, St. Petersburg, Volgograd","tz":"+04:00","areaID":55},
        {"name":"(UTC+04:00) Tbilisi","tz":"+04:00","areaID":56},
        {"name":"(UTC+04:00) Yerevan","tz":"+04:00","areaID":57},
        {"name":"(UTC+04:00) Abu Dhabi, Muscat","tz":"+04:00","areaID":58},
        {"name":"(UTC+04:00) Baku","tz":"+04:00","areaID":59},
        {"name":"(UTC+04:00) Port Louis","tz":"+04:00","areaID":60},
        {"name":"(UTC+04:30) Kabul","tz":"+04:30","areaID":61},
        {"name":"(UTC+05:00) Tashkent","tz":"+05:00","areaID":62},
        {"name":"(UTC+05:00) Islamabad, Karachi","tz":"+05:00","areaID":63},
        {"name":"(UTC+05:30) Sri Jayawardenepura","tz":"+05:30","areaID":64},
        {"name":"(UTC+05:30) Chennai, Kolkata, Mumbai, New Delhi","tz":"+05:30","areaID":65},
        {"name":"(UTC+05:45) Kathmandu","tz":"+05:45","areaID":66},
        {"name":"(UTC+06:00) Astana","tz":"+06:00","areaID":67},
        {"name":"(UTC+06:00) Dhaka","tz":"+06:00","areaID":68},
        {"name":"(UTC+06:00) Yekaterinburg","tz":"+06:00","areaID":69},
        {"name":"(UTC+06:30) Yangon","tz":"+06:30","areaID":70},
        {"name":"(UTC+07:00) Bangkok, Hanoi, Jakarta","tz":"+07:00","areaID":71},
        {"name":"(UTC+07:00) Novosibirsk","tz":"+07:00","areaID":72},
        {"name":"(UTC+08:00) Krasnoyarsk","tz":"+08:00","areaID":73},
        {"name":"(UTC+08:00) Ulaanbaatar","tz":"+08:00","areaID":74},
        {"name":"(UTC+08:00) Beijing, Chongqing, Hong Kong, Urumqi","tz":"+08:00","areaID":75},
        {"name":"(UTC+08:00) Perth","tz":"+08:00","areaID":76},
        {"name":"(UTC+08:00) Kuala Lumpur, Singapore","tz":"+08:00","areaID":77},
        {"name":"(UTC+08:00) Taipei","tz":"+08:00","areaID":78},
        {"name":"(UTC+09:00) Irkutsk","tz":"+09:00","areaID":79},
        {"name":"(UTC+09:00) Seoul","tz":"+09:00","areaID":80},
        {"name":"(UTC+09:00) Osaka, Sapporo, Tokyo","tz":"+09:00","areaID":81},
        {"name":"(UTC+09:30) Darwin","tz":"+09:30","areaID":82},
        {"name":"(UTC+09:30) Adelaide","tz":"+09:30","areaID":83},
        {"name":"(UTC+10:00) Hobart","tz":"+10:00","areaID":84},
        {"name":"(UTC+10:00) Yakutsk","tz":"+10:00","areaID":85},
        {"name":"(UTC+10:00) Brisbane","tz":"+10:00","areaID":86},
        {"name":"(UTC+10:00) Canberra, Melbourne, Sydney","tz":"+10:00","areaID":87},
        {"name":"(UTC+11:00) Vladivostok","tz":"+11:00","areaID":88},
        {"name":"(UTC+11:00) Solomon Islands, New Caledonia","tz":"+11:00","areaID":89},
        {"name":"(UTC+12:00) Coordinated Universal Time+12","tz":"+12:00","areaID":90},
        {"name":"(UTC+12:00) Fiji, Marshall Islands","tz":"+12:00","areaID":91},
        {"name":"(UTC+12:00) Magadan","tz":"+12:00","areaID":92},
        {"name":"(UTC+12:00) Auckland, Wellington","tz":"+12:00","areaID":93},
        {"name":"(UTC+13:00) Nuku'alofa","tz":"+13:00","areaID":94},
        {"name":"(UTC+13:00) Samoa","tz":"+13:00","areaID":95}
    ]
})json";

// ---------------------------------------------------------------------------
// Persistence structures
// ---------------------------------------------------------------------------

struct TimeServiceImpl::TimeZonePersist {
    uint64_t tz_west{0};
    uint64_t tz_offset{0};
    uint64_t tz_citys{kDefaultTimeZoneCityId};
    std::string content;
    std::string value{"+00:00"};

    // Custom JSON: preserve legacy keys for device config compatibility
    friend void to_json(nlohmann::json& j, const TimeZonePersist& p) {
        j = nlohmann::json{{"m_nTzWest", p.tz_west},
                           {"m_nTZOffset", p.tz_offset},
                           {"m_nTZCitys", p.tz_citys},
                           {"m_strContent", p.content},
                           {"m_value", p.value}};
    }
    friend void from_json(const nlohmann::json& j, TimeZonePersist& p) {
        TimeZonePersist defaults;
        p.tz_west   = j.value("m_nTzWest", defaults.tz_west);
        p.tz_offset = j.value("m_nTZOffset", defaults.tz_offset);
        p.tz_citys  = j.value("m_nTZCitys", defaults.tz_citys);
        p.content   = j.value("m_strContent", defaults.content);
        p.value     = j.value("m_value", defaults.value);
    }
};

struct TimeServiceImpl::NtpPersist {
    int enable{0};
    std::string ntp_server;
    int ntp_port{123};
    int interval{60};

    // Custom JSON: preserve legacy keys for device config compatibility
    friend void to_json(nlohmann::json& j, const NtpPersist& p) {
        j = nlohmann::json{{"enable", p.enable},
                           {"ntpServer", p.ntp_server},
                           {"NTPPort", p.ntp_port},
                           {"interval", p.interval}};
    }
    friend void from_json(const nlohmann::json& j, NtpPersist& p) {
        NtpPersist defaults;
        p.enable     = j.value("enable", defaults.enable);
        p.ntp_server = j.value("ntpServer", defaults.ntp_server);
        p.ntp_port   = j.value("NTPPort", defaults.ntp_port);
        p.interval   = j.value("interval", defaults.interval);
    }
};

struct TimeServiceImpl::TimeZoneCityList {
    struct City {
        std::string name;
        std::string tz;
        size_t area_id;

        friend void to_json(nlohmann::json& j, const City& c) {
            j = nlohmann::json{{"name", c.name}, {"tz", c.tz}, {"areaID", c.area_id}};
        }
        friend void from_json(const nlohmann::json& j, City& c) {
            c.name    = j.value("name", std::string{});
            c.tz      = j.value("tz", std::string{});
            c.area_id = j.value("areaID", size_t{0});
        }
    };
    std::vector<City> timezone_list;

    friend void to_json(nlohmann::json& j, const TimeZoneCityList& l) {
        j = nlohmann::json{{"timezonelist", l.timezone_list}};
    }
    friend void from_json(const nlohmann::json& j, TimeZoneCityList& l) {
        l.timezone_list = j.value("timezonelist", std::vector<City>{});
    }
};

struct TimeServiceImpl::NtpOperation {
    bool IsCancelled() const {
        return cancelled.load(std::memory_order_acquire);
    }

    bool AttachSocket(int descriptor) {
        std::lock_guard<std::mutex> lock(socket_mutex);
        if (IsCancelled()) {
            return false;
        }
        socket = descriptor;
        return true;
    }

    void CloseSocket(int descriptor) {
        {
            std::lock_guard<std::mutex> lock(socket_mutex);
            if (socket == descriptor) {
                socket = -1;
            }
        }
        close(descriptor);
    }

    void Activate() {
        {
            std::lock_guard<std::mutex> lock(wait_mutex);
            activated = true;
        }
        wait_cv.notify_all();
    }

    bool WaitUntilActivated() {
        std::unique_lock<std::mutex> lock(wait_mutex);
        wait_cv.wait(lock, [this]() { return activated || IsCancelled(); });
        return activated && !IsCancelled();
    }

    bool WaitFor(std::chrono::milliseconds duration) {
        std::unique_lock<std::mutex> lock(wait_mutex);
        return wait_cv.wait_for(lock, duration, [this]() { return IsCancelled(); });
    }

    void ApplyTime(int64_t timestamp) {
        std::lock_guard<std::mutex> lock(apply_mutex);
        if (!IsCancelled()) {
            ApplyNtpTime(timestamp);
        }
    }

    void Cancel() {
        cancelled.store(true, std::memory_order_release);
        wait_cv.notify_all();
        {
            std::lock_guard<std::mutex> lock(socket_mutex);
            if (socket >= 0) {
                // The worker retains descriptor ownership. shutdown() interrupts a
                // blocking send/recv without exposing a descriptor-reuse race.
                (void)shutdown(socket, SHUT_RDWR);
            }
        }
        // Do not return while a successful calibration is applying system time.
        std::lock_guard<std::mutex> lock(apply_mutex);
    }

    std::atomic<bool> cancelled{false};
    std::mutex socket_mutex;
    int socket{-1};
    std::mutex wait_mutex;
    std::condition_variable wait_cv;
    bool activated{false};
    std::mutex apply_mutex;
};

// ---------------------------------------------------------------------------
// Construction / destruction
// ---------------------------------------------------------------------------

TimeServiceImpl::TimeServiceImpl()
    : tz_persist_(std::make_unique<TimeZonePersist>()),
      ntp_persist_(std::make_unique<NtpPersist>()),
      city_list_(std::make_unique<TimeZoneCityList>()) {
    LoadConfig();
}

TimeServiceImpl::~TimeServiceImpl() {
    StopNtpTimer();
}

// ---------------------------------------------------------------------------
// NTP calibration — single-shot time sync
// ---------------------------------------------------------------------------

int64_t TimeServiceImpl::NtpCalibrate(const std::string& host, int port,
                                      const std::shared_ptr<NtpOperation>& operation) {
    if (operation == nullptr || operation->IsCancelled()) {
        return 0;
    }

    int sockfd = ConnectNtpServer(
        host, port, [operation]() { return operation->IsCancelled(); },
        [operation](std::chrono::milliseconds duration) { (void)operation->WaitFor(duration); });
    if (sockfd < 0) {
        return 0;
    }
    if (!operation->AttachSocket(sockfd)) {
        close(sockfd);
        return 0;
    }
    const auto close_socket = [&operation, sockfd]() { operation->CloseSocket(sockfd); };

    // T1: client send time
    int64_t t[4] = {0};

    NtpPacket pkt;
    InitPacket(pkt);

    struct timeval now {};
    gettimeofday(&now, nullptr);
    TimevalToTimestamp(pkt.transmit_ts, now.tv_sec, now.tv_usec);
    t[0]                           = TimevalToNs100(now.tv_sec, now.tv_usec);
    const auto request_transmit_ts = pkt.transmit_ts;

    HtonPacket(pkt);
    if (send(sockfd, &pkt, sizeof(pkt), 0) != static_cast<ssize_t>(sizeof(pkt))) {
        LOG_INFO("{}", "NTP send failed");
        close_socket();
        return 0;
    }

    // Receive response
    NtpPacket resp{};
    const auto received = recv(sockfd, &resp, sizeof(resp), MSG_TRUNC);
    if (received != static_cast<ssize_t>(sizeof(resp))) {
        if (!operation->IsCancelled()) {
            LOG_INFO("{}", "NTP recv failed");
        }
        close_socket();
        return 0;
    }
    t[3] = GetTimevalueNs100();  // T4: client receive time
    close_socket();

    if (operation->IsCancelled()) {
        return 0;
    }

    NtohPacket(resp);
    if (!ValidateNtpResponse(resp, request_transmit_ts)) {
        LOG_WARN("{}", "NTP response validation failed");
        return 0;
    }
    t[1] = TimestampToNs100(resp.receive_ts);   // T2: server receive time
    t[2] = TimestampToNs100(resp.transmit_ts);  // T3: server transmit time

    // Standard NTP offset formula: ((T2-T1) + (T3-T4)) / 2
    return t[3] + ((t[1] - t[0]) + (t[2] - t[3])) / 2;
}

// ---------------------------------------------------------------------------
// NTP periodic sync timer
// ---------------------------------------------------------------------------

void TimeServiceImpl::StopNtpTimer() {
    std::thread thread;
    std::shared_ptr<NtpOperation> operation;
    {
        std::lock_guard<std::mutex> lock(ntp_mutex_);
        operation = std::move(ntp_operation_);
        thread    = std::move(ntp_thread_);
    }
    if (operation != nullptr) {
        operation->Cancel();
    }
    if (thread.joinable()) {
        thread.join();
    }
    LOG_INFO("{}", "NTP sync timer stopped");
}

bool TimeServiceImpl::StartNtpTimer(int interval_min, const std::string& host, int port) {
    // NTP calibration only sets the system clock, a host change (specs/0031, VW-15). Its resolver
    // would also keep an unconnected UDP socket bound on every interface (VW-6). The timer is
    // therefore not started, which is the intended state rather than a failure.
    if (!refused::kHostChangesAllowed) {
        LOG_WARN("NTP synchronisation with {} is not started. {}", host, refused::kHostChanges);
        return true;
    }
    int interval_sec = interval_min * 60;
    if (interval_sec < kMinSyncIntervalSec) {
        interval_sec = kMinSyncIntervalSec;
    }

    std::shared_ptr<NtpOperation> operation;
    std::thread thread;
    try {
        operation = std::make_shared<NtpOperation>();
        thread    = std::thread([operation, interval_sec, host, port]() {
            if (!operation->WaitUntilActivated()) {
                return;
            }

            LOG_INFO("NTP sync thread started, interval={}s host={} port={}", interval_sec, host, port);
            while (!operation->IsCancelled()) {
                if (auto timestamp = NtpCalibrate(host, port, operation)) {
                    operation->ApplyTime(timestamp);
                }
                if (operation->WaitFor(std::chrono::seconds(interval_sec))) {
                    break;
                }
            }
            LOG_INFO("{}", "NTP sync thread exiting");
        });
    } catch (const std::exception& e) {
        LOG_ERRO("Failed to start NTP sync thread: {}", e.what());
        return false;
    }

    // Creating the replacement can fail; retain the active timer until a fully
    // constructed replacement is ready.
    StopNtpTimer();
    {
        std::lock_guard<std::mutex> lock(ntp_mutex_);
        ntp_operation_ = operation;
        ntp_thread_    = std::move(thread);
    }
    operation->Activate();
    return true;
}

// ---------------------------------------------------------------------------
// Config loading & timezone management
// ---------------------------------------------------------------------------

void TimeServiceImpl::LoadConfig() {
    auto config_dir  = anet::vision::path::GetCfgPath();
    tz_config_path_  = (std::filesystem::path(config_dir) / "TimeZoneInfo.json").string();
    ntp_config_path_ = (std::filesystem::path(config_dir) / "NTPStatusConfig.json").string();

    // Parse embedded timezone city list (no file I/O needed)
    try {
        auto doc    = nlohmann::json::parse(kTimeZoneCitysJson);
        *city_list_ = doc.get<TimeZoneCityList>();
    } catch (const std::exception& e) {
        LOG_ERRO("Failed to parse embedded timezone city list: {}", e.what());
    }

    NtpPersist loaded_ntp;
    std::error_code ntp_exists_error;
    const bool ntp_config_exists = std::filesystem::exists(ntp_config_path_, ntp_exists_error);
    const bool ntp_loaded        = anet::vision::util::LoadStructFromJsonFile(ntp_config_path_, loaded_ntp);
    if (ntp_loaded && IsValidNtpConfig(loaded_ntp)) {
        *ntp_persist_ = std::move(loaded_ntp);
    } else {
        LOG_WARN("{}", "Invalid persisted NTP configuration, falling back to safe defaults");
        *ntp_persist_ = NtpPersist{};
        if (ntp_config_exists || ntp_exists_error) {
            // A malformed persisted configuration must not unexpectedly enable
            // external clock control after an upgrade or restart.
            ntp_persist_->enable = 0;
        }
        if (!SaveNtpConfig(*ntp_persist_)) {
            LOG_WARN("Failed to repair invalid NTP configuration: {}", ntp_config_path_);
        }
    }

    TimeZonePersist loaded_time_zone;
    const bool time_zone_loaded = anet::vision::util::LoadStructFromJsonFile(tz_config_path_, loaded_time_zone);
    const int requested_city    = time_zone_loaded && loaded_time_zone.tz_citys <=
                                                       static_cast<uint64_t>(std::numeric_limits<int>::max())
                                      ? static_cast<int>(loaded_time_zone.tz_citys)
                                      : kDefaultTimeZoneCityId;

    TimeZonePersist time_zone;
    std::string environment;
    bool time_zone_valid = BuildTimeZoneConfig(requested_city, time_zone, environment);
    if (!time_zone_valid) {
        LOG_WARN("Invalid persisted timezone id {}, falling back to {}", loaded_time_zone.tz_citys,
                 kDefaultTimeZoneCityId);
        time_zone_valid = BuildTimeZoneConfig(kDefaultTimeZoneCityId, time_zone, environment);
    }
    if (time_zone_valid) {
        *tz_persist_ = time_zone;
        if (!ApplyTimeZoneEnvironment(environment)) {
            LOG_ERRO("Failed to apply persisted timezone environment: {}", environment);
        }
        const bool time_zone_needs_repair =
            !time_zone_loaded || loaded_time_zone.tz_citys != time_zone.tz_citys ||
            loaded_time_zone.tz_west != time_zone.tz_west ||
            loaded_time_zone.tz_offset != time_zone.tz_offset ||
            loaded_time_zone.content != time_zone.content || loaded_time_zone.value != time_zone.value;
        if (time_zone_needs_repair) {
            if (!SaveTimeZoneConfig(time_zone)) {
                LOG_WARN("Failed to repair invalid timezone configuration: {}", tz_config_path_);
            }
        }
    } else {
        LOG_ERRO("{}", "Embedded timezone list does not contain the default timezone");
    }

    if (ntp_persist_->enable == 1 &&
        !StartNtpTimer(ntp_persist_->interval, ntp_persist_->ntp_server, ntp_persist_->ntp_port)) {
        LOG_ERRO("{}", "Failed to restore persisted NTP timer");
        ntp_persist_->enable = 0;
        if (!SaveNtpConfig(*ntp_persist_)) {
            LOG_ERRO("{}", "Failed to persist disabled NTP state after timer startup failure");
        }
    }
}

bool TimeServiceImpl::IsValidNtpConfig(const NtpPersist& config) {
    const bool server_valid = IsValidNtpHost(config.ntp_server) ||
                              (config.enable == 0 && config.ntp_server.empty());
    return (config.enable == 0 || config.enable == 1) && server_valid &&
           config.ntp_port > 0 && config.ntp_port <= 65535 && config.interval >= 1 &&
           config.interval <= kMaxSyncIntervalMin;
}

bool TimeServiceImpl::BuildTimeZoneConfig(int city_id, TimeZonePersist& config,
                                          std::string& environment) const {
    auto it =
        std::find_if(city_list_->timezone_list.begin(), city_list_->timezone_list.end(),
                     [city_id](const auto& city) { return city.area_id == static_cast<size_t>(city_id); });
    if (it == city_list_->timezone_list.end()) {
        return false;
    }

    uint64_t is_west = 0;
    uint64_t offset  = 0;
    if (!ParseTimeZoneString(it->tz, is_west, offset)) {
        LOG_ERRO("Failed to parse time zone string: {}", it->tz);
        return false;
    }

    config.tz_citys  = static_cast<uint64_t>(city_id);
    config.content   = it->name;
    config.value     = it->tz;
    config.tz_west   = is_west;
    config.tz_offset = offset;

    char buffer[64]  = {};
    const auto count = snprintf(buffer, sizeof(buffer), "UTC%s%02zu:%02zu", is_west ? "+" : "-",
                                static_cast<size_t>(offset / 100), static_cast<size_t>(offset % 100));
    if (count <= 0 || static_cast<size_t>(count) >= sizeof(buffer)) {
        return false;
    }
    environment = buffer;
    return true;
}

bool TimeServiceImpl::ApplyTimeZoneEnvironment(const std::string& environment) {
    if (setenv("TZ", environment.c_str(), 1) != 0) {
        LOG_ERRO("Failed to set TZ environment to {}", environment);
        return false;
    }
    tzset();
    return true;
}

bool TimeServiceImpl::SaveNtpConfig(const NtpPersist& config) const {
    return anet::vision::util::SaveStructToJsonFile(ntp_config_path_, config);
}

bool TimeServiceImpl::SaveTimeZoneConfig(const TimeZonePersist& config) const {
    return anet::vision::util::SaveStructToJsonFile(tz_config_path_, config);
}

bool TimeServiceImpl::PersistConfig(const NtpPersist& ntp_config, const TimeZonePersist& time_zone_config,
                                    const NtpPersist& old_ntp_config) const {
    if (!SaveNtpConfig(ntp_config)) {
        LOG_ERRO("Failed to persist NTP configuration: {}", ntp_config_path_);
        return false;
    }
    if (!SaveTimeZoneConfig(time_zone_config)) {
        LOG_ERRO("Failed to persist timezone configuration: {}", tz_config_path_);
        if (!SaveNtpConfig(old_ntp_config)) {
            LOG_ERRO("Failed to roll back NTP configuration: {}", ntp_config_path_);
        }
        return false;
    }
    return true;
}

void TimeServiceImpl::RestoreConfig(const NtpPersist& ntp_config,
                                    const TimeZonePersist& time_zone_config) const {
    if (!SaveNtpConfig(ntp_config)) {
        LOG_ERRO("Failed to restore NTP configuration: {}", ntp_config_path_);
    }
    if (!SaveTimeZoneConfig(time_zone_config)) {
        LOG_ERRO("Failed to restore timezone configuration: {}", tz_config_path_);
    }
}

// ---------------------------------------------------------------------------
// ITimeService interface
// ---------------------------------------------------------------------------

TimeStatus TimeServiceImpl::GetTimeStatus(std::vector<TimeZoneItem>& zones) {
    std::lock_guard<std::mutex> lock(mutex_);
    TimeStatus ts;
    ts.ntp.enable   = ntp_persist_->enable;
    ts.ntp.server   = ntp_persist_->ntp_server;
    ts.ntp.interval = ntp_persist_->interval;
    ts.ntp.port     = ntp_persist_->ntp_port;

    std::transform(
        city_list_->timezone_list.begin(), city_list_->timezone_list.end(), std::back_inserter(zones),
        [](const auto& city) { return TimeZoneItem{city.name, city.tz, static_cast<int>(city.area_id)}; });

    ts.timestamp  = util::GetMilliseconds();
    auto date     = util::DateTime(ts.timestamp / 1000);
    ts.timeString = date.Date().ToYMD() + " " + date.Time().ToHMS();

    ts.timeZoneId    = tz_persist_->tz_citys;
    ts.timeZoneValue = tz_persist_->value;

    return ts;
}

util::ErrorEnum TimeServiceImpl::SyncNtp(const NtpConfig& config, int time_zone_id) {
    if (time_zone_id < 1 || time_zone_id > 95 || config.enable < 0 || config.enable > 2) {
        return anet::vision::util::ErrorEnum::InvalidParam;
    }
    if (config.enable != 0 && (!IsValidNtpHost(config.server) || config.port <= 0 || config.port > 65535 ||
                               config.interval < 1 || config.interval > kMaxSyncIntervalMin)) {
        return anet::vision::util::ErrorEnum::InvalidParam;
    }

    if (config.enable == 2) {
        // Test mode — single calibration attempt
        auto operation = std::make_shared<NtpOperation>();
        if (NtpCalibrate(config.server, config.port, operation) == 0) {
            LOG_INFO("{}", "NTP test failed");
            return anet::vision::util::ErrorEnum::TimeSyncFailed;
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);

    TimeZonePersist time_zone_config;
    std::string environment;
    if (!BuildTimeZoneConfig(time_zone_id, time_zone_config, environment)) {
        return anet::vision::util::ErrorEnum::InvalidParam;
    }

    const NtpPersist old_ntp_config            = *ntp_persist_;
    const TimeZonePersist old_time_zone_config = *tz_persist_;
    NtpPersist ntp_config                      = old_ntp_config;
    if (config.enable == 0) {
        ntp_config.enable = 0;
    } else if (config.enable == 1) {
        ntp_config.enable     = 1;
        ntp_config.ntp_server = config.server;
        ntp_config.ntp_port   = config.port;
        ntp_config.interval   = config.interval;
    }

    TimeZonePersist canonical_old_time_zone;
    std::string old_environment;
    if (!BuildTimeZoneConfig(static_cast<int>(old_time_zone_config.tz_citys), canonical_old_time_zone,
                             old_environment)) {
        return anet::vision::util::ErrorEnum::SysErr;
    }

    if (!PersistConfig(ntp_config, time_zone_config, old_ntp_config)) {
        return anet::vision::util::ErrorEnum::SysErr;
    }
    if (!ApplyTimeZoneEnvironment(environment)) {
        RestoreConfig(old_ntp_config, old_time_zone_config);
        return anet::vision::util::ErrorEnum::SysErr;
    }

    *ntp_persist_ = ntp_config;
    *tz_persist_  = time_zone_config;

    if (config.enable == 1 &&
        !StartNtpTimer(ntp_config.interval, ntp_config.ntp_server, ntp_config.ntp_port)) {
        *ntp_persist_ = old_ntp_config;
        *tz_persist_  = old_time_zone_config;
        if (!ApplyTimeZoneEnvironment(old_environment)) {
            LOG_ERRO("Failed to restore timezone environment: {}", old_environment);
        }
        RestoreConfig(old_ntp_config, old_time_zone_config);
        return anet::vision::util::ErrorEnum::SysErr;
    }
    if (config.enable == 0) {
        StopNtpTimer();
    }
    return anet::vision::util::ErrorEnum::Success;
}

anet::vision::util::ErrorEnum TimeServiceImpl::SetTime(int64_t timestamp, int time_zone_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (timestamp <= 0 || time_zone_id < 1 || time_zone_id > 95) {
        return anet::vision::util::ErrorEnum::InvalidParam;
    }

    TimeZonePersist time_zone_config;
    std::string environment;
    if (!BuildTimeZoneConfig(time_zone_id, time_zone_config, environment)) {
        return anet::vision::util::ErrorEnum::InvalidParam;
    }

    const NtpPersist old_ntp_config            = *ntp_persist_;
    const TimeZonePersist old_time_zone_config = *tz_persist_;
    NtpPersist ntp_config                      = old_ntp_config;
    ntp_config.enable                          = 0;

    TimeZonePersist canonical_old_time_zone;
    std::string old_environment;
    if (!BuildTimeZoneConfig(static_cast<int>(old_time_zone_config.tz_citys), canonical_old_time_zone,
                             old_environment)) {
        return anet::vision::util::ErrorEnum::SysErr;
    }

    if (!PersistConfig(ntp_config, time_zone_config, old_ntp_config)) {
        return anet::vision::util::ErrorEnum::SysErr;
    }
    if (!ApplyTimeZoneEnvironment(environment)) {
        RestoreConfig(old_ntp_config, old_time_zone_config);
        return anet::vision::util::ErrorEnum::SysErr;
    }

    *ntp_persist_ = ntp_config;
    *tz_persist_  = time_zone_config;
    StopNtpTimer();

    auto result = anet::vision::platform::SetSystemTime(timestamp);
    if (result != anet::vision::util::ErrorEnum::Success) {
        LOG_WARN("set time failed:[{}], code:{}", timestamp, static_cast<int>(result));

        if (old_ntp_config.enable == 1 &&
            !StartNtpTimer(old_ntp_config.interval, old_ntp_config.ntp_server, old_ntp_config.ntp_port)) {
            // The candidate disabled state remains internally consistent when
            // restoration cannot create its required worker.
            LOG_ERRO("{}", "Failed to restore NTP timer after setting system time failed");
            return anet::vision::util::ErrorEnum::SysErr;
        }
        *ntp_persist_ = old_ntp_config;
        *tz_persist_  = old_time_zone_config;
        if (!ApplyTimeZoneEnvironment(old_environment)) {
            LOG_ERRO("Failed to restore timezone environment: {}", old_environment);
        }
        RestoreConfig(old_ntp_config, old_time_zone_config);
        return result;
    }
    LOG_INFO("set time:[{}]", timestamp);
    return anet::vision::util::ErrorEnum::Success;
}

}  // namespace anet::vision::service
