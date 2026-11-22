/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_rtcli.cpp
 * @brief AnetAccelRT CLI.
 *
 * AnetAccelRT command line interface.
 **/
#include "run2/run2_command.hpp"
#include "anet_accel_rtcli.hpp"
#include "scan_command.hpp"
#include "power_measurement_command.hpp"
#include "run_command.hpp"
#include "fw_update_command.hpp"
#include "ssb_update_command.hpp"
#include "sensor_config_command.hpp"
#include "board_config_command.hpp"
#include "fw_config_command.hpp"
#include "fw_logger_command.hpp"
#include "benchmark_command.hpp"
#include "mon_command.hpp"
#if defined(__GNUC__)
#include "udp_rate_limiter_command.hpp"
#endif
#include "parse_hef_command.hpp"
#include "memory_requirements_command.hpp"
#include "fw_control_command.hpp"
#include "measure_nnc_performance_command.hpp"

#include "firmware_header_utils.h"
#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/anet_accel_rt_common.hpp"
#include "anet_accel/device.hpp"
#include "anet_accel/hef.hpp"
#include "anet_accel/buffer.hpp"

#include "CLI/CLI.hpp"

#include <spdlog/sinks/stdout_color_sinks.h>

#include <memory>
#include <iostream>
#include <vector>
#include <thread>
#include <map>


Expected<std::vector<std::string>> get_device_ids(const anet_accel_device_params &device_params)
{
    if (device_params.device_ids.empty() || contains(device_params.device_ids, std::string("*"))) {
        // No device id given, using all devices in the system.
        return Device::scan();
    }
    else {
        return std::vector<std::string>(device_params.device_ids);
    }
}

Expected<std::vector<std::unique_ptr<Device>>> create_devices(const anet_accel_device_params &device_params)
{
    std::vector<std::unique_ptr<Device>> res;

    TRY(const auto device_ids, get_device_ids(device_params));
    for (auto device_id : device_ids) {
        TRY(auto device, Device::create(device_id));
        res.emplace_back(std::move(device));
    }

    return res;
}

class BDFValidator : public CLI::Validator {
  public:
    BDFValidator(bool support_asterisk) : Validator("BDF") {
        func_ = [support_asterisk](std::string &bdf) {
            if (support_asterisk && (bdf == "*")) {
                return std::string();
            }

            auto pcie_device_info = Device::parse_pcie_device_info(bdf);
            if (pcie_device_info.has_value()) {
                return std::string();
            }
            else {
                return std::string("Invalid PCIe BDF " + bdf);
            }
        };
    }
};

void add_vdevice_options(CLI::App *app, anet_accel_vdevice_params &vdevice_params)
{
    add_device_options(app, vdevice_params.device_params, false);
    auto group = app->add_option_group("VDevice Options");
    auto device_count_option = group->add_option("--device-count", vdevice_params.device_count, "VDevice device count")
        ->check(CLI::PositiveNumber);
    group->add_flag("--multi-process-service", vdevice_params.multi_process_service,
        "VDevice multi process service");
    group->add_option("--group-id", vdevice_params.group_id, "VDevice group id");
    group->parse_complete_callback([&vdevice_params, device_count_option](){
        if (vdevice_params.device_params.device_ids.size() > 0) {
            // Check either device_count or device_id
            PARSE_CHECK(device_count_option->empty(),
                "Passing " + device_count_option->get_name() + " in combination with device-ids is not allowed");

            // Fill device_count with real value
            vdevice_params.device_count = static_cast<uint32_t>(vdevice_params.device_params.device_ids.size());
        }
    });
}

void add_device_options(CLI::App *app, anet_accel_device_params &device_params, bool support_asterisk)
{
    auto group = app->add_option_group("Device Options");

    // General device id
    auto *device_id_option = group->add_option("-s,--device-id", device_params.device_ids,
        std::string("Device id, same as returned from `anet_accel_rtcli scan` command. ") +
        std::string("For multiple devices, use space as separator.\n") +
        (support_asterisk ?
            std::string("In order to run on all devices connected to the machine one-by-one, use '*' (instead of device id).") :
            std::string("")));

    // PCIe options
    auto *pcie_bdf_option = group->add_option("--bdf", device_params.device_ids,
        std::string("Device bdf ([<domain>]:<bus>:<device>.<func>, same as in lspci command).\n") +
        std::string("For multiple BDFs, use space as separator.\n") +
        (support_asterisk ?
            std::string("In order to run on all devices connected to the machine one-by-one, use '*' (instead of device id).") :
            std::string("")))
        ->check(BDFValidator(support_asterisk));

    // Ethernet options
    auto *ip_option = group->add_option("--ip", device_params.device_ids, "IP address of the target")
        ->check(CLI::ValidIPV4);

    group->parse_complete_callback([&device_params, device_id_option, pcie_bdf_option, ip_option, support_asterisk]()
    {
        // Check that only one device id param is given
        const std::string device_id_options_names = device_id_option->get_name(true, true) + ", " +
            pcie_bdf_option->get_name(true, true) + ", " +
            ip_option->get_name(true, true);

        const auto dev_id_options_parsed =
            static_cast<size_t>(!device_id_option->empty()) +
            static_cast<size_t>(!pcie_bdf_option->empty()) +
            static_cast<size_t>(!ip_option->empty());
        PARSE_CHECK(dev_id_options_parsed <= 1, 
            "Only one of " + device_id_options_names + " Can bet set");

        if (contains(device_params.device_ids, std::string("*"))) {
            PARSE_CHECK(support_asterisk, "Passing * is not allowed in this command");
            PARSE_CHECK(device_params.device_ids.size() == 1, "passing '*' in combination with other device ids is not allowed");
        }
    });
}

static bool do_versions_match()
{
    anet_accel_version_t libanet_accel_rt_version = {};
    auto status = anet_accel_get_library_version(&libanet_accel_rt_version);
    if (ANET_ACCEL_SUCCESS != status) {
        std::cerr << "Failed to get libanet_accel_rt version" << std::endl;
        return false;
    }

    bool versions_match = ((ANET_ACCEL_RT_MAJOR_VERSION == libanet_accel_rt_version.major) &&
        (ANET_ACCEL_RT_MINOR_VERSION == libanet_accel_rt_version.minor) &&
        (ANET_ACCEL_RT_REVISION_VERSION == libanet_accel_rt_version.revision));
    if (!versions_match) {
        std::cerr << "libanet_accel_rt version (" <<
            libanet_accel_rt_version.major << "." << libanet_accel_rt_version.minor << "." << libanet_accel_rt_version.revision <<
            ") does not match AnetAccelRT-CLI version (" <<
            ANET_ACCEL_RT_MAJOR_VERSION << "." << ANET_ACCEL_RT_MINOR_VERSION << "." << ANET_ACCEL_RT_REVISION_VERSION << ")" << std::endl;
        return false;
    }
    return true;
}

class AnetAccelRTCLI : public ContainerCommand {
public:
    AnetAccelRTCLI(CLI::App *app) : ContainerCommand(app)
    {
        m_app->set_version_flag("-v,--version", fmt::format("AnetAccelRT-CLI version {}.{}.{}", ANET_ACCEL_RT_MAJOR_VERSION, ANET_ACCEL_RT_MINOR_VERSION, ANET_ACCEL_RT_REVISION_VERSION));

        add_subcommand<RunCommand>();
        add_subcommand<Run2Command>();
        add_subcommand<ScanSubcommand>();
        add_subcommand<BenchmarkCommand>();
        add_subcommand<PowerMeasurementSubcommand>();
        add_subcommand<SensorConfigCommand>();
        add_subcommand<BoardConfigCommand>(OptionVisibility::HIDDEN);
        add_subcommand<FwConfigCommand>();
        add_subcommand<FwLoggerCommand>();
        add_subcommand<FwUpdateCommand>();
        add_subcommand<SSBUpdateCommand>();
        add_subcommand<MonCommand>();
#if defined(__GNUC__)
        add_subcommand<UdpRateLimiterCommand>();
        add_subcommand<HwInferEstimatorCommand>(OptionVisibility::HIDDEN);
#endif
        add_subcommand<ParseHefCommand>();
        add_subcommand<MemoryRequirementsCommand>(OptionVisibility::HIDDEN);
        add_subcommand<FwControlCommand>();
    }

    int parse_and_execute(int argc, char **argv)
    {
        CLI11_PARSE(*m_app, argc, argv);
        return execute();
    }

};

int main(int argc, char** argv) {
    if (!do_versions_match()) {
        return -1;
    }
    auto console_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    console_sink->set_level(spdlog::level::info);
    console_sink->set_pattern("[%n] [%^%l%$] %v");
    spdlog::set_default_logger(std::make_shared<spdlog::logger>("AnetAccelRT CLI", console_sink));

    CLI::App app{"AnetAccelRT CLI"};
    AnetAccelRTCLI cli(&app);
    return cli.parse_and_execute(argc, argv);
}
