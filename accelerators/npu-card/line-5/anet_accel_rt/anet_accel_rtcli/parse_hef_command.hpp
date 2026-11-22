/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file parse_hef_command.hpp
 * @brief Parse HEF and print metadata to stdout
 **/

#ifndef _ANET_ACCEL_PARSE_COMMAND_COMMAND_HPP_
#define _ANET_ACCEL_PARSE_COMMAND_COMMAND_HPP_

#include "anet_accel_rtcli.hpp"
#include "command.hpp"

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/device.hpp"
#include "anet_accel/buffer.hpp"
#include "CLI/CLI.hpp"


class ParseHefCommand : public Command {
public:
    explicit ParseHefCommand(CLI::App &parent_app);

    virtual anet_accel_status execute() override;

private:
    static anet_accel_status parse_hefs_infos_dir(const std::string &hef_path, bool stream_infos, bool vstream_infos,
        bool genai_info);
    static anet_accel_status parse_hefs_info(const std::string &hef_path, bool stream_infos, bool vstream_infos,
        bool genai_info);

    std::string m_hef_path;
    bool m_parse_streams;
    bool m_parse_vstreams;
    bool m_parse_genai_info;
};

#endif /* _ANET_ACCEL_PARSE_COMMAND_COMMAND_HPP_ */
