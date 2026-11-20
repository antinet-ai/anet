// NetCardOp — Network card configuration utilities.

#include "platform/NetCardOp.h"

#include <arpa/inet.h>
#include <ifaddrs.h>

#include <filesystem>
#include <optional>
#include <sstream>
#include <vector>

#include "util/HostChanges.h"
#include "util/Log.h"

namespace anet::vision::platform {

std::optional<int> SubnetMaskToCIDR(const std::string& subnet_mask);

NetCardOpResult DoNetCard(const NetCardInfo& info) {
    // The address is changed by the privileged host helper, asked through the
    // service, which records who asked (specs/0039, HHL-6).
    nlohmann::json change{{"change", "address"}, {"interface", info.eth_name}, {"dhcp", info.dhcp != 0},
                          {"address", nullptr},  {"prefix", nullptr},          {"gateway", nullptr}};
    if (!info.dhcp) {
        const auto prefix = SubnetMaskToCIDR(info.net_mask);
        if (!prefix) {
            return {anet::vision::util::ErrorEnum::InvalidParam, "the subnet mask is not contiguous", ""};
        }
        change["address"] = info.ip_addr;
        change["prefix"]  = *prefix;
        if (!info.gateway.empty()) {
            change["gateway"] = info.gateway;
        }
    }
    const auto outcome = anet::vision::util::host::Ask(change);
    if (!outcome.done) {
        LOG_ERRO("Network configuration of {} was not made: {}", info.eth_name, outcome.error);
        return {anet::vision::util::ErrorEnum::Failed, outcome.error, ""};
    }
    LOG_INFO("Network configuration of {} made by the host helper", info.eth_name);
    return {};
}

// Convert subnet mask (e.g., "255.255.255.0") to CIDR prefix length (e.g., 24).
// Returns std::nullopt if the mask is invalid.
std::optional<int> SubnetMaskToCIDR(const std::string& subnet_mask) {
    uint32_t mask = ntohl(inet_addr(subnet_mask.c_str()));

    int cidr = 0;
    while (mask & 0x80000000) {
        cidr++;
        mask <<= 1;
    }

    // Verify contiguous 1s followed by contiguous 0s
    if (mask != 0) {
        LOG_WARN("Invalid subnet mask: {}", subnet_mask);
        return std::nullopt;
    }

    return cidr;
}

}  // namespace anet::vision::platform

#include <nlohmann/json.hpp>

#include "util/LimitedTypeJson.h"

// Auto-generated JSON serialization
namespace anet::vision::platform {
void to_json(nlohmann::json& j, const NetCardInfo& v) {
    j["dhcp"]    = v.dhcp;
    j["ethName"] = v.eth_name;
    j["ipAddr"]  = v.ip_addr;
    j["netMask"] = v.net_mask;
    j["gateway"] = v.gateway;
}

void from_json(const nlohmann::json& j, NetCardInfo& v) {
    if (j.contains("dhcp") && !j["dhcp"].is_null())
        j.at("dhcp").get_to(v.dhcp);
    if (j.contains("ethName") && !j["ethName"].is_null())
        j.at("ethName").get_to(v.eth_name);
    if (j.contains("ipAddr") && !j["ipAddr"].is_null())
        j.at("ipAddr").get_to(v.ip_addr);
    if (j.contains("netMask") && !j["netMask"].is_null())
        j.at("netMask").get_to(v.net_mask);
    if (j.contains("gateway") && !j["gateway"].is_null())
        j.at("gateway").get_to(v.gateway);
}

}  // namespace anet::vision::platform
