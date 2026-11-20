// NetCardOpConfig.cc — Network configuration for NetCardOp.
// Split from NetCardOp.cc to reduce file size (DEBT-007).

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <vector>

#include "platform/NetCardOp.h"
#include "platform/NetCardOpInternal.h"
#include "platform/NetworkManagerConfig.h"
#include "platform/PlatformConstants.h"
#include "util/Exec.h"
#include "util/FileUtil.h"
#include "util/HostChanges.h"
#include "util/Log.h"

namespace anet::vision::platform {

NetCardOpResult DoNetCard(const NetCardInfo& info);

int DoNetCards(const NetCardInfo& main, const NetCardInfo& sub) {
    if (DoNetCard(main).error_code != anet::vision::util::ErrorEnum::Success) {
        return -1;
    }
    // Single-port boards have no second interface to configure.
    if (if_nametoindex(sub.eth_name.c_str()) != 0 &&
        DoNetCard(sub).error_code != anet::vision::util::ErrorEnum::Success) {
        return -1;
    }
    return 0;
}

NetCardOpResult DnsEffect(const std::vector<std::string>& dns_servers) {
    // Name servers belong to the main interface's configuration; the host
    // helper sets them there (specs/0039, HHL-6).
    const nlohmann::json change{
        {"change", "dns"}, {"interface", kNetworkMainEthName}, {"servers", dns_servers}};
    const auto outcome = anet::vision::util::host::Ask(change);
    if (!outcome.done) {
        LOG_ERRO("Setting {} name servers was not done: {}", dns_servers.size(), outcome.error);
        return {anet::vision::util::ErrorEnum::Failed, outcome.error, ""};
    }
    return {};
}

bool GetNetProtoShellFile(const std::string& eth_name) {
#ifdef ANET_VISION_NN_USE_RKNN_BACKEND
    internal::NetworkManagerConfig manager(
        [](const auto& argv, auto& out) { return anet::vision::util::Exec(argv, out); });
    return manager.IsDhcp(eth_name);
#else
    std::ifstream file(kDhclientLeases);
    if (file.is_open()) {
        std::string line;
        while (getline(file, line)) {
            if (std::string::npos != line.find(eth_name)) {
                return true;
            }
        }
    }
    return false;
#endif
}

std::vector<NetCardInfo> GetIpInfos() {
    ifaddrs* raw_addrs{nullptr};
    if (getifaddrs(&raw_addrs) != 0) {
        return {};
    }
    // RAII wrapper to ensure freeifaddrs is always called (P0 #7)
    auto addrs = std::unique_ptr<ifaddrs, decltype(&freeifaddrs)>(raw_addrs, freeifaddrs);

    std::vector<std::string> route;
    if (std::ifstream ifile{kProcNetRoute}) {
        std::string line;
        while (getline(ifile, line)) {
            route.push_back(std::move(line));
        }
    }

    std::vector<NetCardInfo> ip_info;
    for (auto addr = addrs.get(); addr; addr = addr->ifa_next) {
        if (!addr->ifa_addr || !addr->ifa_netmask || addr->ifa_addr->sa_family != AF_INET) {
            continue;
        }

        NetCardInfo info{};

        info.eth_name = addr->ifa_name;
        char address_buffer[INET_ADDRSTRLEN];
        info.ip_addr = inet_ntop(AF_INET, &reinterpret_cast<struct sockaddr_in*>(addr->ifa_addr)->sin_addr,
                                 address_buffer, INET_ADDRSTRLEN);
        info.net_mask =
            inet_ntop(AF_INET, &reinterpret_cast<struct sockaddr_in*>(addr->ifa_netmask)->sin_addr,
                      address_buffer, INET_ADDRSTRLEN);
        if (info.eth_name == kNetworkMainEthName) {
            info.is_main = true;
        } else if (info.eth_name == kNetworkSubEthName) {
            info.is_main = false;
        } else {
            continue;
        }

        std::string name;
        uint32_t dest{0};
        uint32_t gateway{0};
        for (const auto& line : route) {
            std::istringstream iss(line);
            iss >> name >> std::hex >> dest >> gateway;
            if (name == info.eth_name && dest == 0x00000000u) {
                in_addr addrin{};
                addrin.s_addr = gateway;
                inet_ntop(AF_INET, &addrin, address_buffer, INET_ADDRSTRLEN);
                info.gateway = address_buffer;
                LOG_INFO("{} {} gateway:{}", info.eth_name, info.ip_addr, info.gateway);
                break;
            }
        }
        info.dhcp = GetNetProtoShellFile(info.eth_name);
        LOG_INFO("{} {} {}", info.eth_name, info.ip_addr, info.dhcp ? "DHCP" : "STATIC");
        ip_info.push_back(std::move(info));
    }

    return ip_info;
}

NetCardInfo GetIpInfo(const std::string& eth_name) {
    auto net_cards = GetIpInfos();
    auto it        = std::find_if(net_cards.begin(), net_cards.end(),
                                  [&](const auto& net_card) { return net_card.eth_name == eth_name; });
    if (it != net_cards.end()) {
        return *it;
    }

    return {};
}

std::string GetIPString(uint32_t ip_value) {
    char buffer[INET_ADDRSTRLEN];
    in_addr addrin;
    addrin.s_addr = ip_value;
    return inet_ntop(AF_INET, &addrin, buffer, INET_ADDRSTRLEN);
}

}  // namespace anet::vision::platform
