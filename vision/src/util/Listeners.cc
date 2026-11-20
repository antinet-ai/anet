#include "util/Listeners.h"

#include <arpa/inet.h>

#include <mutex>
#include <stdexcept>
#include <utility>

namespace anet::vision::util::listeners {
namespace {

    struct State {
        std::mutex mutex;
        Set set;
        std::string openvino_device{"cpu"};
    };

    State& Global() {
        static State state;
        return state;
    }

    bool IsInterfaceName(const std::string& name) {
        if (name.empty() || name.size() > 15) {
            return false;
        }
        for (const char ch : name) {
            const bool allowed = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                                 (ch >= '0' && ch <= '9') || ch == '.' || ch == '-' || ch == '_';
            if (!allowed) {
                return false;
            }
        }
        return true;
    }

    Address ParseAddress(const nlohmann::json& value) {
        if (!value.is_string()) {
            throw std::invalid_argument("a listener address is not text");
        }
        const auto text  = value.get<std::string>();
        const auto colon = text.rfind(':');
        if (colon == std::string::npos || colon + 1 == text.size() || text.size() - colon - 1 > 5) {
            throw std::invalid_argument("a listener address is not ip:port");
        }
        Address address;
        address.ip = text.substr(0, colon);
        in_addr parsed{};
        if (inet_pton(AF_INET, address.ip.c_str(), &parsed) != 1 || parsed.s_addr == INADDR_ANY) {
            throw std::invalid_argument("a listener address does not name one IPv4 address");
        }
        unsigned long port = 0;
        for (std::size_t index = colon + 1; index < text.size(); ++index) {
            if (text[index] < '0' || text[index] > '9') {
                throw std::invalid_argument("a listener port is not a number");
            }
            port = port * 10 + static_cast<unsigned long>(text[index] - '0');
        }
        if (port < 1024 || port > 65535) {
            throw std::invalid_argument("a listener port is outside 1024 to 65535");
        }
        address.port = static_cast<std::uint16_t>(port);
        return address;
    }

    bool HasOnly(const nlohmann::json& value, std::initializer_list<const char*> keys) {
        if (!value.is_object() || value.size() != keys.size()) {
            return false;
        }
        for (const auto* key : keys) {
            if (!value.contains(key)) {
                return false;
            }
        }
        return true;
    }

}  // namespace

std::string Address::Text() const {
    return ip + ":" + std::to_string(port);
}

Set Parse(const nlohmann::json& value) {
    if (!HasOnly(value, {"gb28181", "responder_interface"})) {
        throw std::invalid_argument("the listeners have unknown or missing fields");
    }
    Set set;
    const auto& gb28181 = value.at("gb28181");
    if (!gb28181.is_null()) {
        if (!HasOnly(gb28181, {"sip_address", "media_address"})) {
            throw std::invalid_argument("the GB28181 listeners have unknown or missing fields");
        }
        Gb28181 addresses{ParseAddress(gb28181.at("sip_address")), ParseAddress(gb28181.at("media_address"))};
        if (addresses.sip.ip == addresses.media.ip && addresses.sip.port == addresses.media.port) {
            throw std::invalid_argument("the GB28181 SIP and media addresses are the same");
        }
        set.gb28181 = std::move(addresses);
    }
    const auto& responder = value.at("responder_interface");
    if (!responder.is_null()) {
        if (!responder.is_string() || !IsInterfaceName(responder.get<std::string>())) {
            throw std::invalid_argument("the responder interface is not an interface name");
        }
        set.responder_interface = responder.get<std::string>();
    }
    return set;
}

void Configure(Set set) {
    auto& state = Global();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.set = std::move(set);
}

std::optional<Gb28181> Gb28181Addresses() {
    auto& state = Global();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.set.gb28181;
}

std::string ResponderInterface() {
    auto& state = Global();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.set.responder_interface;
}

void SetOpenvinoDevice(std::string device) {
    auto& state = Global();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.openvino_device = std::move(device);
}

std::string OpenvinoDevice() {
    auto& state = Global();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.openvino_device;
}

}  // namespace anet::vision::util::listeners
