#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>

namespace anet::vision::util::listeners {

/// One IPv4 address and port the site named for a listener.
struct Address {
    std::string ip;
    std::uint16_t port{0};

    std::string Text() const;
};

/// GB28181's SIP and media addresses (specs/0044, GBR-2).
struct Gb28181 {
    Address sip;
    Address media;
};

/// The listeners the site switched on, from the hello's `listeners` field.
struct Set {
    std::optional<Gb28181> gb28181;
    std::string responder_interface;
};

/// Parses the hello's `listeners` value; throws `std::invalid_argument` on
/// anything the service would not have sent.
Set Parse(const nlohmann::json& value);

/// Set once from the hello, before any service starts.
void Configure(Set set);

[[nodiscard]] std::optional<Gb28181> Gb28181Addresses();
[[nodiscard]] std::string ResponderInterface();

/// The OpenVINO device the site chose (`cpu`, `gpu` or `npu`; specs/0037,
/// OVN-3), as the hello names it.
void SetOpenvinoDevice(std::string device);
[[nodiscard]] std::string OpenvinoDevice();

}  // namespace anet::vision::util::listeners
