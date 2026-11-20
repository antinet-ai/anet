#include <stdexcept>

#include "catch_amalgamated.hpp"
#include "util/Listeners.h"

namespace listeners = anet::vision::util::listeners;

TEST_CASE("The hello's listeners are parsed strictly", "[listeners]") {
    const auto off = listeners::Parse({{"gb28181", nullptr}, {"responder_interface", nullptr}});
    CHECK_FALSE(off.gb28181.has_value());
    CHECK(off.responder_interface.empty());

    const auto on =
        listeners::Parse({{"gb28181", {{"sip_address", "10.0.0.2:5060"}, {"media_address", "10.0.0.2:9000"}}},
                          {"responder_interface", "eth0"}});
    REQUIRE(on.gb28181.has_value());
    CHECK(on.gb28181->sip.Text() == "10.0.0.2:5060");
    CHECK(on.gb28181->media.ip == "10.0.0.2");
    CHECK(on.gb28181->media.port == 9000);
    CHECK(on.responder_interface == "eth0");

    const nlohmann::json refused[] = {
        {{"gb28181", nullptr}},
        {{"gb28181", nullptr}, {"responder_interface", nullptr}, {"extra", 1}},
        {{"gb28181", {{"sip_address", "0.0.0.0:5060"}, {"media_address", "10.0.0.2:9000"}}},
         {"responder_interface", nullptr}},
        {{"gb28181", {{"sip_address", "10.0.0.2:80"}, {"media_address", "10.0.0.2:9000"}}},
         {"responder_interface", nullptr}},
        {{"gb28181", {{"sip_address", "10.0.0.2:5060"}, {"media_address", "10.0.0.2:5060"}}},
         {"responder_interface", nullptr}},
        {{"gb28181", {{"sip_address", "host:5060"}, {"media_address", "10.0.0.2:9000"}}},
         {"responder_interface", nullptr}},
        {{"gb28181", {{"sip_address", "10.0.0.2:5060"}}}, {"responder_interface", nullptr}},
        {{"gb28181", nullptr}, {"responder_interface", "eth0;rm"}},
        {{"gb28181", nullptr}, {"responder_interface", "abcdefghijklmnop"}},
    };
    for (const auto& value : refused) {
        INFO(value.dump());
        CHECK_THROWS_AS(listeners::Parse(value), std::invalid_argument);
    }
}
