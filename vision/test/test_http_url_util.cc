#include <string>

#include "catch_amalgamated.hpp"
#include "util/HttpUrlUtil.h"

TEST_CASE("HttpUrlUtil: accepts supported HTTP endpoints", "[http-url]") {
    REQUIRE(anet::vision::util::IsValidHttpUrl("http://example.com"));
    REQUIRE(anet::vision::util::IsValidHttpUrl("https://example.com"));
    REQUIRE(anet::vision::util::IsValidHttpUrl("http://192.168.1.10:8080/push"));
    REQUIRE(anet::vision::util::IsValidHttpUrl("https://[2001:db8::1]:8443/push"));
    REQUIRE(anet::vision::util::IsValidHttpUrl("https://example.com/path?event=alarm#latest"));
    REQUIRE(anet::vision::util::IsValidHttpUrl("http://device_name/push"));
    REQUIRE(anet::vision::util::IsValidHttpUrl("http://example.com/path?recipient=user@example.com"));
}

TEST_CASE("HttpUrlUtil: enforces the endpoint length limit", "[http-url]") {
    std::string url{"https://example.com/"};
    url.append(2048 - url.size(), 'a');
    REQUIRE(anet::vision::util::IsValidHttpUrl(url));

    url.push_back('a');
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl(url));
}

TEST_CASE("HttpUrlUtil: rejects unsupported or malformed endpoints", "[http-url]") {
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl(""));
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl("file:///etc/passwd"));
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl("ftp://example.com/data"));
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl("HTTP://example.com"));
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl("http://"));
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl("http:///push"));
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl("http://user@example.com/push"));
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl("http://example.com/line\nbreak"));
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl("http://example.com\\push"));
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl("http://example!.com/push"));
    REQUIRE_FALSE(anet::vision::util::IsValidHttpUrl("http://[]:-._/push"));
}
