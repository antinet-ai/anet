#pragma once

#include <chrono>
#include <cstdint>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "util/Egress.h"

namespace anet::vision::test {

/// Switches outbound kinds on for one test, as the service's hello does
/// (specs/0033), collects the use reports, and restores the empty set.
struct ScopedEgress {
    explicit ScopedEgress(std::set<util::egress::Kind> allowed, std::string interface_name = "") {
        util::egress::Configure(std::move(allowed), std::move(interface_name));
        util::egress::SetReportIntervalForTest(std::chrono::milliseconds(50));
        util::egress::SetSink([this](std::string_view kind, const std::string& host, std::uint64_t uses) {
            reports.emplace_back(std::string(kind), host, uses);
        });
    }
    ~ScopedEgress() {
        util::egress::SetSink(nullptr);
        util::egress::SetReportIntervalForTest(std::chrono::minutes(1));
        util::egress::Configure({}, "");
    }
    ScopedEgress(const ScopedEgress&)            = delete;
    ScopedEgress& operator=(const ScopedEgress&) = delete;

    std::vector<std::tuple<std::string, std::string, std::uint64_t>> reports;
};

}  // namespace anet::vision::test
