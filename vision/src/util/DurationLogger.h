// Duration logger for performance profiling.
#pragma once

#include <chrono>
#include <string>

namespace anet::vision::util {
class DurationLogger {
public:
    using Clock = std::chrono::high_resolution_clock;

    explicit DurationLogger(std::string name);

    ~DurationLogger();

    void Print();

private:
    std::string name_;
    Clock::time_point start_time_;
};
}  // namespace anet::vision::util
