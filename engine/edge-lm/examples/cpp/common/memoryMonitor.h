#pragma once

#include <atomic>
#include <future>
#include <memory>
#include <thread>

class MemoryBackend;

//! Memory monitor for examples.
class MemoryMonitor
{
public:
    MemoryMonitor();
    ~MemoryMonitor();

    void start();
    void stop();

    //! Get the peak value reported by the selected GPU memory backend.
    size_t getPeakGpuMemory() const;

    //! Get peak CPU-visible process memory from the RSS high-water mark.
    size_t getPeakCpuMemory() const;

    //! Get the selected GPU memory metric identifier.
    char const* getGpuMemoryMetric() const;

private:
    void monitor();

    std::atomic_bool mActive{false};
    std::atomic_bool mSampleFailed{false};
    std::future<void> mTask;
    std::atomic<size_t> mPeakGpuMemory{0};
    std::unique_ptr<MemoryBackend> mBackend;
};
