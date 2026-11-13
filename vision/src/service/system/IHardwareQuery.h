/// @file IHardwareQuery.h
/// @brief Hardware resource query interface.
///        Implemented by the device info service and consumed by inference
///        capacity checks and system overview queries.
#pragma once

#include <cstddef>
#include <cstdint>

#include "service/system/dto/SystemMsgTypes.h"

namespace anet::vision::service {

/// Read-only access to hardware resource utilization metrics:
/// CPU, GPU (NPU), memory, disk, and network I/O.
class IHardwareQuery {
public:
    virtual ~IHardwareQuery() = default;

    /// Get current CPU utilization percentage.
    virtual double GetCpuUtilization() = 0;

    /// Get current GPU (NPU) utilization info.
    virtual anet::vision::MsgGpuInfo GetGpuUtilization() = 0;

    /// Get current memory utilization info.
    virtual anet::vision::MsgMemoryInfo GetMemoryUtilization() = 0;

    /// Get current disk utilization info.
    virtual anet::vision::MsgDiskInfo GetDiskUtilization() = 0;

    /// Get current network I/O utilization info.
    virtual anet::vision::MsgNetInfo GetNetUtilization() = 0;

    /// Get available GPU (NPU) memory in megabytes.
    virtual int64_t GetAvailableGpuMemoryMB() = 0;

    /// Get the number of GPU (NPU) devices.
    virtual size_t GetGpuNum() = 0;
};

}  // namespace anet::vision::service
