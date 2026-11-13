#pragma once

#include "nn/core/common.h"

namespace anet::vision::nn {

struct BlobMemorySizeInfo {
    DataType data_type;
    std::vector<int> dims;
};

int64_t GetBlobMemoryBytesSize(const BlobMemorySizeInfo& info);

}  // namespace anet::vision::nn
