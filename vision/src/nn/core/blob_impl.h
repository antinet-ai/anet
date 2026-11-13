#pragma once

#include "nn/core/blob.h"
#include "nn/core/macros.h"

namespace anet::vision::nn {

// data store
class PUBLIC BlobImpl {
public:
    explicit BlobImpl(BlobDesc desc_);

    BlobImpl(BlobDesc desc_, bool alloc_memory_);

    BlobImpl(BlobDesc desc_, BlobHandle handle_);

    virtual ~BlobImpl();

    BlobDesc& GetBlobDesc();

    void SetBlobDesc(BlobDesc desc_);

    BlobHandle GetHandle();

    void SetHandle(BlobHandle handle_);

    void ClearHandle();

private:
    BlobDesc desc;
    BlobHandle handle;
    bool alloc_memory;
};

}  // namespace anet::vision::nn
