// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <napi.h>
#include "anet_lm/rag/text_embedding_pipeline.hpp"

using namespace Napi;

class EmbedDocumentsWorker : public AsyncWorker {
    public:
        EmbedDocumentsWorker(
            Function& callback,
            std::shared_ptr<ov::anet_lm::TextEmbeddingPipeline>& pipe,
            Array documents
        );
        virtual ~EmbedDocumentsWorker(){}

        void Execute() override;
        void OnOK() override;
    private:
        std::shared_ptr<ov::anet_lm::TextEmbeddingPipeline>& pipe;
        std::vector<std::string> documents;
        ov::anet_lm::EmbeddingResults embed_results;
};
