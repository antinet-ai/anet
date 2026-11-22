// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <napi.h>
#include "anet_lm/rag/text_embedding_pipeline.hpp"

using namespace Napi;

class EmbedQueryWorker : public AsyncWorker {
    public:
        EmbedQueryWorker(
            Function& callback,
            std::shared_ptr<ov::anet_lm::TextEmbeddingPipeline>& pipe,
            String text);
        virtual ~EmbedQueryWorker(){}

        void Execute() override;
        void OnOK() override;
    private:
        std::shared_ptr<ov::anet_lm::TextEmbeddingPipeline>& pipe;
        std::string text;
        ov::anet_lm::EmbeddingResult embed_result;
};
