// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <variant>
#include <vector>

#include "openvino/core/any.hpp"
#include "anet_lm/llm_pipeline.hpp"
#include "anet_lm/rag/text_embedding_pipeline.hpp"
#include "anet_lm/visibility.hpp"
#include "anet_lm/visual_language/pipeline.hpp"
#include "openvino/runtime/tensor.hpp"
#include "anet_lm/visual_language/video_metadata.hpp"

namespace ov {
namespace anet_lm {

class EmbeddingPipelineImpl;

/**
 * @brief Result of an embedding computation.
 */
struct ANET_LM_EXPORTS EmbedResult {
    ov::Tensor embeddings;
};

/**
 * @brief Embedding pipeline for multimodal and text-only inputs.
 *
 * Computes embedding vectors for a single prompt or a batch of prompts, with optional images and videos.
 */
class ANET_LM_EXPORTS EmbeddingPipeline {
public:

    /**
     * @brief Constructs a pipeline from a folder containing tokenizer and VLM IRs.
     *
     * @param models_path Path to the directory containing model xml/bin files and tokenizer.
     * @param device Device.
     * @param properties Optional plugin and pipeline properties to pass to ov::Core::compile_model().
     * e.g ov::AnyMap{{"CACHE_DIR", "/path/to/cache"}, {ov::anet_lm::text_embedding_config.name(), config}}.
     */
    EmbeddingPipeline(const std::filesystem::path& models_path,
                      const std::string& device,
                      const ov::AnyMap& properties = {});

    /**
    * @brief Computes embedding vectors for text or a batch of texts with images and videos.
    *
    * @param text Text or a batch of texts for which embedding is computed.
    * @param images Images for which embedding is computed. Each image is represented as a tensor of shape [H, W, C] (uint8) or a batch [N, H, W, C].
    * @param videos Videos for which embedding is computed. Each video is represented as a tensor of shape [F, H, W, C] (uint8), where F is the number of frames.
    * @param videos_metadata Video metadata for the videos provided.
    * @param properties Generation arguments (e.g. ov::anet_lm::embedding_prompt("Represent this text")).
    * @return EmbedResult.
    */
    EmbedResult embed(const StringInputs& text,
                      const std::vector<ov::Tensor>& images = {},
                      const std::vector<ov::Tensor>& videos = {},
                      const std::vector<VideoMetadata>& videos_metadata = {},
                      const ov::AnyMap& properties = {});

    /**
    * @brief Computes embedding vectors using properties.
    *
    * @param properties Generation arguments and inputs (e.g. ov::anet_lm::text(...), ov::anet_lm::images(...),
    *                   ov::anet_lm::videos(...), ov::anet_lm::videos_metadata(...), ov::anet_lm::embedding_prompt(...)).
    * @return EmbedResult.
    */
    EmbedResult embed(const ov::AnyMap& properties);

    /**
    * @brief Computes embedding vectors using keyword properties.
    *
    * @param properties Generation arguments and inputs (e.g. ov::anet_lm::text(...), ov::anet_lm::images(...),
    *                   ov::anet_lm::embedding_prompt(...)).
    * @return EmbedResult.
    */
    template <typename... Properties,
              typename std::enable_if<ov::util::StringAny<Properties...>::value, bool>::type = true>
    EmbedResult embed(Properties&&... properties) {
        return embed(ov::AnyMap{std::forward<Properties>(properties)...});
    }

    ~EmbeddingPipeline();

private:
    std::unique_ptr<EmbeddingPipelineImpl> m_impl;
};

/**
 * @brief Text or batch of texts to embed via EmbeddingPipeline::embed(AnyMap).
 */
static constexpr ov::Property<std::variant<std::string, std::vector<std::string>>> text{"text"};

/**
 * @brief Instruction for encoding a document or query.
 * If the model has a chat template, the prompt is added to the system message; otherwise it is prepended to the text.
 */
static constexpr ov::Property<std::string> embedding_prompt{"embedding_prompt"};

/**
 * @brief Configuration for the text embedding pipeline.
 */
static constexpr ov::Property<TextEmbeddingPipeline::Config> text_embedding_config{"text_embedding_config"};
}  // namespace anet_lm
}  // namespace ov
