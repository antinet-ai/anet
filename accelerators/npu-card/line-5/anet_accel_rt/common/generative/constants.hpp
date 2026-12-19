/**
 * @file constants.hpp
 * @brief Common constants for Generative components
 **/

#ifndef _ANET_ACCEL_ANET_ACCEL_GENERATIVE_CONSTANTS_HPP_
#define _ANET_ACCEL_ANET_ACCEL_GENERATIVE_CONSTANTS_HPP_

#include <string>

namespace anet_accel_rt
{
namespace generative
{

static const std::string HEADER_PROTO_PADDING = "header+proto+padding";
static const std::string CCWS = "CCWs";

// Common resource names for Generative components
static const std::string INPUT_EMB_BINARY = "embeddings.bin";
static const std::string TOKENIZER = "tokenizer.json";
static const std::string THETA = "rope_theta_data.bin";
// The compiled model names its configuration this way; the name is part of the model file's
// format, so it is kept as the vendor's compiler writes it (specs/0092, seen 2026-11-23).
static const std::string ANET_ACCEL_CONFIG_JSON = "hailo-config.json";

static const std::string TOKEN_EMBEDDINGS_TABLE_DESCRIPTION = "token embeddings";
static const std::string PER_LAYER_INPUTS_TABLE_DESCRIPTION = "per-layer inputs";

} /* namespace generative */
} /* namespace anet_accel_rt */

#endif /* _ANET_ACCEL_ANET_ACCEL_GENERATIVE_CONSTANTS_HPP_ */
