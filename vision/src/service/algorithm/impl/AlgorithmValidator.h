#pragma once

#include <string>

#include "util/dto/AlgorithmPacketDto.h"

namespace anet::vision::service::detail {

class AlgorithmValidator {
public:
    /**
     * @brief Validate algorithm name
     */
    static anet::vision::util::ErrorEnum ValidateAlgorithmName(const std::string& algorithmName);

    /**
     * @brief Parse algorithm package config from unzip path and validate model reference
     */
    static anet::vision::util::ErrorEnum ParseAndValidatePacket(const std::string& unZipFile,
                                                         algorithm::AlgorithmPacketInfo& cfgInfo);

    /**
     * @brief Validate if models depended on by workflow are locally valid
     */
    static void ValidateModels(algorithm::AlgorithmPacketInfo& cfgInfo);

    /**
     * @brief Validate local stored model configuration
     */
    static void ValidateLocalModels(algorithm::AlgorithmPacketInfo& cfgInfo);
};

}  // namespace anet::vision::service::detail
