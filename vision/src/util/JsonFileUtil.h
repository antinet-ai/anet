// JSON file read/write utility.
// Used to read and save data from/to JSON files.

#pragma once

#include <nlohmann/json_fwd.hpp>
#include <string>

#include "util/ErrorCode.h"

namespace anet::vision::util {

class JsonFileUtil {
public:
    [[nodiscard]] static anet::vision::util::ErrorEnum ReadJsonFile(const std::string& file_path,
                                                             nlohmann::json& doc);
    [[nodiscard]] static anet::vision::util::ErrorEnum WriteJsonFile(const std::string& file_path,
                                                              const nlohmann::json& doc);
    [[nodiscard]] static anet::vision::util::ErrorEnum ReadJsonArray(const std::string& file_path,
                                                              nlohmann::json& doc);
    [[nodiscard]] static anet::vision::util::ErrorEnum AppendToJsonArray(const std::string& file_path,
                                                                  const nlohmann::json& item);
    [[nodiscard]] static anet::vision::util::ErrorEnum UpdateJsonArrayItem(const std::string& file_path,
                                                                    const std::string& key,
                                                                    const std::string& value,
                                                                    const nlohmann::json& new_item);
    [[nodiscard]] static anet::vision::util::ErrorEnum DeleteJsonArrayItem(const std::string& file_path,
                                                                    const std::string& key,
                                                                    const std::string& value);
    [[nodiscard]] static nlohmann::json* FindItemInArray(nlohmann::json& doc, const std::string& key,
                                                         const std::string& value);
};

}  // namespace anet::vision::util
