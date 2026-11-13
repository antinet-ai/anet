// LogicCalc — Dynamic logic expression types for task configuration.

#include "LogicCalc.h"

#include <nlohmann/json.hpp>

#include "util/LimitedTypeJson.h"

// Auto-generated JSON serialization

// Enum serialization (moved from LogicCalc.h to avoid json.hpp in headers)
NLOHMANN_JSON_SERIALIZE_ENUM(anet::vision::LogicType, {
                                                   {anet::vision::LogicType::INVALID, 0},
                                                   {anet::vision::LogicType::OR, 1},
                                                   {anet::vision::LogicType::AND, 2},
                                                   {anet::vision::LogicType::NOR, 3},
                                                   {anet::vision::LogicType::Equal, 11},
                                                   {anet::vision::LogicType::NEQ, 12},
                                                   {anet::vision::LogicType::Greater, 13},
                                                   {anet::vision::LogicType::GE, 14},
                                                   {anet::vision::LogicType::Less, 15},
                                                   {anet::vision::LogicType::LE, 16},
                                                   {anet::vision::LogicType::EMPTY, 21},
                                                   {anet::vision::LogicType::NonEmpty, 22},
                                                   {anet::vision::LogicType::Include, 31},
                                                   {anet::vision::LogicType::NonInclude, 32},
                                               })

namespace anet::vision {
void to_json(nlohmann::json& j, const LogicCalc& c) {
    j["type"] = c.type;
    if (!c.list.empty())
        j["list"] = c.list;
    if (!static_cast<const std::string&>(c.keyL).empty())
        j["keyL"] = c.keyL;
    if (!static_cast<const std::string&>(c.keyR).empty())
        j["keyR"] = c.keyR;
}

void from_json(const nlohmann::json& j, LogicCalc& c) {
    j.at("type").get_to(c.type);  // mandatory
    if (j.contains("list") && !j["list"].is_null())
        j.at("list").get_to(c.list);
    if (j.contains("keyL") && !j["keyL"].is_null())
        j.at("keyL").get_to(c.keyL);
    if (j.contains("keyR") && !j["keyR"].is_null())
        j.at("keyR").get_to(c.keyR);
}

}  // namespace anet::vision
