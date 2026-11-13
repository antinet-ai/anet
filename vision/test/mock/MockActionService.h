#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/algorithm/IActionService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockActionService : public anet::vision::service::IActionService {
public:
    MAKE_MOCK2(GetActionAlg, anet::vision::ActionAlgPtr(const std::string&, const std::string&), override);
    MAKE_MOCK1(GetActionAlgByCode, anet::vision::ActionAlgPtr(const std::string&), override);
    MAKE_MOCK1(UpdateActionAlg1, bool(std::string&));
    bool UpdateActionAlg(std::string& s) override {
        return UpdateActionAlg1(s);
    }
    MAKE_MOCK1(UpdateActionAlg2, bool(anet::vision::ActionAlg&));
    bool UpdateActionAlg(anet::vision::ActionAlg& a) override {
        return UpdateActionAlg2(a);
    }
    MAKE_MOCK2(GetPicActionAlg, anet::vision::ActionAlgPtr(const std::string&, const std::string&), override);
    MAKE_MOCK1(GetPicActionAlgByCode, anet::vision::ActionAlgPtr(const std::string&), override);
    MAKE_MOCK1(UpdatePicActionAlg1, bool(std::string&));
    bool UpdatePicActionAlg(std::string& s) override {
        return UpdatePicActionAlg1(s);
    }
    MAKE_MOCK1(UpdatePicActionAlg2, bool(anet::vision::ActionAlg&));
    bool UpdatePicActionAlg(anet::vision::ActionAlg& a) override {
        return UpdatePicActionAlg2(a);
    }
};

}  // namespace anet::vision::test
