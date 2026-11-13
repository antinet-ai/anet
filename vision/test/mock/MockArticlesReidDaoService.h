#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/face/IArticlesReidDaoService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockArticlesReidDaoService : public anet::vision::service::IArticlesReidDaoService {
public:
    MAKE_MOCK0(Begin, void(), override);
    MAKE_MOCK0(Commit, void(), override);
    MAKE_MOCK0(Rollback, void(), override);
    MAKE_MOCK1(AddArticlesReidLib, bool(const anet::vision::db::LibInfo&), override);
    MAKE_MOCK1(UpdateArticlesReidLib, bool(const anet::vision::db::LibInfo&), override);
    MAKE_MOCK1(RemoveArticlesReidLib, bool(const std::string&), override);
    MAKE_MOCK1(ClearArticlesReidLib, bool(const std::string&), override);
    MAKE_MOCK0(GetAllArticlesReidLibs, std::vector<std::string>(), override);
    MAKE_MOCK4(AddArticlesReid,
               bool(const std::string&, const std::string&, const std::string&, const std::vector<float>&),
               override);
    MAKE_MOCK1(RemoveArticlesReid, bool(const std::string&), override);
    MAKE_MOCK1(QueryThingsLib, anet::vision::db::ThingsLibQueryResult(const anet::vision::db::ThingsLibQueryCondition&),
               override);
    MAKE_MOCK1(QueryThings, anet::vision::db::ThingsQueryResult(const anet::vision::db::ThingsQueryCondition&), override);
};

}  // namespace anet::vision::test
