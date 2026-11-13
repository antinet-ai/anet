#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/algorithm/IAlgorithmService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockAlgorithmService : public anet::vision::service::IAlgorithmService {
public:
    MAKE_MOCK0(Init, void(), override);
    MAKE_MOCK1(Add, anet::vision::util::ErrorEnum(const std::string&), override);
    MAKE_MOCK1(Add, anet::vision::util::ErrorEnum(const anet::vision::service::algorithm::AlgorithmPacketInfo&), override);
    MAKE_MOCK6(AddFromJson,
               anet::vision::util::ErrorEnum(const std::string&, int, int, const std::string&, const std::string&,
                                      const std::string&),
               override);
    MAKE_MOCK1(LayoutSave, anet::vision::util::ErrorEnum(const anet::vision::service::algorithm::LayoutSaveReq&), override);
    MAKE_MOCK3(GetLayoutDetail,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&,
                                      anet::vision::service::algorithm::LayoutDetailResult&),
               override);
    MAKE_MOCK4(GetLayoutList,
               anet::vision::util::ErrorEnum(const std::string&, int, const std::string&,
                                      anet::vision::service::algorithm::LayoutListResult&),
               override);
    MAKE_MOCK6(LayoutExportSingle,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, const std::string&,
                                      const std::string&, const std::string&,
                                      anet::vision::service::algorithm::LayoutExportResult&),
               override);
    MAKE_MOCK6(LayoutExportAll,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, const std::string&,
                                      const std::string&, const std::vector<std::string>&,
                                      anet::vision::service::algorithm::LayoutExportResult&),
               override);
    MAKE_MOCK3(GetAtomicActionList,
               anet::vision::util::ErrorEnum(int, const std::string&,
                                      anet::vision::service::algorithm::AtomicActionListResult&),
               override);
    MAKE_MOCK1(Delete, anet::vision::util::ErrorEnum(const std::string&), override);
    MAKE_MOCK4(Update,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, int, const std::string&),
               override);
    MAKE_MOCK8(Query,
               std::vector<anet::vision::service::algorithm::AlgorithmPacketInfo>(
                   const std::string&, const std::string&, const std::string&, const std::string&,
                   const std::string&, int, int, size_t&),
               override);
    MAKE_MOCK1(GetAlgorithm, anet::vision::ActionAlgPtr(const std::string&), override);
    MAKE_MOCK1(GetAlgorithmName, std::string(const std::string&), override);
    MAKE_MOCK1(GetMetaData, std::string(const std::string&), override);
    MAKE_MOCK1(GetAlgorithmsByModelId, std::vector<std::string>(const std::string&), override);
    MAKE_MOCK1(ReloadAlgorithmFromFile, anet::vision::util::ErrorEnum(const std::string&), override);
    MAKE_MOCK0(GetAlgorithmPath, std::string(), override);
    MAKE_MOCK0(GetActionsJsonPath, std::string(), override);
    MAKE_MOCK0(GetPassFlowAlgorithms, std::vector<anet::vision::service::algorithm::AlgorithmLocalInfo>(), override);
};

}  // namespace anet::vision::test
