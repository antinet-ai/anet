#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/model/IModelService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockModelService : public anet::vision::service::IModelService {
public:
    MAKE_MOCK0(Init, void(), override);
    MAKE_MOCK0(GetModelPath, std::string(), override);
    MAKE_MOCK0(GetModelTemplatePath, std::string(), override);
    MAKE_MOCK0(GetModelComponentsJsonPath, std::string(), override);
    MAKE_MOCK1(ModelAdd, anet::vision::util::ErrorEnum(const std::string&), override);
    MAKE_MOCK1(ModelValid, bool(const std::string&), override);
    MAKE_MOCK2(ModelValid, bool(const std::string&, std::string&), override);
    MAKE_MOCK5(QueryModelInfo,
               std::vector<anet::vision::ModelInfo>(const std::string&, const std::string&, int, int, size_t&),
               override);
    MAKE_MOCK1(GetModelInfo, anet::vision::ModelInfo(const std::string&), override);
    MAKE_MOCK4(GetModelConfig, anet::vision::util::ErrorEnum(const std::string&, std::string&, bool&, std::string&),
               override);
    MAKE_MOCK2(SaveModelConfig, anet::vision::util::ErrorEnum(const std::string&, const std::string&), override);
    MAKE_MOCK0(GetModelComponents, std::vector<anet::vision::Model::MsgModelComponent>(), override);
    MAKE_MOCK1(DeleteModel, anet::vision::util::ErrorEnum(const std::string&), override);
    MAKE_MOCK4(UpdateModel,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, int, const std::string&),
               override);
    MAKE_MOCK6(QueryModels,
               void(const std::string&, const std::string&, int, int, int&,
                    std::vector<anet::vision::Model::MsgModel>&),
               override);
    MAKE_MOCK3(QueryAtomicModels,
               std::vector<anet::vision::Model::MsgAtomicModel>(const std::string&, const std::string&,
                                                         const std::string&),
               override);
    MAKE_MOCK4(ExportModelConfig,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&, std::string&, std::string&),
               override);
    MAKE_MOCK1(ImportModel, anet::vision::util::ErrorEnum(const std::string&), override);
    MAKE_MOCK10(AddAtomicModel,
                anet::vision::util::ErrorEnum(const std::string&, const std::string&, const std::string&,
                                       const std::string&, const std::vector<anet::vision::Model::BmodelFileInfo>&,
                                       const std::string&, const std::string&, const std::string&,
                                       const std::string&, const std::string&),
                override);
    MAKE_MOCK2(SetModelPathMapping, void(const std::string&, const std::string&), override);
    MAKE_MOCK1(GetModelPathMapping, std::string(const std::string&), override);
    MAKE_MOCK3(GetModelCfg, bool(const std::string&, std::string&, std::string&), override);
    MAKE_MOCK4(GetModelCfg, bool(const std::string&, std::string&, std::string&, std::string&), override);
};

}  // namespace anet::vision::test
