#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/face/IFaceLibService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockFaceLibService : public anet::vision::service::IFaceLibService {
public:
    // IFaceLibRepo
    MAKE_MOCK0(GetAllFaceLibs, std::vector<anet::vision::FaceLibPtr>(), override);
    MAKE_CONST_MOCK0(GetFaceLibMaxCount, size_t(), override);
    MAKE_MOCK1(AddFaceLib, anet::vision::util::ErrorEnum(anet::vision::FaceLibPtr), override);
    MAKE_MOCK2(UpdateFaceLib, anet::vision::util::ErrorEnum(const std::string&, anet::vision::MsgBaseFaceLibInfo&&),
               override);
    MAKE_MOCK1(RemoveFaceLib, std::vector<anet::vision::MsgResultFaceLibInfo>(const std::vector<std::string>&),
               override);
    MAKE_CONST_MOCK1(GetFaceLibs, std::vector<anet::vision::FaceLibPtr>(std::vector<std::string>), override);
    MAKE_CONST_MOCK1(GetFaceLib, anet::vision::FaceLibPtr(const std::string&), override);
    MAKE_MOCK2(CreateFaceLib, anet::vision::FaceLibPtr(anet::vision::MsgBaseFaceLibInfo&&, std::string&), override);
    // IPersonRepo
    MAKE_MOCK2(IsValidSerialNumber, bool(const std::string&, const std::string&), override);
    MAKE_CONST_MOCK1(GetPerson, anet::vision::PersonPtr(const std::string&), override);
    MAKE_CONST_MOCK0(GetAllPerson, std::vector<anet::vision::PersonPtr>(), override);
    MAKE_MOCK2(AddPerson, void(anet::vision::FaceLibPtr, anet::vision::PersonPtr), override);
    MAKE_MOCK2(UpdatePerson, void(std::vector<anet::vision::FaceLibPtr>, anet::vision::PersonPtr), override);
    MAKE_MOCK1(RemoveAllPerson, anet::vision::util::ErrorEnum(const std::string&), override);
    MAKE_MOCK2(RemovePerson,
               std::vector<anet::vision::MsgResultInfo>(anet::vision::FaceLibPtr, const std::vector<std::string>&),
               override);
    MAKE_MOCK0(CreatePerson, anet::vision::PersonPtr(), override);
    MAKE_CONST_MOCK1(GetPersonId, std::string(const anet::vision::PersonPtr&), override);
    MAKE_CONST_MOCK1(GetPersonPictureCount, size_t(const anet::vision::PersonPtr&), override);
    MAKE_CONST_MOCK1(GetPersonCreateTime, int64_t(const anet::vision::PersonPtr&), override);
    MAKE_CONST_MOCK1(GetPersonPictures, std::vector<anet::vision::FacePicPtr>(const anet::vision::PersonPtr&), override);
    MAKE_CONST_MOCK2(IsPersonInFaceLibs, bool(const anet::vision::PersonPtr&, const std::vector<std::string>&),
                     override);
    MAKE_MOCK5(UpdatePersonMetadata,
               void(anet::vision::PersonPtr, const std::string&, const std::string&, int64_t, int64_t), override);
    MAKE_MOCK2(AddPersonPicture, void(anet::vision::PersonPtr, anet::vision::FacePicPtr), override);
    MAKE_MOCK2(RemovePersonPicture, void(anet::vision::PersonPtr, const std::string&), override);
    MAKE_MOCK3(CreateFacePic,
               anet::vision::FacePicPtr(const std::string&, const std::string&, const anet::vision::AiFeature&), override);
    // IFaceFeature
    MAKE_MOCK4(ExtractFaceFeature,
               anet::vision::util::ErrorEnum(VideoFramePtr&, float, anet::vision::AiFeature&, VideoFramePtr&), override);
    MAKE_MOCK2(CalculateFaceScore, float(const anet::vision::AiFeature&, const anet::vision::AiFeature&), override);
    MAKE_MOCK1(GetFaceScore, float(float), override);
    MAKE_MOCK4(FaceCompare,
               bool(std::vector<std::string>, anet::vision::AiFeature&, anet::vision::AiDetectMatchHighScoreInfo&, float),
               override);
    MAKE_MOCK0(LoadFaceData, void(), override);
    MAKE_MOCK0(ReleaseFaceModels, void(), override);
    // IFaceImport
    MAKE_MOCK0(Stop, void(), override);
    MAKE_MOCK2(ImportFile, void(const std::string&, const std::string&), override);
    MAKE_CONST_MOCK0(GetImportStatus, (std::pair<int, int>)(), override);
    MAKE_CONST_MOCK0(ImportComplete, bool(), override);
    MAKE_CONST_MOCK0(GetImportTotalCount, int(), override);
    MAKE_CONST_MOCK0(GetImportFailedUrl, std::string(), override);
    // IFaceLibService own method
    MAKE_MOCK1(SetQueryCond, std::string(const anet::vision::MsgQueryFacesR&), override);
};

}  // namespace anet::vision::test
