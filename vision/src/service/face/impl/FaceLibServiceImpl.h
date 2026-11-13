// FaceLibService implementation

#pragma once

#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>

#include "service/face/IFaceLibService.h"

namespace anet::vision {
class FaceFeatureExtractor;
class PersonImport;
class FaceManager;
}  // namespace anet::vision

namespace anet::vision::service {

class FaceLibServiceImpl : public IFaceLibService {
public:
    FaceLibServiceImpl();
    ~FaceLibServiceImpl() override;

    // ---- FaceManager: face lib management ----
    std::vector<anet::vision::FaceLibPtr> GetAllFaceLibs() override;
    size_t GetFaceLibMaxCount() const override;
    anet::vision::util::ErrorEnum AddFaceLib(anet::vision::FaceLibPtr faceLib) override;
    anet::vision::util::ErrorEnum UpdateFaceLib(const std::string& faceLibId,
                                         anet::vision::MsgBaseFaceLibInfo&& info) override;
    std::vector<anet::vision::MsgResultFaceLibInfo> RemoveFaceLib(
        const std::vector<std::string>& libIdList) override;
    std::vector<anet::vision::FaceLibPtr> GetFaceLibs(std::vector<std::string> libIds) const override;
    anet::vision::FaceLibPtr GetFaceLib(const std::string& libId) const override;
    anet::vision::FaceLibPtr CreateFaceLib(anet::vision::MsgBaseFaceLibInfo&& data, std::string& outId) override;

    // ---- FaceManager: person management ----
    bool IsValidSerialNumber(const std::string& personId, const std::string& serialNumber) override;
    anet::vision::PersonPtr GetPerson(const std::string& personId) const override;
    std::vector<anet::vision::PersonPtr> GetAllPerson() const override;
    void AddPerson(anet::vision::FaceLibPtr faceLib, anet::vision::PersonPtr spPerson) override;
    void UpdatePerson(std::vector<anet::vision::FaceLibPtr> faceLibList, anet::vision::PersonPtr spPerson) override;
    std::string SetQueryCond(const anet::vision::MsgQueryFacesR& queryCond) override;
    anet::vision::util::ErrorEnum RemoveAllPerson(const std::string& faceLibId) override;
    std::vector<anet::vision::MsgResultInfo> RemovePerson(anet::vision::FaceLibPtr faceLib,
                                                   const std::vector<std::string>& personIdList) override;

    // ---- Person factory & mutation (IPersonRepo extensions) ----
    anet::vision::PersonPtr CreatePerson() override;
    std::string GetPersonId(const anet::vision::PersonPtr& person) const override;
    size_t GetPersonPictureCount(const anet::vision::PersonPtr& person) const override;
    int64_t GetPersonCreateTime(const anet::vision::PersonPtr& person) const override;
    std::vector<anet::vision::FacePicPtr> GetPersonPictures(const anet::vision::PersonPtr& person) const override;
    bool IsPersonInFaceLibs(const anet::vision::PersonPtr& person,
                            const std::vector<std::string>& libIds) const override;
    void UpdatePersonMetadata(anet::vision::PersonPtr person, const std::string& name,
                              const std::string& serialNumber, int64_t updateTime,
                              int64_t createTime) override;
    void AddPersonPicture(anet::vision::PersonPtr person, anet::vision::FacePicPtr pic) override;
    void RemovePersonPicture(anet::vision::PersonPtr person, const std::string& picId) override;
    anet::vision::FacePicPtr CreateFacePic(const std::string& id, const std::string& path,
                                    const anet::vision::AiFeature& feature) override;

    // ---- Face feature ----
    anet::vision::util::ErrorEnum ExtractFaceFeature(VideoFramePtr& image, float quality, anet::vision::AiFeature& feature,
                                              VideoFramePtr& cutImage) override;
    float CalculateFaceScore(const anet::vision::AiFeature& f1, const anet::vision::AiFeature& f2) override;
    float GetFaceScore(float distance) override;
    bool FaceCompare(std::vector<std::string> sets, anet::vision::AiFeature& feature,
                     anet::vision::AiDetectMatchHighScoreInfo& info, float param_limit_score) override;
    void LoadFaceData() override;
    void ReleaseFaceModels() override;

    // ---- Person import ----
    void Stop() override;
    void ImportFile(const std::string& filePath, const std::string& faceLibId) override;
    std::pair<int, int> GetImportStatus() const override;
    bool ImportComplete() const override;
    int GetImportTotalCount() const override;
    std::string GetImportFailedUrl() const override;

private:
    class OperationGuard {
    public:
        explicit OperationGuard(FaceLibServiceImpl& owner);
        ~OperationGuard();

        OperationGuard(const OperationGuard&)            = delete;
        OperationGuard& operator=(const OperationGuard&) = delete;

        explicit operator bool() const noexcept;

    private:
        FaceLibServiceImpl* owner_;
    };

    std::shared_ptr<anet::vision::FaceFeatureExtractor> EnsureFaceFeature();
    void EndOperation() noexcept;
    void StopImpl();

    std::mutex stop_mutex_;
    std::mutex operation_mutex_;
    std::condition_variable operation_cv_;
    bool stopped_{false};
    size_t active_operations_{0};
    std::mutex face_feature_mutex_;
    std::shared_ptr<anet::vision::FaceFeatureExtractor> face_feature_;
    std::unique_ptr<anet::vision::PersonImport> person_import_;
    std::unique_ptr<anet::vision::FaceManager> face_manager_;
};

}  // namespace anet::vision::service
