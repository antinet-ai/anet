// Linkage service implementation — manages alarm output device
// strategies with async alarm dispatch.

#pragma once

#include <mutex>
#include <nlohmann/json_fwd.hpp>
#include <shared_mutex>
#include <string>
#include <vector>

#include "linkage/LinkAgeBaseCommon.h"
#include "linkage/LinkAgeTask.h"
#include "service/infra/ILinkageService.h"
#include "util/AsyncQueue.h"

namespace anet::vision {
struct LinkageAlarm {
    std::string channel_id;
    std::string alg_id;
};

struct LinkageStrategyConfigUnit {
    bool is_open{true};  // Enabled on creation
    std::string strategy_id;
    std::string name;
    int64_t timestamp{0};
    int64_t create_timestamp{0};

    anet::vision::linkage::LinkageStrategyWorkflow
        strategy;  // Parsed strategy content (not persisted; saved separately on dispatch)
    anet::vision::linkage::LinkAgeTaskPtr task{nullptr};  // Strategy task
    friend void to_json(nlohmann::json& j, const LinkageStrategyConfigUnit& v);
    friend void from_json(const nlohmann::json& j, LinkageStrategyConfigUnit& v);
};

struct LinkageStrategyConfig {
    std::vector<LinkageStrategyConfigUnit> strategies;
    friend void to_json(nlohmann::json& j, const LinkageStrategyConfig& v);
    friend void from_json(const nlohmann::json& j, LinkageStrategyConfig& v);
};
}  // namespace anet::vision

namespace anet::vision::service {

class LinkageServiceImpl : public ILinkageService {
public:
    LinkageServiceImpl();
    ~LinkageServiceImpl() override;

    void Stop() override;

    anet::vision::util::ErrorEnum Add(const std::string& name, const std::string& work_flow,
                               std::string& id) override;
    anet::vision::util::ErrorEnum Delete(std::string& id) override;
    anet::vision::util::ErrorEnum Update(const std::string& name, const std::string& id,
                                  const std::string& work_flow) override;
    std::vector<anet::vision::LinkageStrategyOutputUnit> Query(int page_num, int page_size, const std::string& name,
                                                        size_t& total) override;
    anet::vision::util::ErrorEnum Switch(std::string& id, bool enable) override;
    bool ReadSupportedStorage(int& total_size, std::vector<anet::vision::StorageList>& vec_data) override;

    bool IsAudioDeviceInUse(const std::string& audio_device_id) override;
    bool IsAudioFileInUse(const std::string& audio_file_id) override;

    bool Alarm(const std::string& channel_id, const std::string& alg_id) override;

private:
    void LoadConfig();
    bool LoadSupportedStorageFromJson(const std::string& file_path);
    bool SaveConfig(const anet::vision::LinkageStrategyConfig& config);
    bool SaveStrategy(const std::string& id, const std::string& linkage_strategy);
    bool RmvStrategy(const std::string& id);
    std::string ReadStrategy(const std::string& id);

    anet::vision::linkage::LinkAgeTaskPtr MakeTask(const std::string& name,
                                            anet::vision::linkage::LinkageStrategyWorkflow& strategy);
    bool ValidateWorkflow(const anet::vision::linkage::LinkageStrategyWorkflow& strategy) const;

    void DoAlarm(const std::string& channel_id, const std::string& alg_id);

    mutable std::shared_mutex mtx_;
    std::string conf_file_path_{"linkAge"};
    std::string conf_file_name_{"linkAgeList.json"};
    std::shared_ptr<anet::vision::linkage::AlarmOutputController> alarm_outputs_;
    anet::vision::LinkageStrategyConfig config_;
    std::vector<anet::vision::StorageList> support_storages_;

    anet::vision::AsyncQueue<anet::vision::LinkageAlarm> async_queue_;
    std::mutex lifecycle_mtx_;
    bool stopped_{false};
};

}  // namespace anet::vision::service
