#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>

// Forward declarations — full definitions in flow/task/PTaskBase.h (included in .cc)
namespace anet::vision {
class PTaskBase;
class PTaskElement;
using PTaskElementPtr = std::shared_ptr<PTaskElement>;
}  // namespace anet::vision

#include "service/media/IPicTaskService.h"

namespace anet::vision::service {

class PicTaskServiceImpl : public IPicTaskService {
public:
    PicTaskServiceImpl();
    ~PicTaskServiceImpl() override;

    anet::vision::util::ErrorEnum TaskCreate(const std::string& taskId, anet::vision::ActionAlgPtr actionAlg) override;
    anet::vision::util::ErrorEnum TaskDelete(const std::string& taskId) override;
    bool TaskStart(const std::string& taskId) override;

    void TaskDeleteAll() override;
    void UpdateCheckSum(const std::string& nodeAlgorithmCheckSum) override;
    std::string GetCheckSum() override;

    anet::vision::util::ErrorEnum DetectPic(const std::string& taskId, anet::vision::MsgPTaskDetectPicRecv& data,
                                     anet::vision::MsgPTaskDetectPicSend& retData) override;

    anet::vision::MsgPTaskCreateSend ProcessPTaskCreate(anet::vision::MsgPTaskCreateRecv& data,
                                                 std::error_condition& errc) override;
    anet::vision::MsgPTaskCancleSend ProcessPTaskCancel(anet::vision::MsgPTaskCancleRecv& data,
                                                 std::error_condition& errc) override;
    anet::vision::MsgDetectSend ProcessDetectGroup(anet::vision::MsgDetectRecv& data, std::error_condition& errc) override;

    std::vector<std::string> QueryTasks(bool started = false) override;
    std::vector<std::string> QueryRealTasks(bool started = false) override;

    bool SetTaskParam(const std::string& taskId, anet::vision::MsgTaskConfig& param) override;
    bool GetTaskParam(const std::string& taskId, anet::vision::MsgTaskConfig& param) override;

    std::vector<anet::vision::PTaskStatus> GetTaskStatus(unsigned int durationSec = 30) override;

    bool TasksHaveChange(const std::string& nodeAlgorithmCheckSum) override;
    size_t TaskCount() override;

private:
    std::string GetRealTask(const std::string& taskId);
    void DestroyTask(const anet::vision::PTaskElementPtr& task) noexcept;
    void DeleteAllTasksImpl();

    std::shared_mutex mtx_;
    std::mutex shutdown_mtx_;
    std::unique_ptr<anet::vision::PTaskBase> task_base_;
    std::string node_algorithm_check_sum_;
    std::map<std::string, anet::vision::PTaskElementPtr> tasks_;
    bool stopping_{false};
};

}  // namespace anet::vision::service
