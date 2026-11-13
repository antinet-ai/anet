#include "util/dto/PictureWorkflow.h"
// ActionServiceImpl — ActionService implementation — manages video & picture algorithm orchestrations

#include <shared_mutex>

#include "service/algorithm/impl/ActionServiceImpl.h"
#include "util/JsonStructUtil.h"
#include "util/Keys.h"
#include "util/Log.h"
#include "util/SafeParse.h"
#include "util/StringUtil.h"
#include "util/dto/ActionCodes.h"

namespace anet::vision::service {

// =============================================================================
// Construction / Destruction
// =============================================================================

ActionServiceImpl::ActionServiceImpl() {
    LOG_INFO("{}", "ActionServiceImpl Init");
}

ActionServiceImpl::~ActionServiceImpl() {
    LOG_INFO("{}", "ActionServiceImpl Delete");
}

// =============================================================================
// Unified helpers (shared by video and picture paths)
// =============================================================================

void ActionServiceImpl::ExpandLogicValues(anet::vision::LogicCalc& logic) {
    auto key_ls = anet::vision::util::Split(logic.keyL.ToRefString(), ".");
    logic.keyLElements.assign(key_ls.begin(), key_ls.end());

    auto key_rs = anet::vision::util::Split(logic.keyR.ToRefString(), ".");
    logic.keyRElements.assign(key_rs.begin(), key_rs.end());

    for (auto& child : logic.list) {
        ExpandLogicValues(child);
    }
}

void ActionServiceImpl::ExtractAtomAlgParams(anet::vision::ActionNode& action, bool full_compat) {
    for (auto& param : action.configObject.params) {
        const std::string key = std::string(anet::vision::util::Trim(param.key.ToString()));

        if (anet::vision::key::FPS == key) {
            action.initFps = anet::vision::util::ParseFloat(param.value.ToString());
            continue;
        }

        bool is_atom_code_key = false;
        if (full_compat) {
            // Video path: handle multiple legacy key name aliases for atomicCode
            is_atom_code_key = (key == anet::vision::key::ATOM_CODE) || (key == "atomCode") ||
                               (key == "atomic_code") || (key == "atomiccode") || (key == "modelCode") ||
                               (key == "algorithm_code") ||
                               (key.size() > 10 && key.rfind(".atomicCode") == key.size() - 11);
        } else {
            // Picture path: only canonical key
            is_atom_code_key = (key == anet::vision::key::ATOM_CODE);
        }

        if (is_atom_code_key) {
            action.atomAlgName = param.value.ToString();
            action.atomicCode  = param.value.ToString();
        }
    }
}

anet::vision::ActionAlgPtr ActionServiceImpl::FindByCodeVersion(
    std::shared_mutex& mtx, const std::map<std::string, anet::vision::ActionAlgPtr>& algs, const std::string& code,
    const std::string& version) {
    if (code.empty()) {
        return nullptr;
    }
    std::shared_lock<std::shared_mutex> lock(mtx);
    auto it = algs.find(code + version);
    return (it != algs.end()) ? it->second : nullptr;
}

anet::vision::ActionAlgPtr ActionServiceImpl::FindByCode(std::shared_mutex& mtx,
                                                  const std::map<std::string, anet::vision::ActionAlgPtr>& algs,
                                                  const std::string& code) {
    if (code.empty()) {
        return nullptr;
    }
    std::shared_lock<std::shared_mutex> lock(mtx);
    for (const auto& [map_key, alg] : algs) {
        if (alg && alg->algorithmCode == code) {
            return alg;
        }
    }
    return nullptr;
}

bool ActionServiceImpl::DoUpdateActionAlg(anet::vision::ActionAlg& action_alg_in, std::shared_mutex& mtx,
                                          std::map<std::string, anet::vision::ActionAlgPtr>& algs,
                                          const ActionPredicate& needs_atom_params,
                                          const LogicPredicate& needs_logic_expand,
                                          bool full_compat_atom_keys, const char* log_tag) {
    constexpr float kMaxFpsSentinel = 999999.0f;
    float min_fps                   = kMaxFpsSentinel;
    bool have_min_fps               = false;

    anet::vision::ActionAlgPtr alg_new = std::make_shared<anet::vision::ActionAlg>(action_alg_in);

    // Sort workflow by dependency chain
    std::string workflowError;
    if (!full_compat_atom_keys && !OrderWorkflow(alg_new->workFlow, workflowError)) {
        LOG_WARN("Invalid workflow: {}", workflowError);
        return false;
    }

    for (auto& action : alg_new->workFlow) {
        if (needs_logic_expand(action.actionId)) {
            ExpandLogicValues(action.configObject.condition);
        } else if (needs_atom_params(action.actionId)) {
            ExtractAtomAlgParams(action, full_compat_atom_keys);
        }

        if ((action.initFps > 0) && (action.initFps < min_fps)) {
            min_fps      = action.initFps;
            have_min_fps = true;
        }
    }

    if (have_min_fps) {
        alg_new->algorithmMinFps = min_fps;
    }

    // Evict stale versions and insert/replace
    const auto map_key = alg_new->algorithmCode + alg_new->algorithmUpdateTime;

    std::lock_guard<std::shared_mutex> lock(mtx);
    for (auto it = algs.begin(); it != algs.end();) {
        if (it->second && it->second->algorithmCode == alg_new->algorithmCode) {
            if (it->second->algorithmUpdateTime != alg_new->algorithmUpdateTime) {
                LOG_INFO("{} Delete Old Alg:{} version {}", log_tag, alg_new->algorithmCode,
                         it->second->algorithmUpdateTime);
                it = algs.erase(it);
                continue;
            }
        }
        ++it;
    }

    auto existing = algs[map_key];
    algs[map_key] = alg_new;

    if (!existing) {
        LOG_INFO("{} New Alg:{} version {}", log_tag, alg_new->algorithmCode, alg_new->algorithmUpdateTime);
    } else {
        LOG_INFO("{} Replace Alg:{} version {}", log_tag, alg_new->algorithmCode,
                 alg_new->algorithmUpdateTime);
    }

    return true;
}

bool ActionServiceImpl::DoUpdateActionAlgFromJson(std::string& action_alg_json,
                                                  std::function<bool(anet::vision::ActionAlg&)> updater) {
    if (action_alg_json.empty()) {
        LOG_WARN("{}", "Input anet::vision::util::String Is Empty");
        return false;
    }

    anet::vision::ActionAlg action_alg;
    if (!anet::vision::util::DecodeJson(action_alg_json, action_alg)) {
        LOG_WARN("{}", "Json Dec For Action Failed");
        return false;
    }

    return updater(action_alg);
}

// =============================================================================
// Video algorithm orchestration
// =============================================================================

anet::vision::ActionAlgPtr ActionServiceImpl::GetActionAlg(const std::string& code, const std::string& version) {
    return FindByCodeVersion(video_mtx_, video_algs_, code, version);
}

anet::vision::ActionAlgPtr ActionServiceImpl::GetActionAlgByCode(const std::string& code) {
    return FindByCode(video_mtx_, video_algs_, code);
}

bool ActionServiceImpl::UpdateActionAlg(anet::vision::ActionAlg& actionAlg) {
    // Video action codes that need logic expansion
    auto needs_logic = [](const std::string& id) {
        return (id == anet::vision::BALogicalJudgment_Code) || (id == anet::vision::BAActionBranch_Code);
    };

    // Video action codes that need atomic parameter extraction
    auto needs_atom = [](const std::string& id) {
        return (id == anet::vision::AADetect_Code) || (id == anet::vision::AATrack_Code) ||
               (id == anet::vision::AAClassify_Code) || (id == anet::vision::AAClassifyGroup_Code) ||
               (id == anet::vision::AAClassifyArea_Code) || (id == anet::vision::AAClassifyAttr_Code) ||
               (id == anet::vision::AAClassifyMultPic_Code) || (id == anet::vision::AALandmark_Code) ||
               (id == anet::vision::AARecognizer_Code) || (id == anet::vision::AAPersonFace_Code) ||
               (id == anet::vision::AAFilter_Code) || (id == anet::vision::BAFilterLogic_Code) ||
               (id == anet::vision::BASensitivity_Code) || (id == anet::vision::BAFixCountSensitivity_Code) ||
               (id == anet::vision::AACluster_Code) || (id == anet::vision::AAFightClassify_Code) ||
               (id == anet::vision::BATaskCollect_Code) || (id == anet::vision::AAVideoDiagnosis_Code) ||
               (id == anet::vision::AAOcr_Code) || (id == anet::vision::AAIrCheck_Code) ||
               (id == anet::vision::DADinoDetect_Code) || (id == anet::vision::DASam2Segment_Code) ||
               (id == anet::vision::DAQwen3VL_Code);
    };

    return DoUpdateActionAlg(actionAlg, video_mtx_, video_algs_, needs_atom, needs_logic,
                             /*full_compat_atom_keys=*/true, "[Video]");
}

bool ActionServiceImpl::UpdateActionAlg(std::string& actionAlgJson) {
    return DoUpdateActionAlgFromJson(actionAlgJson,
                                     [this](anet::vision::ActionAlg& alg) { return UpdateActionAlg(alg); });
}

// =============================================================================
// Picture algorithm orchestration
// =============================================================================

anet::vision::ActionAlgPtr ActionServiceImpl::GetPicActionAlg(const std::string& code, const std::string& version) {
    return FindByCodeVersion(pic_mtx_, pic_algs_, code, version);
}

anet::vision::ActionAlgPtr ActionServiceImpl::GetPicActionAlgByCode(const std::string& code) {
    return FindByCode(pic_mtx_, pic_algs_, code);
}

bool ActionServiceImpl::UpdatePicActionAlg(anet::vision::ActionAlg& actionAlg) {
    // Picture action codes that need logic expansion
    auto needs_logic = [](const std::string& id) { return id == anet::vision::PALogicalJudgment_Code; };

    // Picture action codes that need atomic parameter extraction
    auto needs_atom = [](const std::string& id) {
        return (id == anet::vision::PAOcr_Code) || (id == anet::vision::PAMatch_Code) || (id == anet::vision::PADetect_Code) ||
               (id == anet::vision::PAClassify_Code) || (id == anet::vision::PALandmark_Code) ||
               (id == anet::vision::PARecognizer_Code) || (id == anet::vision::PDADino_Code) ||
               (id == anet::vision::PDASam_Code) || (id == anet::vision::PDAQwen3VL_Code);
    };

    return DoUpdateActionAlg(actionAlg, pic_mtx_, pic_algs_, needs_atom, needs_logic,
                             /*full_compat_atom_keys=*/false, "[Picture]");
}

bool ActionServiceImpl::UpdatePicActionAlg(std::string& actionAlgJson) {
    return DoUpdateActionAlgFromJson(actionAlgJson,
                                     [this](anet::vision::ActionAlg& alg) { return UpdatePicActionAlg(alg); });
}

}  // namespace anet::vision::service
