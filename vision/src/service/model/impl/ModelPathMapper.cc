#include "service/model/impl/ModelPathMapper.h"

#include "util/HandedModels.h"
#include "util/Log.h"

namespace anet::vision::service {

bool ModelPathMapper::GetModelCfg(const std::string& algCode, std::string& cfgPath, std::string& modelPath) {
    const auto handed = util::HandedModels::Current();
    const auto* model = handed->Find(algCode);
    if (model == nullptr) {
        LOG_WARN("No active vision bundle has the algorithm code {}", algCode);
        return false;
    }
    cfgPath   = model->config.Path();
    modelPath = model->model.Path();
    return true;
}

}  // namespace anet::vision::service
