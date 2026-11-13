#pragma once

#include <string>

#include "flow/action/ActionInstMngBase.h"
#include "flow/sensitivity/Sensitivity.h"

namespace anet::vision {
class SensitivityMng : public VectorActionMng<Sensitivity> {
public:
    SensitivityMng() : VectorActionMng("SensitivityMng") {}
};
}  // namespace anet::vision
