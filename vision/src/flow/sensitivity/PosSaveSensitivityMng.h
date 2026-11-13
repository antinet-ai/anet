#pragma once

#include <string>

#include "flow/action/ActionInstMngBase.h"
#include "flow/sensitivity/PosSaveSensitivity.h"

namespace anet::vision {
class PosSaveSensitivityMng : public VectorActionMng<PosSaveSensitivity> {
public:
    PosSaveSensitivityMng() : VectorActionMng("PosSaveSensitivityMng") {}
    ~PosSaveSensitivityMng() override = default;
};
}  // namespace anet::vision
