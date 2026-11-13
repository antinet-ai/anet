// Target selection optimization

#pragma once

#include <string>

#include "flow/action/ActionInstMngBase.h"
#include "flow/target/TargetChooseBest.h"

namespace anet::vision {
class TargetChooseBestMng : public SimpleMapActionMng<TargetChooseBest> {
public:
    TargetChooseBestMng() : SimpleMapActionMng("TargetChooseBestMng") {}
};
}  // namespace anet::vision
