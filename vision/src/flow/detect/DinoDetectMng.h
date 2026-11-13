#pragma once

#include "flow/action/ActionInstMngBase.h"
#include "flow/detect/DinoDetector.h"

namespace anet::vision {
class DinoDetectMng : public MultiChannelActionMng<DinoDetector> {
public:
    DinoDetectMng() : MultiChannelActionMng("DinoDetectMng") {}
};
}  // namespace anet::vision
