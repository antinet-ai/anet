#include "nn/utils/tracker/abstract_tracker.h"

namespace anet::vision::nn {

AbstractTracker::AbstractTracker() {}

AbstractTracker::~AbstractTracker() {}

Status AbstractTracker::SetRegion(Rect2f& region_) {
    track_region = region_;
    return ANET_VISION_NN_OK;
}

Status AbstractTracker::GetRegion(Rect2f& region_) {
    region_ = track_region;
    return ANET_VISION_NN_OK;
}

Status AbstractTracker::SetTrackerConfig(TrackerConfig& c) {
    config = c;
    return ANET_VISION_NN_OK;
}

Status AbstractTracker::GetTrackerConfig(TrackerConfig& c) {
    c = config;
    return ANET_VISION_NN_OK;
}

}  // namespace anet::vision::nn