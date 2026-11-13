// AiTrackerTypes.h — Private type definitions for AiTracker class.
// Shared across AiTracker.cc and AiTrackerArea.cc.
// NOT part of the public API — do not include from outside this directory.

#pragma once

#include <map>
#include <queue>
#include <string>

#include "flow/track/AiTracker.h"

struct anet::vision::AiTracker::TrackIdLineArea {
    anet::vision::TargetPositionOnLineType target_pos_now{anet::vision::TargetPositionOnLineType::kUnknown};
    anet::vision::AiDetectRstEl det_el;
    anet::vision::TargetBreakLineType break_line_type{anet::vision::TargetBreakLineType::kNone};
};

struct anet::vision::AiTracker::TrackIdData {
    int track_id{-1};
    std::string track_id_info;
    bool detected{false};
    std::map<std::string, TrackIdLineArea> line_datas;
    anet::vision::AiDetectRstEl det_el;
    std::queue<float> hw_ratios;
};
