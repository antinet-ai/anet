// StreamViewerOverviewTypes.h — Private type definitions for StreamViewerOverview.
// Shared across StreamViewerOverview.cc, StreamViewerLiveData.cc, StreamViewerDraw.cc.

#pragma once

#include <map>
#include <utility>
#include <vector>

#include "flow/stream/StreamViewerOverview.h"
#include "media/Color.h"

struct anet::vision::StreamViewerOverview::AttrLines {
    anet::vision::media::Color color{200, 200, 200};
    int lineWidth{2};
    bool fine{false};  // target geometry omits the legacy dark halo
    std::vector<std::pair<anet::vision::util::Point, anet::vision::util::Point>> lines;
};

struct anet::vision::StreamViewerOverview::OverviewInfo {
    std::vector<anet::vision::StreamOverviewText> texts;
    std::map<uint32_t, anet::vision::StreamViewerOverview::AttrLines> attrLines;
};
