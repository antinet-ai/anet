#pragma once

#include "network/channel/LiveViews.h"

namespace anet::vision::app {

/// The channel's live views over the live-stream service (specs/0043).
class ServiceLiveViews : public network::channel::ILiveViews {
public:
    network::channel::LiveStart Watch(const std::string& channel, const std::string& algorithm,
                                      const std::shared_ptr<LiveFlvReader>& reader,
                                      std::string& failure) override;

    void Unwatch(const std::string& channel, const std::string& algorithm,
                 const std::shared_ptr<LiveFlvReader>& reader) override;
};

}  // namespace anet::vision::app
