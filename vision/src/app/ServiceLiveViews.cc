#include "app/ServiceLiveViews.h"

#include "service/detail/ServiceRegistry.h"
#include "service/media/ILiveStreamService.h"
#include "util/ErrorCode.h"

namespace anet::vision::app {

network::channel::LiveStart ServiceLiveViews::Watch(const std::string& channel, const std::string& algorithm,
                                                    const std::shared_ptr<LiveFlvReader>& reader,
                                                    std::string& failure) {
    const auto result = service::ServiceRegistry::Instance().Get<service::ILiveStreamService>().Watch(
        channel, algorithm, reader);
    switch (result) {
        case util::ErrorEnum::Success:
            return network::channel::LiveStart::kStarted;
        case util::ErrorEnum::CameraNotExist:
        case util::ErrorEnum::TaskNotExist:
        case util::ErrorEnum::ActionStop:
            return network::channel::LiveStart::kUnknown;
        case util::ErrorEnum::EncodeFailed:
            return network::channel::LiveStart::kBusy;
        default:
            failure = util::ErrorEnumName(result);
            return network::channel::LiveStart::kFailed;
    }
}

void ServiceLiveViews::Unwatch(const std::string& channel, const std::string& algorithm,
                               const std::shared_ptr<LiveFlvReader>& reader) {
    service::ServiceRegistry::Instance().Get<service::ILiveStreamService>().Unwatch(channel, algorithm,
                                                                                    reader);
}

}  // namespace anet::vision::app
