#pragma once

#include <functional>
#include <string>

namespace anet::vision::app {

using EventSink = std::function<void(const std::string& json)>;

void SwDevicePreInit();
void SwDeviceInit(EventSink event_sink);
void SwDeviceDestroy();

}  // namespace anet::vision::app
