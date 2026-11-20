// DiscoveryCommandHandler.cc — Production multicast probe handler.

#include "service/detail/ServiceRegistry.h"
#include "service/network/impl/DeviceDiscoveryReceivePolicy.h"
#include "service/network/impl/DeviceDiscoveryServiceImpl.h"
#include "service/system/IDeviceHardware.h"
#include "util/Version.h"

namespace anet::vision::service {

void DeviceDiscoveryServiceImpl::HandleProbe(DiscoveryProbeRecv&& data) {
    const auto answer = detail::ProbeAnswer(data.reqId, interface_name_, interface_address_,
                                            ServiceRegistry::Instance().Get<IDeviceHardware>().GetDevModel(),
                                            util::GetAbbrVersion());
    SendMessage(answer.dump(), data.from);
}

}  // namespace anet::vision::service
