#pragma once
// clang-format off
#include "catch_amalgamated.hpp"
#include "catch2/trompeloeil.hpp"
// clang-format on
#include "flow/common/AlgDataUnit.h"
#include "service/media/ILiveStreamService.h"
#include "trompeloeil.hpp"
#include "util/PathUtil.h"

namespace anet::vision::test {

class MockLiveStreamService : public anet::vision::service::ILiveStreamService {
public:
    MAKE_MOCK0(Stop, void(), override);
    MAKE_MOCK3(ViewerCreate,
               anet::vision::util::ErrorEnum(const std::string&, const std::string&,
                                      anet::vision::LiveStream::LiveStreamInfo&),
               override);
    MAKE_MOCK2(ViewerDelete, bool(const std::string&, const std::string&), override);
    MAKE_MOCK2(ViewerHeartBeat, anet::vision::util::ErrorEnum(const std::string&, const std::string&), override);
    MAKE_MOCK1(SetViewCounts, void(int), override);
};

}  // namespace anet::vision::test
