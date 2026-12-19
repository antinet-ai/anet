#ifndef _GST_ANET_ACCEL_EVENTS_HPP_
#define _GST_ANET_ACCEL_EVENTS_HPP_

#include "anet_accel/anet_accel_rt.h"
#include "anet_accel/expected.hpp"
#include "include/anet_accel_gst.h"

#include <vector>

using namespace anet_accel_rt;

struct anet_accel_format_with_name_t {
    anet_accel_format_t format;
    char name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
};

// Event to set the output format of the output layers.
// This event should be sent before the pipeline changes from READY to PAUSED.
struct AnetAccelSetOutputFormatEvent {
    std::vector<anet_accel_format_with_name_t> formats;

    static constexpr const gchar *name = "AnetAccelSetOutputFormatEvent";
    static GstEvent *build(std::vector<anet_accel_format_with_name_t> &&formats);
    static Expected<AnetAccelSetOutputFormatEvent> parse(GstEvent *event);
};

#endif /* _GST_ANET_ACCEL_EVENTS_HPP_ */