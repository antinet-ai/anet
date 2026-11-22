/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_rt_perfetto.hpp
 * @brief AnetAccel Perfetto macros
 **/
#ifndef _ANET_ACCEL_RT_PERFETTO_H_
#define _ANET_ACCEL_RT_PERFETTO_H_

#ifdef HAVE_PERFETTO

#include <anet_accel_perfetto.h>

#define ANET_ACCEL_RT_LIBRARY_CATEGORY "anet_accel_rt_library"
#define ANET_ACCEL_RT_LIBRARY_DETAILED_CATEGORY "anet_accel_rt_library_detailed"

ANET_ACCEL_PERFETTO_DEFINE_CATEGORIES(anet_accel_rt_perfetto,
    perfetto::Category(ANET_ACCEL_RT_LIBRARY_CATEGORY).SetTags("anet_accel").SetDescription("Events from anet_accel_rt_library sub system"),
    perfetto::Category(ANET_ACCEL_RT_LIBRARY_DETAILED_CATEGORY).SetTags("anet_accel").SetDescription("Detailed events from anet_accel_rt_library sub system"));

/* all tracks that are used as parent tracks have to be registered in anet_accel_rt_perfetto.cpp ANET_ACCEL_PERFETTO_INITIALIZER macro*/
#define ANET_ACCEL_RT_LIBRARY_TRACK (perfetto::NamedTrack("AnetAccelRT Library", 0))
#define PIPELINE_TRACK (perfetto::NamedTrack("Pipeline", 0, ANET_ACCEL_RT_LIBRARY_TRACK))
#define ASYNC_INFER_TRACK (perfetto::NamedTrack("Async Infer", 0, ANET_ACCEL_RT_LIBRARY_TRACK))
#define SCHEDULER_TRACK (perfetto::NamedTrack("Scheduler", 0, ANET_ACCEL_RT_LIBRARY_TRACK))

#define ANET_ACCEL_RT_LIBRARY_TRACE_EVENT(event_name, track, category, ...) TRACE_EVENT((category), (event_name), (track), ##__VA_ARGS__)

#define ANET_ACCEL_RT_LIBRARY_TRACE_EVENT_BEGIN(event_name, track, category, ...)                                                       \
    TRACE_EVENT_BEGIN((category), (event_name), (track), ##__VA_ARGS__)
#define ANET_ACCEL_RT_LIBRARY_TRACE_EVENT_END(track, category) TRACE_EVENT_END((category), (track))

/* async event API - will create a dedicated track for this async event. event_name has to match between _BEGIN and _END
 */
 #define ANET_ACCEL_RT_LIBRARY_TRACE_ASYNC_EVENT_BEGIN(event_name, id, parent_track, category, ...)                                      \
    ANET_ACCEL_RT_LIBRARY_TRACE_EVENT_BEGIN((event_name), perfetto::NamedTrack((event_name), (id), (parent_track)), (category), ##__VA_ARGS__)
#define ANET_ACCEL_RT_LIBRARY_TRACE_ASYNC_EVENT_END(event_name, id, parent_track, category)                                        \
    ANET_ACCEL_RT_LIBRARY_TRACE_EVENT_END(perfetto::NamedTrack((event_name), (id), (parent_track)), (category))

#else // no HAVE_PERFETTO

/* assert either HAVE_PERFETTO or PERFETTO_DISABLED is defined to avoid cmake bugs */
#ifndef PERFETTO_DISABLED
#error "Perfetto define not found - probably target is missing cmake common_args"
#endif // no PERFETTO_DISABLED

/* no perfetto - empty macros */
#define ANET_ACCEL_RT_LIBRARY_TRACE_EVENT_BEGIN(...)
#define ANET_ACCEL_RT_LIBRARY_TRACE_EVENT_END(...)
#define ANET_ACCEL_RT_LIBRARY_TRACE_ASYNC_EVENT_BEGIN(...)
#define ANET_ACCEL_RT_LIBRARY_TRACE_ASYNC_EVENT_END(...)

#endif // HAVE_PERFETTO


#endif // _ANET_ACCEL_RT_PERFETTO_H_
