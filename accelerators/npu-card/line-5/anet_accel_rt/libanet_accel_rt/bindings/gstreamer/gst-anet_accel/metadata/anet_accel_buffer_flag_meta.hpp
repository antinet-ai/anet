#ifndef __ANET_ACCEL_BUFFER_FLAG_META_HPP__
#define __ANET_ACCEL_BUFFER_FLAG_META_HPP__

#include "include/anet_accel_gst.h"

#define ANET_ACCEL_BUFFER_FLAG_META_API_NAME "GstAnetAccelBufferFlagMetaAPI"
#define ANET_ACCEL_BUFFER_FLAG_META_IMPL_NAME "GstAnetAccelBufferFlagMeta"
#define ANET_ACCEL_BUFFER_FLAG_META_TAG "anet_accel_buffer_flag_meta"

G_BEGIN_DECLS

enum BufferFlag {
    BUFFER_FLAG_NONE,
    BUFFER_FLAG_SKIP,
    BUFFER_FLAG_FLUSH
};

struct GstAnetAccelBufferFlagMeta {
    GstMeta meta;
    BufferFlag flag;
};

const GstMetaInfo *gst_anet_accel_buffer_flag_meta_get_info(void);

GType gst_anet_accel_buffer_flag_meta_api_get_type(void);

#define GST_ANET_ACCEL_BUFFER_FLAG_META_API_TYPE (gst_anet_accel_buffer_flag_meta_api_get_type())
#define GST_ANET_ACCEL_BUFFER_FLAG_META_INFO (gst_anet_accel_buffer_flag_meta_get_info())
#define GST_ANET_ACCEL_BUFFER_FLAG_META_GET(buf) ((GstAnetAccelBufferFlagMeta *)gst_buffer_get_meta(buf, gst_anet_accel_buffer_flag_meta_api_get_type()))
#define GST_ANET_ACCEL_BUFFER_FLAG_META_ITERATE(buf, state)                                                                        \
    ((GstAnetAccelBufferFlagMeta *)gst_buffer_iterate_meta_filtered(buf, state, gst_anet_accel_buffer_flag_meta_api_get_type()))
#define GST_ANET_ACCEL_BUFFER_FLAG_META_ADD(buf)                                                                                   \
    ((GstAnetAccelBufferFlagMeta *)gst_buffer_add_meta(buf, gst_anet_accel_buffer_flag_meta_get_info(), NULL))
#define GST_ANET_ACCEL_BUFFER_FLAG_META_COUNT(buf) (gst_buffer_get_n_meta(buf, gst_anet_accel_buffer_flag_meta_api_get_type()))

G_END_DECLS

#endif /* __ANET_ACCEL_BUFFER_FLAG_META_HPP__ */
