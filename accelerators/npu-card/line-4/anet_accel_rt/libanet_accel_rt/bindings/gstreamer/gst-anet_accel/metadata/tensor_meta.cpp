#include <string.h>
#include <iostream>

#include "tensor_meta.hpp"

GType gst_tensor_meta_api_get_type(void)
{
    // https://github.com/vmware/open-vm-tools/commit/b2c8baeaa8ac365e1445f941cf1b80999ed89a9d
    static GType type;
    static const gchar *tags[] = {TENSOR_META_TAG, NULL};

    if (g_once_init_enter(&type)) {
        GType _type = gst_meta_api_type_register(TENSOR_META_API_NAME, tags);
        g_once_init_leave(&type, _type);
    }
    return type;
}

gboolean gst_tensor_meta_init(GstMeta */*meta*/, gpointer /*params*/, GstBuffer */*buffer*/) {
    return TRUE;
}

void gst_tensor_meta_free(GstMeta */*meta*/, GstBuffer */*buffer*/)
{}

gboolean gst_tensor_meta_transform(GstBuffer *dest_buf, GstMeta *src_meta, GstBuffer */*src_buf*/, GQuark /*type*/, gpointer /*data*/)
{
    g_return_val_if_fail(gst_buffer_is_writable(dest_buf), FALSE);

    GstAnetAccelTensorMeta *dst = GST_TENSOR_META_ADD(dest_buf);
    GstAnetAccelTensorMeta *src = (GstAnetAccelTensorMeta *)src_meta;

    dst->info = src->info;
    return TRUE;
}

const GstMetaInfo *gst_tensor_meta_get_info(void)
{
    static const GstMetaInfo *meta_info = NULL;

    if (g_once_init_enter(&meta_info)) {
        const GstMetaInfo *meta = gst_meta_register(
            gst_tensor_meta_api_get_type(), TENSOR_META_IMPL_NAME, sizeof(GstAnetAccelTensorMeta),
            (GstMetaInitFunction)gst_tensor_meta_init, (GstMetaFreeFunction)gst_tensor_meta_free,
            (GstMetaTransformFunction)gst_tensor_meta_transform);
        g_once_init_leave(&meta_info, meta);
    }
    return meta_info;
}