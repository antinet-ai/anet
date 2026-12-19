#include "anet_accel_events.hpp"

GstEvent *AnetAccelSetOutputFormatEvent::build(std::vector<anet_accel_format_with_name_t> &&formats)
{
    GVariant *v = g_variant_new_fixed_array(G_VARIANT_TYPE_BYTE, &formats[0], sizeof(formats[0]) * formats.size(), 1);
    GstStructure *str = gst_structure_new(AnetAccelSetOutputFormatEvent::name,
        "formats", G_TYPE_VARIANT, v,
        NULL);
    return gst_event_new_custom(GST_EVENT_CUSTOM_UPSTREAM, str);
}

Expected<AnetAccelSetOutputFormatEvent> AnetAccelSetOutputFormatEvent::parse(GstEvent *event)
{
    if (GST_EVENT_CUSTOM_UPSTREAM != GST_EVENT_TYPE(event)) {
        return make_unexpected(ANET_ACCEL_INVALID_ARGUMENT);
    }

    if (!gst_event_has_name(event, AnetAccelSetOutputFormatEvent::name)) {
        return make_unexpected(ANET_ACCEL_INVALID_ARGUMENT);
    }

    const GstStructure *str = gst_event_get_structure(event);
    const GValue *f = gst_structure_get_value(str, "formats");
    if (nullptr == f) {
        return make_unexpected(ANET_ACCEL_INVALID_ARGUMENT);
    }
    GVariant *v = g_value_get_variant(f);

    gsize nbytes = 0;
    const anet_accel_format_with_name_t *formats = reinterpret_cast<const anet_accel_format_with_name_t*>(g_variant_get_fixed_array(v, &nbytes, 1));
    size_t num_of_formats = nbytes / sizeof(*formats);

    AnetAccelSetOutputFormatEvent event_data = {};
    event_data.formats.reserve(num_of_formats);

    for (uint32_t i = 0; i < num_of_formats; i++) {
        event_data.formats.emplace_back(formats[i]);
    }

    return event_data;
}