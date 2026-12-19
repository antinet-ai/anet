/**
 * @file anet_accel_gst.h
 * @brief Includes the anet_accel_gst header file with the required compiler instructions
 **/
#if defined(_MSC_VER)
    #pragma warning(push)
    #pragma warning(disable : 4244)  // Disable conversion warnings
    #include <gst/gst.h>
    #pragma warning(pop)
#else
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wconversion"
    #include <gst/gst.h>
    #pragma GCC diagnostic pop
#endif