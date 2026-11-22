/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file infer_pipeline_example.c
 * This example demonstrates the basic data-path on AnetAccelRT using the high level API - Virtual Stream Pipeline.
 * The program scans for AnetAccel devices connected to a provided PCIe interface, generates a random dataset,
 * and runs it through the device with virtual streams pipeline.
 **/

#include "common.h"
#include "string.h"
#include "anet_accel/anet_accel_rt.h"

#define INFER_FRAME_COUNT (100)
#define MAX_EDGE_LAYERS (16)
#define HEF_FILE ("hefs/shortcut_net.hef")

anet_accel_status infer(anet_accel_configured_network_group configured_network_group,
    anet_accel_input_vstream_params_by_name_t *input_params, anet_accel_output_vstream_params_by_name_t *output_params,
    anet_accel_vstream_info_t *vstreams_infos, size_t vstreams_infos_size)
{
    size_t frames_count = INFER_FRAME_COUNT;
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
    anet_accel_stream_raw_buffer_by_name_t input_buffer = {0};
    anet_accel_stream_raw_buffer_by_name_t output_buffer = {0};
    uint8_t *src_data = NULL;
    uint8_t *dst_data = NULL;
    size_t frame_size = 0;


    for (size_t i = 0; i < vstreams_infos_size; i++) {
        if (ANET_ACCEL_H2D_STREAM == vstreams_infos[i].direction) {
            memcpy(input_buffer.name, vstreams_infos[i].name, ANET_ACCEL_MAX_STREAM_NAME_SIZE);
            status = anet_accel_get_vstream_frame_size(&(vstreams_infos[i]), &(vstreams_infos[i].format), &frame_size);
            REQUIRE_SUCCESS(status, l_free_buffers, "Failed getting input virtual stream frame size");
            input_buffer.raw_buffer.size = (frame_size * frames_count);
            src_data = malloc(input_buffer.raw_buffer.size);
            REQUIRE_ACTION(src_data != NULL, status = ANET_ACCEL_OUT_OF_HOST_MEMORY, l_free_buffers, "Failed to allocate input buffer");
            // Prepare src data here
            for (size_t j = 0; j < input_buffer.raw_buffer.size; j++) {
                src_data[j] = (uint8_t)(rand() % 256);
            }

            input_buffer.raw_buffer.buffer = src_data;
        } else {
            memcpy(output_buffer.name, vstreams_infos[i].name, ANET_ACCEL_MAX_STREAM_NAME_SIZE);
            status = anet_accel_get_vstream_frame_size(&(vstreams_infos[i]), &(vstreams_infos[i].format), &frame_size);
            REQUIRE_SUCCESS(status, l_free_buffers, "Failed getting output virtual stream frame size");
            output_buffer.raw_buffer.size = (frame_size * frames_count);
            dst_data = malloc(output_buffer.raw_buffer.size);
            REQUIRE_ACTION(dst_data != NULL, status = ANET_ACCEL_OUT_OF_HOST_MEMORY, l_free_buffers, "Failed to allocate output buffer");

            output_buffer.raw_buffer.buffer = dst_data;
        }
    }

    status = anet_accel_infer(configured_network_group,
        input_params, &input_buffer, 1,
        output_params, &output_buffer, 1,
        frames_count);
    REQUIRE_SUCCESS(status, l_free_buffers, "Inference failure");

l_free_buffers:
    FREE(dst_data);
    FREE(src_data);

    return ANET_ACCEL_SUCCESS;
}

int main()
{
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
    anet_accel_vdevice vdevice = NULL;
    anet_accel_hef hef = NULL;
    anet_accel_configure_params_t config_params = {0};
    anet_accel_configured_network_group network_group = NULL;
    size_t network_group_size = 1;
    anet_accel_input_vstream_params_by_name_t input_vstream_params[MAX_EDGE_LAYERS] = {0};
    anet_accel_output_vstream_params_by_name_t output_vstream_params[MAX_EDGE_LAYERS] = {0};
    size_t input_vstreams_size = MAX_EDGE_LAYERS;
    size_t output_vstreams_size = MAX_EDGE_LAYERS;
    size_t vstreams_infos_size = MAX_EDGE_LAYERS;
    anet_accel_vstream_info_t vstreams_infos[MAX_EDGE_LAYERS] = {0};
    bool unused = {0};


    status = anet_accel_create_vdevice(NULL, &vdevice);
    REQUIRE_SUCCESS(status, l_exit, "Failed to create vdevice");

    status = anet_accel_create_hef_file(&hef, HEF_FILE);
    REQUIRE_SUCCESS(status, l_release_vdevice, "Failed reading hef file");

    status = anet_accel_init_configure_params_by_vdevice(hef, vdevice, &config_params);
    REQUIRE_SUCCESS(status, l_release_hef, "Failed initializing configure parameters");

    status = anet_accel_configure_vdevice(vdevice, hef, &config_params, &network_group, &network_group_size);
    REQUIRE_SUCCESS(status, l_release_hef, "Failed configure vdevice from hef");
    REQUIRE_ACTION(network_group_size == 1, status = ANET_ACCEL_INVALID_ARGUMENT, l_release_hef, 
        "Invalid network group size");

    status = anet_accel_make_input_vstream_params(network_group, unused, ANET_ACCEL_FORMAT_TYPE_AUTO,
        input_vstream_params, &input_vstreams_size);
    REQUIRE_SUCCESS(status, l_release_hef, "Failed making input virtual stream params");

    status = anet_accel_make_output_vstream_params(network_group, unused, ANET_ACCEL_FORMAT_TYPE_AUTO,
        output_vstream_params, &output_vstreams_size);
    REQUIRE_SUCCESS(status, l_release_hef, "Failed making output virtual stream params");

    REQUIRE_ACTION((input_vstreams_size <= MAX_EDGE_LAYERS || output_vstreams_size <= MAX_EDGE_LAYERS),
        status = ANET_ACCEL_INVALID_OPERATION, l_release_hef, "Trying to infer network with too many input/output virtual "
        "streams, Maximum amount is %d, (either change HEF or change the definition of MAX_EDGE_LAYERS)\n",
        MAX_EDGE_LAYERS);

    status = anet_accel_hef_get_all_vstream_infos(hef, NULL, vstreams_infos, &vstreams_infos_size);
    REQUIRE_SUCCESS(status, l_release_hef, "Failed getting virtual stream infos");
    REQUIRE_ACTION(vstreams_infos_size == 2, status = ANET_ACCEL_INVALID_ARGUMENT, l_release_hef, 
        "Invalid number of virtual streams size");

    status = infer(network_group, input_vstream_params, output_vstream_params, vstreams_infos, vstreams_infos_size);
    REQUIRE_SUCCESS(status, l_release_hef, "Failed running inference");

    printf("Inference ran successfully\n");
    status = ANET_ACCEL_SUCCESS;

l_release_hef:
    (void) anet_accel_release_hef(hef);
l_release_vdevice:
    (void) anet_accel_release_vdevice(vdevice);
l_exit:
    return (int)status;
}
