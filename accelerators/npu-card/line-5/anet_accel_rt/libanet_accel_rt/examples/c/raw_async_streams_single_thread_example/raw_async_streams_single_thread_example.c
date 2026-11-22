/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file raw_async_streams_single_thread_example.c
 * This example demonstrates basic usage of AnetAccelRT async streaming api with a single thread.
 **/

#include "common.h"
#include "anet_accel/anet_accel_rt.h"

#include <string.h>

#if defined(__unix__)
#include <sys/mman.h>
#elif defined(_WIN32)
#include <memoryapi.h>
#endif


#define HEF_FILE ("hefs/shortcut_net.hef")
#define MAX_EDGE_LAYERS_PER_DIR (16)
#define MAX_EDGE_LAYERS (MAX_EDGE_LAYERS_PER_DIR * 2)
#define MAX_ONGOING_TRANSFERS (16)
#define INFER_TIME_SECONDS (5)

#if defined(__unix__)
#define INVALID_ADDR (MAP_FAILED)
#define page_aligned_alloc(size) mmap(NULL, (size), PROT_WRITE | PROT_READ, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0)
#define page_aligned_free(addr, size) munmap((addr), (size))
#elif defined(_WIN32)
#define INVALID_ADDR (NULL)
#define page_aligned_alloc(size) VirtualAlloc(NULL, (size), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
#define page_aligned_free(addr, size) VirtualFree((addr), 0, MEM_RELEASE)
#else /* defined(_WIN32) */
#pragma error("Aligned alloc not supported")
#endif

#ifndef MIN
#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#endif


static void output_done_callback(const anet_accel_stream_read_async_completion_info_t *completion_info)
{
    anet_accel_output_stream stream = (anet_accel_output_stream)completion_info->opaque;
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;

    switch (completion_info->status) {
    case ANET_ACCEL_SUCCESS:
        // Real applications can forward the buffer to post-process/display. Here we just re-launch new async reads.
        status = anet_accel_stream_read_raw_buffer_async(stream, completion_info->buffer_addr, completion_info->buffer_size,
            output_done_callback, stream);
        if ((ANET_ACCEL_SUCCESS != status) && (ANET_ACCEL_STREAM_ABORT != status)) {
            fprintf(stderr, "Failed read async with status=%d\n", status);
        }
        break;
    case ANET_ACCEL_STREAM_ABORT:
        // Transfer was canceled, finish gracefully.
        break;
    default:
        fprintf(stderr, "Got an unexpected status on callback. status=%d\n", completion_info->status);
    }
}

static void input_done_callback(const anet_accel_stream_write_async_completion_info_t *completion_info)
{
    anet_accel_input_stream stream = (anet_accel_input_stream)completion_info->opaque;
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;

    switch (completion_info->status) {
    case ANET_ACCEL_SUCCESS:
        // Real applications may free the buffer and replace it with new buffer ready to be sent. Here we just re-launch
        // new async writes.
        status = anet_accel_stream_write_raw_buffer_async(stream, completion_info->buffer_addr, completion_info->buffer_size,
            input_done_callback, stream);
        if ((ANET_ACCEL_SUCCESS != status) && (ANET_ACCEL_STREAM_ABORT != status)) {
            fprintf(stderr, "Failed write async with status=%d\n", status);
        }
        break;
    case ANET_ACCEL_STREAM_ABORT:
        // Transfer was canceled, finish gracefully.
        break;
    default:
        fprintf(stderr, "Got an unexpected status on callback. status=%d\n", completion_info->status);
    }
}

typedef struct {
    void *addr;
    size_t size;
    anet_accel_dma_buffer_direction_t direction;
} allocated_buffer_t;

static anet_accel_status infer(anet_accel_device device, anet_accel_configured_network_group network_group, size_t number_input_streams,
    anet_accel_input_stream *input_streams, size_t number_output_streams, anet_accel_output_stream *output_streams,
    size_t ongoing_transfers)
{
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
    size_t i = 0;
    size_t frame_index = 0;
    size_t frame_size = 0;
    size_t stream_index = 0;
    void *current_buffer = NULL;

    allocated_buffer_t buffers[MAX_EDGE_LAYERS * MAX_ONGOING_TRANSFERS] = {0};
    size_t allocated_buffers = 0;

    // We launch "ongoing_transfers" async operations for both input and output streams. On each async callback, we launch
    // some new operation with the same buffer.
    for (stream_index = 0; stream_index < number_output_streams; stream_index++) {
        frame_size = anet_accel_get_output_stream_frame_size(output_streams[stream_index]);

        // ongoing_transfers is less than or equal to the stream's max async queue size, so we can start parallel reads.
        for (frame_index = 0; frame_index < ongoing_transfers; frame_index++) {
            // Buffers read from async operation must be page aligned.
            current_buffer = page_aligned_alloc(frame_size);
            REQUIRE_ACTION(INVALID_ADDR != current_buffer, status=ANET_ACCEL_OUT_OF_HOST_MEMORY, l_shutdown, "allocation failed");
            buffers[allocated_buffers++] = (allocated_buffer_t){ current_buffer, frame_size, ANET_ACCEL_DMA_BUFFER_DIRECTION_D2H };

            // If the same buffer is used multiple times on async-io, to improve performance, it is recommended to
            // pre-map it into the device.
            status = anet_accel_device_dma_map_buffer(device, current_buffer, frame_size, ANET_ACCEL_DMA_BUFFER_DIRECTION_D2H);
            REQUIRE_SUCCESS(status, l_shutdown, "Failed map buffer with status=%d", status);

            status = anet_accel_stream_read_raw_buffer_async(output_streams[stream_index], current_buffer, frame_size,
                output_done_callback, output_streams[stream_index]);
            REQUIRE_SUCCESS(status, l_shutdown, "Failed read async with status=%d", status);
        }
    }

    for (stream_index = 0; stream_index < number_input_streams; stream_index++) {
        frame_size = anet_accel_get_input_stream_frame_size(input_streams[stream_index]);

        // ongoing_transfers is less than or equal to the stream's max async queue size, so we can start parallel writes.
        for (frame_index = 0; frame_index < ongoing_transfers; frame_index++) {
            // Buffers written to async operation must be page aligned.
            current_buffer = page_aligned_alloc(frame_size);
            REQUIRE_ACTION(INVALID_ADDR != current_buffer, status=ANET_ACCEL_OUT_OF_HOST_MEMORY, l_shutdown, "allocation failed");
            buffers[allocated_buffers++] = (allocated_buffer_t){ current_buffer, frame_size, ANET_ACCEL_DMA_BUFFER_DIRECTION_H2D };

            // If the same buffer is used multiple times on async-io, to improve performance, it is recommended to
            // pre-map it into the device.
            status = anet_accel_device_dma_map_buffer(device, current_buffer, frame_size, ANET_ACCEL_DMA_BUFFER_DIRECTION_H2D);
            REQUIRE_SUCCESS(status, l_shutdown, "Failed map buffer with status=%d", status);

            status = anet_accel_stream_write_raw_buffer_async(input_streams[stream_index], current_buffer, frame_size,
                input_done_callback, input_streams[stream_index]);
            REQUIRE_SUCCESS(status, l_shutdown, "Failed write async with status=%d", status);
        }
    }

    // After all async operations are launched, the inference will continue until we shutdown the network.
    anet_accel_sleep(INFER_TIME_SECONDS);

    status = ANET_ACCEL_SUCCESS;
l_shutdown:
    // Calling anet_accel_shutdown_network_group will ensure that all async operations are done. All pending async I/O
    // operations will be canceled and their callbacks called with status=ANET_ACCEL_STREAM_ABORT.
    (void) anet_accel_shutdown_network_group(network_group);

    // There are no async I/O operations ongoing so it is safe to free the buffers now.
    for (i = 0; i < allocated_buffers; i++) {
        (void) anet_accel_device_dma_unmap_buffer(device, buffers[i].addr, buffers[i].size, buffers[i].direction);
        page_aligned_free(buffers[i].addr, buffers[i].size);
    }

    return status;
}

static anet_accel_status configure_device(anet_accel_device device, const char *hef_file,
    anet_accel_configured_network_group *network_group)
{
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
    anet_accel_hef hef = NULL;
    anet_accel_configure_params_t configure_params = {0};
    size_t i = 0;
    size_t network_group_size = 1;

    // Load HEF file.
    status = anet_accel_create_hef_file(&hef, hef_file);
    REQUIRE_SUCCESS(status, l_exit, "Failed reading hef file %s", hef_file);

    // Create configure params
    status = anet_accel_init_configure_params_by_device(hef, device, &configure_params);
    REQUIRE_SUCCESS(status, l_exit, "Failed init configure params");
    REQUIRE_ACTION(configure_params.network_group_params_count == 1, status=ANET_ACCEL_INVALID_ARGUMENT, l_exit,
        "Unexpected network group size");

    // Set ANET_ACCEL_STREAM_FLAGS_ASYNC for all streams in order to use async api.
    for (i = 0; i < configure_params.network_group_params[0].stream_params_by_name_count; i++) {
        configure_params.network_group_params[0].stream_params_by_name[i].stream_params.flags = ANET_ACCEL_STREAM_FLAGS_ASYNC;
    }

    status = anet_accel_configure_device(device, hef, &configure_params, network_group, &network_group_size);
    REQUIRE_SUCCESS(status, l_release_hef, "Failed configuring device");

    status = ANET_ACCEL_SUCCESS;
l_release_hef:
    (void) anet_accel_release_hef(hef);
l_exit:
    return status;
}

int main()
{
    anet_accel_status status = ANET_ACCEL_UNINITIALIZED;
    anet_accel_device device = NULL;
    anet_accel_configured_network_group network_group = NULL;
    anet_accel_stream_info_t input_streams_info[MAX_EDGE_LAYERS_PER_DIR] = {0};
    anet_accel_stream_info_t output_streams_info[MAX_EDGE_LAYERS_PER_DIR] = {0};
    anet_accel_input_stream input_streams[MAX_EDGE_LAYERS_PER_DIR] = {NULL};
    anet_accel_output_stream output_streams[MAX_EDGE_LAYERS_PER_DIR] = {NULL};
    size_t number_input_streams = 0;
    size_t number_output_streams = 0;
    size_t index = 0;
    size_t queue_size = 0;
    size_t ongoing_transfers = MAX_ONGOING_TRANSFERS;
    anet_accel_activated_network_group activated_network_group = NULL;

    // Create device object.
    status = anet_accel_create_device_by_id(NULL, &device);
    REQUIRE_SUCCESS(status, l_exit, "Failed to create device");

    // Configure device with HEF.
    status = configure_device(device, HEF_FILE, &network_group);
    REQUIRE_SUCCESS(status, l_release_device, "Failed configure_device");

    // Get input/output stream objects.
    status = anet_accel_network_group_get_input_stream_infos(network_group, input_streams_info, MAX_EDGE_LAYERS_PER_DIR,
        &number_input_streams);
    REQUIRE_SUCCESS(status, l_release_device, "Failed getting input streams infos");

    status = anet_accel_network_group_get_output_stream_infos(network_group, output_streams_info, MAX_EDGE_LAYERS_PER_DIR,
        &number_output_streams);
    REQUIRE_SUCCESS(status, l_release_device, "Failed getting output streams infos");

    for (index = 0; index < number_input_streams; index++) {
        status = anet_accel_get_input_stream(network_group, input_streams_info[index].name, &input_streams[index]);
        REQUIRE_SUCCESS(status, l_release_device, "Failed getting input stream %s", input_streams_info[index].name);

        status = anet_accel_input_stream_get_async_max_queue_size(input_streams[index], &queue_size);
        REQUIRE_SUCCESS(status, l_release_device, "Failed getting queue size");

        ongoing_transfers = MIN(queue_size, ongoing_transfers);
    }

    for (index = 0; index < number_output_streams; index++) {
        status = anet_accel_get_output_stream(network_group, output_streams_info[index].name, &output_streams[index]);
        REQUIRE_SUCCESS(status, l_release_device, "Failed getting output stream %s", output_streams_info[index].name);

        status = anet_accel_output_stream_get_async_max_queue_size(output_streams[index], &queue_size);
        REQUIRE_SUCCESS(status, l_release_device, "Failed getting queue size");

        ongoing_transfers = MIN(queue_size, ongoing_transfers);
    }

    // Activate network group
    status = anet_accel_activate_network_group(network_group, NULL, &activated_network_group);
    REQUIRE_SUCCESS(status, l_release_device, "Failed activate network group");

    // Run infer.
    status = infer(device, network_group, number_input_streams, input_streams, number_output_streams, output_streams,
        ongoing_transfers);
    REQUIRE_SUCCESS(status, l_deactivate, "Failed performing inference");

    status = ANET_ACCEL_SUCCESS;
    printf("Inference ran successfully\n");

l_deactivate:
    (void) anet_accel_deactivate_network_group(activated_network_group);
l_release_device:
    (void) anet_accel_release_device(device);
l_exit:
    return (int)status;
}
