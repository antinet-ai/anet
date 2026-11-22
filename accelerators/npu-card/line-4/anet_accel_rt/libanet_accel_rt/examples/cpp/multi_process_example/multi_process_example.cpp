/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file multi_process_example.cpp
 * This example demonstrates the basic usage of AnetAccelRT multi-process service.
 * The program creates a virtual device with multi_process_service flag and uses the AnetAccelRT API to run inference using VStreams.
 * The network_groups switching is performed automatically by the AnetAccelRT scheduler.
 * 
 **/

#include "anet_accel/anet_accel_rt.hpp"

#include <iostream>
#include <thread>


constexpr size_t FRAMES_COUNT = 100;
constexpr anet_accel_format_type_t FORMAT_TYPE = ANET_ACCEL_FORMAT_TYPE_AUTO;
constexpr size_t MAX_LAYER_EDGES = 16;
constexpr uint32_t DEVICE_COUNT = 1;

using namespace anet_accel_rt;

Expected<std::shared_ptr<ConfiguredNetworkGroup>> configure_network_group(const std::string &hef_path, VDevice &vdevice)
{
    auto hef = Hef::create(hef_path);
    if (!hef) {
        return make_unexpected(hef.status());
    }

    auto configure_params = vdevice.create_configure_params(hef.value());
    if (!configure_params) {
        return make_unexpected(configure_params.status());
    }

    auto network_groups = vdevice.configure(hef.value(), configure_params.value());
    if (!network_groups) {
        return make_unexpected(network_groups.status());
    }

    if (1 != network_groups->size()) {
        std::cerr << "Invalid amount of network groups" << std::endl;
        return make_unexpected(ANET_ACCEL_INTERNAL_FAILURE);
    }

    return std::move(network_groups->at(0));
}

void write_all(InputVStream &input, anet_accel_status &status)
{
    std::vector<uint8_t> data(input.get_frame_size());
    for (size_t i = 0; i < FRAMES_COUNT; i++) {
        status = input.write(MemoryView(data.data(), data.size()));
        if (ANET_ACCEL_SUCCESS != status) {
            return;
        }
    }

    status = ANET_ACCEL_SUCCESS;
    return;
}

void read_all(OutputVStream &output, anet_accel_status &status)
{
    std::vector<uint8_t> data(output.get_frame_size());
    for (size_t i = 0; i < FRAMES_COUNT; i++) {
        status = output.read(MemoryView(data.data(), data.size()));
        if (ANET_ACCEL_SUCCESS != status) {
            return;
        }
    }
    status = ANET_ACCEL_SUCCESS;
    return;
}

anet_accel_status infer(std::vector<InputVStream> &input_streams, std::vector<OutputVStream> &output_streams, const std::string &hef_path)
{
    anet_accel_status status = ANET_ACCEL_SUCCESS; // Success oriented
    anet_accel_status input_status[MAX_LAYER_EDGES] = {ANET_ACCEL_UNINITIALIZED};
    anet_accel_status output_status[MAX_LAYER_EDGES] = {ANET_ACCEL_UNINITIALIZED};
    std::unique_ptr<std::thread> input_threads[MAX_LAYER_EDGES];
    std::unique_ptr<std::thread> output_threads[MAX_LAYER_EDGES];
    size_t input_thread_index = 0;
    size_t output_thread_index = 0;

    // Create read threads
    for (output_thread_index = 0 ; output_thread_index < output_streams.size(); output_thread_index++) {
        output_threads[output_thread_index] = std::make_unique<std::thread>(read_all,
            std::ref(output_streams[output_thread_index]), std::ref(output_status[output_thread_index]));
    }

    // Create write threads
    for (input_thread_index = 0 ; input_thread_index < input_streams.size(); input_thread_index++) {
        input_threads[input_thread_index] = std::make_unique<std::thread>(write_all,
            std::ref(input_streams[input_thread_index]), std::ref(input_status[input_thread_index]));
    }

    // Join write threads
    for (size_t i = 0; i < input_thread_index; i++) {
        input_threads[i]->join();
        if (ANET_ACCEL_SUCCESS != input_status[i]) {
            status = input_status[i];
        }
    }

    // Join read threads
    for (size_t i = 0; i < output_thread_index; i++) {
        output_threads[i]->join();
        if (ANET_ACCEL_SUCCESS != output_status[i]) {
            status = output_status[i];
        }
    }

    if (ANET_ACCEL_SUCCESS == status) {
        std::cout << "Inference finished successfully on " << hef_path << std::endl;
    }

    return status;
}

Expected<std::unique_ptr<VDevice>> create_vdevice()
{
    anet_accel_vdevice_params_t params;
    auto status = anet_accel_init_vdevice_params(&params);
    if (ANET_ACCEL_SUCCESS != status) {
        std::cerr << "Failed init vdevice_params, status = " << status << std::endl;
        return make_unexpected(status);
    }
    params.device_count = DEVICE_COUNT;
    params.multi_process_service = true;
    params.group_id = "SHARED";

    return VDevice::create(params);
}

int main(int argc, char **argv)
{
    if (2 > argc) {
        std::cerr << "Missing HEF file path!\nUsage: example <hef_path>" << std::endl;
        return ANET_ACCEL_INVALID_ARGUMENT;
    }
    auto hef_path = argv[1];

    auto vdevice = create_vdevice();
    if (!vdevice) {
        std::cerr << "Failed create vdevice, status = " << vdevice.status() << std::endl;
        return vdevice.status();
    }

    auto network_group = configure_network_group(hef_path, *vdevice.value());
    if (!network_group) {
        std::cerr << "Failed to configure network group " << hef_path << std::endl;
        return network_group.status();
    }

    auto vstreams = VStreamsBuilder::create_vstreams(*network_group.value(), {}, FORMAT_TYPE);
    if (!vstreams) {
        std::cerr << "Failed creating vstreams " << vstreams.status() << std::endl;
        return vstreams.status();
    }

    if (vstreams->first.size() > MAX_LAYER_EDGES || vstreams->second.size() > MAX_LAYER_EDGES) {
        std::cerr << "Trying to infer network with too many input/output virtual streams, Maximum amount is " <<
        MAX_LAYER_EDGES << " (either change HEF or change the definition of MAX_LAYER_EDGES)"<< std::endl;
        return ANET_ACCEL_INVALID_OPERATION;
    }

    auto status = infer(vstreams->first, vstreams->second, hef_path);
    if (ANET_ACCEL_SUCCESS != status) {
        std::cerr << "Inference on " << hef_path << " failed with status " << status << std::endl;
        return status;
    }

    return ANET_ACCEL_SUCCESS;
}
