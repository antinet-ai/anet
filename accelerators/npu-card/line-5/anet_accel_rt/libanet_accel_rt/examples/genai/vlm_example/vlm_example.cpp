/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file vlm_example.cpp
 **/

#include "anet_accel/genai/vlm/vlm.hpp"
#include <iostream>
#include <fstream>

static constexpr float32_t FREQUENCY_PENALTY = 1.05f;

bool get_user_prompt(std::string &prompt)
{
    std::cout << ">>> ";
    if (!getline(std::cin, prompt) || ("exit" == prompt) || ("quit" == prompt)) {
        return false;
    }
    return true;
}

void get_input_frame(std::string &frame_path, anet_accel_rt::Buffer &input_frame_buffer, uint32_t input_frame_size)
{
    std::ifstream file(frame_path, std::ios::binary);
    if (!file) {
        throw anet_accel_rt::anet_accel_rt_error(ANET_ACCEL_FILE_OPERATION_FAILURE, "Failed to open input-frame file");
    }
    file.read(reinterpret_cast<char*>(input_frame_buffer.data()), input_frame_size);
    if (file.gcount() != input_frame_size) {
        throw anet_accel_rt::anet_accel_rt_error(ANET_ACCEL_FILE_OPERATION_FAILURE, "Failed to read input-frame file - input size mismatch (Expected: " +
            std::to_string(input_frame_size) + ", actual: " + std::to_string(file.gcount()) + ")");
    }
}

int main(int argc, char **argv)
{
    try {
        if (2 != argc) {
            auto bin_name = std::string(argv[0]);
            throw anet_accel_rt::anet_accel_rt_error(ANET_ACCEL_INVALID_ARGUMENT, "Missing HEF file path!\nUsage: " + bin_name + " <hef_path>");
        }
        const std::string vlm_hef_path = argv[1];
        std::cout << "Starting VLM...\n";
        auto vdevice = anet_accel_rt::VDevice::create_shared().expect("Failed to create VDevice");

        auto vlm_params = anet_accel_rt::genai::VLMParams(vlm_hef_path);
        vlm_params.set_optimize_memory_on_device(true);
        auto vlm = anet_accel_rt::genai::VLM::create(vdevice, vlm_params).expect("Failed to create VLM");
        auto generator_params = vlm.create_generator_params().expect("Failed to create generator params");
        const auto status = generator_params.set_frequency_penalty(FREQUENCY_PENALTY);
        if (ANET_ACCEL_SUCCESS != status) {
            throw anet_accel_rt::anet_accel_rt_error(status, "Failed to set frequency penalty");
        }

        while (true) {
            std::vector<anet_accel_rt::MemoryView> input_frames;
            std::cout << "Enter frame path. For not using a frame, pass 'NONE' (type 'exit', 'quit' or Ctrl+D to exit): \n";
            std::string frame_path;
            if (!get_user_prompt(frame_path)) {
                std::cout << "Exiting...\n";
                break;
            }

            anet_accel_rt::BufferPtr input_frame_buffer;
            if (frame_path != "NONE") {
                /*
                    The input-frame should be of shape 'vlm.input_frame_shape()', order 'vlm.input_frame_format_order()',
                    and type 'vlm.input_frame_format_type()'.
                */
                auto input_frame_size = vlm.input_frame_size();
                input_frame_buffer = anet_accel_rt::Buffer::create_shared(input_frame_size).expect("Failed to allocate input frame buffer");
                get_input_frame(frame_path, *input_frame_buffer, input_frame_size);
                input_frames.push_back(anet_accel_rt::MemoryView(*input_frame_buffer));
            }

            std::cout << "Prompt: \n";
            std::string input_prompt;
            if (!get_user_prompt(input_prompt)) {
                std::cout << "Exiting...\n";
                break;
            }

            // Create structured messages using JSON format
            std::vector<std::string> messages;

            // Create user message with appropriate content
            std::string user_message;
            if (!input_frames.empty()) {
                // Message with both image and text
                user_message = R"({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ")" + input_prompt + R"("}]})";
            } else {
                // Text-only message
                user_message = R"({"role": "user", "content": ")" + input_prompt + R"("})";
            }
            messages.push_back(user_message);

            auto generator_completion =
                vlm.generate(generator_params, messages, input_frames).expect("Failed to generate");

            while (anet_accel_rt::genai::LLMGeneratorCompletion::Status::GENERATING == generator_completion.generation_status()) {
                auto output = generator_completion.read().expect("read failed!");
                std::cout << output << std::flush;
            }
            std::cout << std::endl;

            /*
                Since context is not cleared every message, the conversation continues naturally.
                To start a fresh conversation, call vlm.clear_context()
            */
            // vlm.clear_context();
        }
    } catch (const anet_accel_rt::anet_accel_rt_error &exception) {
        std::cout << "Failed to run vlm example. status=" << exception.status() << ", error message: " << exception.what() << std::endl;
        return -1;
    };

    return 0;
}
