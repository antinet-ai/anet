cmake_minimum_required(VERSION 3.5.0)

project(anet_accel_rt-examples-generative)

add_subdirectory(chat_example)
add_subdirectory(chat_raw_prompt_example)
add_subdirectory(vlm_example)
add_subdirectory(speech2text_example)

set(GENERATIVE_EXAMPLE_TARGETS
    chat_example
    chat_raw_prompt_example
    vlm_example
    speech2text_example
)

add_custom_target(generative_anet_accel_rt_examples)
add_dependencies(generative_anet_accel_rt_examples ${GENERATIVE_EXAMPLE_TARGETS})
