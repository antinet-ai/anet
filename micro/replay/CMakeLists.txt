add_executable(anet_micro_replay replay_main.cc run_input.cc)
target_include_directories(anet_micro_replay PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(anet_micro_replay PRIVATE anet_micro)
target_compile_options(anet_micro_replay PRIVATE ${ANET_MICRO_WARNINGS})

if(ANET_MICRO_DEVICE)
  target_compile_definitions(anet_micro_replay PRIVATE ANET_MICRO_DEVICE)
  anet_micro_make_device_executable(anet_micro_replay)
endif()
