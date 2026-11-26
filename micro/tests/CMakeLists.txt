set(RUNTIME_EXAMPLES "${PROJECT_SOURCE_DIR}/runtime/anet_runtime/micro")
set(EMBEDDED_ASSETS
  "anet_test_person_model|${RUNTIME_EXAMPLES}/models/person_detect.tflite"
  "anet_test_person_image|${RUNTIME_EXAMPLES}/examples/person_detection/testdata/person.bmp"
  "anet_test_no_person_image|${RUNTIME_EXAMPLES}/examples/person_detection/testdata/no_person.bmp")

# The specs/0081 tree fixtures as micro tree files (specs/0112, ES3-16).
foreach(tree_fixture IN ITEMS xgboost-classifier lightgbm-regressor lightgbm-random-forest
                              sklearn-random-forest-classifier
                              sklearn-hist-gradient-boosting-regressor)
  string(REPLACE "-" "_" tree_symbol "${tree_fixture}")
  list(APPEND EMBEDDED_ASSETS
    "anet_test_tree_${tree_symbol}|${CMAKE_CURRENT_SOURCE_DIR}/trees/${tree_fixture}.micro-trees")
endforeach()

# The NPU model for the device's configuration, compiled on the build machine (specs/0074, ETU-4).
if(ANET_MICRO_ETHOS_U)
  list(APPEND EMBEDDED_ASSETS
    "anet_test_person_npu_model|${CMAKE_CURRENT_SOURCE_DIR}/npu/person_detect.${ANET_MICRO_NPU}.tflite")
endif()

set(embedded_sources "")
foreach(asset IN LISTS EMBEDDED_ASSETS)
  string(REPLACE "|" ";" asset_parts "${asset}")
  list(GET asset_parts 0 symbol)
  list(GET asset_parts 1 input)
  set(output "${CMAKE_CURRENT_BINARY_DIR}/${symbol}.cc")
  add_custom_command(
    OUTPUT "${output}"
    COMMAND "${CMAKE_COMMAND}" -DINPUT=${input} -DOUTPUT=${output} -DSYMBOL=${symbol}
            -P "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
    DEPENDS "${input}" "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
    VERBATIM)
  list(APPEND embedded_sources "${output}")
endforeach()

add_executable(anet_micro_tests
  main.cc
  fixtures.cc
  test_sha256.cc
  test_load.cc
  test_tensors.cc
  test_subgraph_calls.cc
  test_model_signature.cc
  test_trees.cc
  trees/tree_fixtures_generated.cc
  test_link.cc
  link_platform.cc
  ${embedded_sources})
target_include_directories(anet_micro_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(anet_micro_tests PRIVATE anet_micro anet_micro_model_signature anet_micro_link)
# The link tests sign their models at run time with the fixture's test key.
target_include_directories(anet_micro_tests PRIVATE
  "${ANET_MICRO_THIRD_PARTY}/monocypher/src" "${ANET_MICRO_THIRD_PARTY}/monocypher/src/optional")
target_compile_options(anet_micro_tests PRIVATE ${ANET_MICRO_WARNINGS})

if(ANET_MICRO_ETHOS_U)
  target_sources(anet_micro_tests PRIVATE test_npu.cc)
  target_compile_definitions(anet_micro_tests PRIVATE ANET_MICRO_NPU_TESTS)
endif()

if(ANET_MICRO_NPU STREQUAL "stm32n6-neural-art")
  target_link_libraries(anet_micro_tests PRIVATE anet_micro_n6_npu)
  target_compile_definitions(anet_micro_tests PRIVATE ANET_MICRO_STM32N6_NPU)
endif()

if(ANET_MICRO_DEVICE)
  target_compile_definitions(anet_micro_tests PRIVATE ANET_MICRO_DEVICE)
  anet_micro_make_device_executable(anet_micro_tests)
else()
  target_sources(anet_micro_tests PRIVATE test_built_models.cc test_kernel_prepare.cc
    test_kernel_findings.cc)
endif()

add_test(NAME anet_micro_tests COMMAND anet_micro_tests)

# The host reference a board's answers are compared with (specs/0112, ES3-17).
if(NOT ANET_MICRO_DEVICE)
  add_executable(anet_micro_run run_model_main.cc)
  target_link_libraries(anet_micro_run PRIVATE anet_micro)
  target_compile_options(anet_micro_run PRIVATE ${ANET_MICRO_WARNINGS})
endif()
