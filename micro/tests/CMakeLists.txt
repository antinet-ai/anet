option(ANET_MICRO_TEST_SMALL_RAM
  "Leave out the tests whose buffers a board's RAM cannot hold, and use the speech CNN for the load checks (specs/0132)"
  OFF)

set(RUNTIME_EXAMPLES "${PROJECT_SOURCE_DIR}/runtime/anet_runtime/micro")
if(ANET_MICRO_TEST_SMALL_RAM)
  set(EMBEDDED_ASSETS
    "anet_test_speech_model|${RUNTIME_EXAMPLES}/examples/micro_speech/models/micro_speech_quantized.tflite")
else()
  set(EMBEDDED_ASSETS
    "anet_test_person_model|${RUNTIME_EXAMPLES}/models/person_detect.tflite"
    "anet_test_person_image|${RUNTIME_EXAMPLES}/examples/person_detection/testdata/person.bmp"
    "anet_test_no_person_image|${RUNTIME_EXAMPLES}/examples/person_detection/testdata/no_person.bmp")
endif()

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

# Adds a source that holds one file's bytes as the array `symbol` to the list `sources_variable`.
function(anet_micro_embed_file symbol input sources_variable)
  set(output "${CMAKE_CURRENT_BINARY_DIR}/${symbol}.cc")
  add_custom_command(
    OUTPUT "${output}"
    COMMAND "${CMAKE_COMMAND}" -DINPUT=${input} -DOUTPUT=${output} -DSYMBOL=${symbol}
            -P "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
    DEPENDS "${input}" "${PROJECT_SOURCE_DIR}/cmake/embed_file.cmake"
    VERBATIM)
  set(${sources_variable} ${${sources_variable}} "${output}" PARENT_SCOPE)
endfunction()

set(embedded_sources "")
foreach(asset IN LISTS EMBEDDED_ASSETS)
  string(REPLACE "|" ";" asset_parts "${asset}")
  list(GET asset_parts 0 symbol)
  list(GET asset_parts 1 input)
  anet_micro_embed_file(${symbol} "${input}" embedded_sources)
endforeach()

add_executable(anet_micro_tests
  main.cc
  fixtures.cc
  test_sha256.cc
  test_load.cc
  test_subgraph_calls.cc
  test_model_signature.cc
  test_trees.cc
  trees/tree_fixtures_generated.cc
  test_link.cc
  link_platform.cc
  ${embedded_sources})
if(ANET_MICRO_TEST_SMALL_RAM)
  target_compile_definitions(anet_micro_tests PRIVATE ANET_MICRO_TEST_SMALL_RAM)
else()
  target_sources(anet_micro_tests PRIVATE test_tensors.cc)
endif()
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

# The board-families image (specs/0132, F4-5 to F4-8): the signed models of the list file, one
# "name|network or trees|model|signature|input" line each, and the device key they verify under.
# micro/scripts/run-stm32f401-suite writes both on the build machine.
set(ANET_MICRO_FAMILIES_LIST "" CACHE FILEPATH "List of signed models for the board-families image")
set(ANET_MICRO_FAMILIES_DEVICE_KEY "" CACHE FILEPATH "32-byte device key of the board-families image")
if(ANET_MICRO_DEVICE AND ANET_MICRO_FAMILIES_LIST)
  if(NOT ANET_MICRO_TARGET_NAME OR NOT ANET_MICRO_CORE_CLOCK_HZ)
    message(FATAL_ERROR "the board-families image needs the target's ANET_MICRO_TARGET_NAME and ANET_MICRO_CORE_CLOCK_HZ")
  endif()
  file(STRINGS "${ANET_MICRO_FAMILIES_LIST}" family_lines)
  set(family_sources "")
  anet_micro_embed_file(anet_board_family_device_key "${ANET_MICRO_FAMILIES_DEVICE_KEY}" family_sources)
  set(family_declarations "extern const uint8_t anet_board_family_device_key[];\n")
  set(family_entries "")
  set(family_index 0)
  foreach(line IN LISTS family_lines)
    string(REPLACE "|" ";" parts "${line}")
    list(LENGTH parts part_count)
    if(NOT part_count EQUAL 5)
      message(FATAL_ERROR "${ANET_MICRO_FAMILIES_LIST}: line \"${line}\" does not have five fields")
    endif()
    list(GET parts 0 name)
    list(GET parts 1 kind)
    list(GET parts 2 model)
    list(GET parts 3 signature)
    list(GET parts 4 input)
    if(kind STREQUAL "network")
      set(kind_value "BoardFamilyKind::kNetwork")
    elseif(kind STREQUAL "trees")
      set(kind_value "BoardFamilyKind::kTrees")
    else()
      message(FATAL_ERROR "${ANET_MICRO_FAMILIES_LIST}: ${name} has kind ${kind}, not network or trees")
    endif()
    foreach(part IN ITEMS model signature input)
      anet_micro_embed_file(anet_board_family_${family_index}_${part} "${${part}}" family_sources)
      string(APPEND family_declarations
        "extern const uint8_t anet_board_family_${family_index}_${part}[];\n"
        "extern const size_t anet_board_family_${family_index}_${part}_size;\n")
    endforeach()
    string(APPEND family_entries
      "    {\"${name}\", ${kind_value}, anet_board_family_${family_index}_model,\n"
      "     anet_board_family_${family_index}_model_size, anet_board_family_${family_index}_signature,\n"
      "     anet_board_family_${family_index}_input, anet_board_family_${family_index}_input_size},\n")
    math(EXPR family_index "${family_index} + 1")
  endforeach()
  set(family_table "${CMAKE_CURRENT_BINARY_DIR}/board_families_table.cc")
  file(WRITE "${family_table}"
    "#include \"board_families.h\"\n\n${family_declarations}\n"
    "const BoardFamilyModel kBoardFamilyModels[] = {\n${family_entries}};\n"
    "const size_t kBoardFamilyModelCount = sizeof(kBoardFamilyModels) / sizeof(kBoardFamilyModels[0]);\n")
  add_executable(anet_micro_board_families board_families_main.cc "${family_table}" ${family_sources})
  target_include_directories(anet_micro_board_families PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(anet_micro_board_families PRIVATE anet_micro anet_micro_model_signature)
  target_compile_definitions(anet_micro_board_families PRIVATE
    ANET_MICRO_TARGET_NAME="${ANET_MICRO_TARGET_NAME}"
    ANET_MICRO_KERNEL_LIBRARY="${ANET_MICRO_KERNELS}"
    ANET_MICRO_CORE_CLOCK_HZ=${ANET_MICRO_CORE_CLOCK_HZ}u)
  target_compile_options(anet_micro_board_families PRIVATE ${ANET_MICRO_WARNINGS})
  anet_micro_describe_device(anet_micro_board_families)
  anet_micro_make_device_executable(anet_micro_board_families)
endif()
