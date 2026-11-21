# Object library

add_library(objanet_trees OBJECT)
target_link_libraries(objanet_trees PRIVATE RapidJSON::rapidjson nlohmann_json::nlohmann_json std::mdspan)

if(ENABLE_ALL_WARNINGS)
  target_compile_options(objanet_trees PRIVATE -Wall -Wextra)
endif()

target_include_directories(objanet_trees PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/include>)
if(MSVC)
  target_compile_options(objanet_trees PRIVATE /MP)
  target_compile_definitions(objanet_trees PRIVATE -DNOMINMAX)
  target_compile_options(objanet_trees PRIVATE /utf-8 -D_CRT_SECURE_NO_WARNINGS -D_CRT_SECURE_NO_DEPRECATE)
else()
  target_compile_options(objanet_trees PRIVATE -funroll-loops)
endif()
if(USE_OPENMP)
  target_link_libraries(objanet_trees PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(objanet_trees PUBLIC -DANET_TREES_OPENMP_SUPPORT)
endif()
if(TEST_COVERAGE)
  if(MSVC)
    message(FATAL_ERROR "Test coverage not available on Windows")
  endif()
  target_compile_options(objanet_trees PUBLIC -g3 --coverage)
  target_link_options(objanet_trees PUBLIC --coverage)
endif()

set_target_properties(objanet_trees
  PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON)
target_compile_features(objanet_trees PUBLIC cxx_std_17)

if(HIDE_CXX_SYMBOLS)
  set_target_properties(objanet_trees
    PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden)
endif(HIDE_CXX_SYMBOLS)

target_sources(objanet_trees
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include/anet_trees/c_api.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/c_api_error.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/contiguous_array.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/error.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/predictor.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/logging.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/model_builder.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/model_loader.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/pybuffer_frame.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/thread_local.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/tree.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/detail/contiguous_array.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/detail/file_utils.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/detail/omp_exception.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/detail/serializer.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/detail/serializer_mixins.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/detail/threading_utils.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/detail/tree.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/enum/operator.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/enum/task_type.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/enum/tree_node_type.h
    ${PROJECT_SOURCE_DIR}/include/anet_trees/enum/typeinfo.h
    field_accessor.cc
    json_serializer.cc
    logging.cc
    model_concat.cc
    model_query.cc
    serializer.cc
    c_api/c_api_error.cc
    c_api/c_api_utils.h
    c_api/field_accessor.cc
    c_api/predictor.cc
    c_api/logging.cc
    c_api/model.cc
    c_api/model_builder.cc
    c_api/model_loader.cc
    c_api/serializer.cc
    c_api/sklearn.cc
    enum/operator.cc
    enum/task_type.cc
    enum/tree_node_type.cc
    enum/typeinfo.cc
    predictor/config.cc
    predictor/output_shape.cc
    predictor/postprocessor.cc
    predictor/postprocessor.h
    predictor/predict.cc
    model_builder/metadata.cc
    model_builder/model_builder.cc
    model_builder/detail/json_parsing.h
    model_loader/lightgbm.cc
    model_loader/sklearn.cc
    model_loader/sklearn_bulk.cc
    model_loader/xgboost_json.cc
    model_loader/xgboost_legacy.cc
    model_loader/xgboost_ubjson.cc
    model_loader/detail/lightgbm.h
    model_loader/detail/string_utils.h
    model_loader/detail/xgboost.cc
    model_loader/detail/xgboost.h
    model_loader/detail/xgboost_json/sax_adapters.h
    model_loader/detail/xgboost_json/sax_adapters.cc
    model_loader/detail/xgboost_json/delegated_handler.h
    model_loader/detail/xgboost_json/delegated_handler.cc
)
