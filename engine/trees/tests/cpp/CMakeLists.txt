add_executable(anet_trees_cpp_test)
set_target_properties(anet_trees_cpp_test
    PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
target_link_libraries(anet_trees_cpp_test
    PRIVATE objanet_trees rapidjson
    GTest::gtest GTest::gmock fmt::fmt-header-only std::mdspan)
set_output_directory(anet_trees_cpp_test ${PROJECT_BINARY_DIR})

if(MSVC)
  target_compile_options(anet_trees_cpp_test PRIVATE
                         /utf-8 -D_CRT_SECURE_NO_WARNINGS -D_CRT_SECURE_NO_DEPRECATE)
endif()

if(TEST_COVERAGE)
  if(MSVC)
    message(FATAL_ERROR "Test coverage not available on Windows")
  endif()
  target_compile_options(anet_trees_cpp_test PUBLIC -g3 --coverage)
  target_link_options(anet_trees_cpp_test PUBLIC --coverage)
endif()

target_sources(anet_trees_cpp_test
    PRIVATE
    test_main.cc
    test_predictor.cc
    test_model_builder.cc
    test_model_concat.cc
    test_model_loader.cc
    test_serializer.cc
    test_utils.cc
)

target_include_directories(anet_trees_cpp_test
    PRIVATE  ${PROJECT_SOURCE_DIR}/src/
)
