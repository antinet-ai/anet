cmake_minimum_required(VERSION 3.20)

project(anet_edge_llm_plugin_loader_smoke LANGUAGES CXX)

find_package(AnetEdgeLlm CONFIG REQUIRED)

add_executable(plugin_loader_smoke main.cc)
target_compile_features(plugin_loader_smoke PRIVATE cxx_std_17)
target_link_libraries(plugin_loader_smoke PRIVATE AnetEdgeLlm::Core)
