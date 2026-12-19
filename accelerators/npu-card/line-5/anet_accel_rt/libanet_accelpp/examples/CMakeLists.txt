cmake_minimum_required(VERSION 3.11)

project(anet_accelpp-examples)

find_package(AnetAccelRT 5 REQUIRED)
find_package(AnetAccelPP 1 REQUIRED)

add_subdirectory(anet_accelpp)

add_custom_target(anet_accelpp_examples)
add_dependencies(anet_accelpp_examples anet_accelpp_anet_accelpp_examples)
