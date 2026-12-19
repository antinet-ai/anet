cmake_minimum_required(VERSION 3.11)

project(anet_accelpp-examples-anet_accelpp)

find_package(AnetAccelRT 5 REQUIRED)
find_package(AnetAccelPP 1 REQUIRED)

set(ANET_ACCELPP_EXAMPLES
    mot17_demo
)

set(ANET_ACCELPP_EXAMPLE_TARGETS)
foreach(EXAMPLE_NAME IN LISTS ANET_ACCELPP_EXAMPLES)
    set(EXAMPLE_DIR "anet_accelpp_${EXAMPLE_NAME}")
    add_subdirectory(${EXAMPLE_DIR})

    set(EXAMPLE_TARGET "anet_accelpp_${EXAMPLE_NAME}")
    list(APPEND ANET_ACCELPP_EXAMPLE_TARGETS ${EXAMPLE_TARGET})
endforeach()

add_custom_target(anet_accelpp_anet_accelpp_examples)
add_dependencies(anet_accelpp_anet_accelpp_examples ${ANET_ACCELPP_EXAMPLE_TARGETS})
