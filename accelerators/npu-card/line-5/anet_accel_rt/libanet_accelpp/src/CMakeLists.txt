cmake_minimum_required(VERSION 3.11)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

add_subdirectory(anet_acceltracker)

set(ANET_ACCELPP_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/anet_acceltracker.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/status.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/platform.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../include/expected.hpp
)

add_library(anet_accelpp SHARED $<TARGET_OBJECTS:anet_acceltracker_internal>)
target_include_directories(anet_accelpp
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(anet_accelpp PRIVATE Eigen3::Eigen)
set_target_properties(anet_accelpp PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${ANET_ACCEL_PP_MAJOR_VERSION}
    PUBLIC_HEADER "${ANET_ACCELPP_PUBLIC_HEADERS}"
)

install(TARGETS anet_accelpp
    EXPORT AnetAccelPPTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    PUBLIC_HEADER DESTINATION include
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

set(CMAKE_SCRIPTS_DIR ${CMAKE_CURRENT_BINARY_DIR})
configure_package_config_file(${CMAKE_CURRENT_SOURCE_DIR}/../Config.cmake.in
    "${CMAKE_SCRIPTS_DIR}/AnetAccelPPConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetAccelPP
)
write_basic_package_version_file(
    "${CMAKE_SCRIPTS_DIR}/AnetAccelPPConfigVersion.cmake"
    VERSION "${ANET_ACCEL_PP_MAJOR_VERSION}.${ANET_ACCEL_PP_MINOR_VERSION}.${ANET_ACCEL_PP_REVISION_VERSION}"
    COMPATIBILITY SameMajorVersion
)

# Support builds without installation
set(AnetAccelPP_DIR "${CMAKE_SCRIPTS_DIR}" PARENT_SCOPE)

install(FILES
        "${CMAKE_SCRIPTS_DIR}/AnetAccelPPConfig.cmake"
        "${CMAKE_SCRIPTS_DIR}/AnetAccelPPConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetAccelPP
    COMPONENT libanet_accelpp
)
install(EXPORT AnetAccelPPTargets
    FILE AnetAccelPPTargets.cmake
    NAMESPACE AnetAccelPP::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/AnetAccelPP
    COMPONENT libanet_accelpp
)
