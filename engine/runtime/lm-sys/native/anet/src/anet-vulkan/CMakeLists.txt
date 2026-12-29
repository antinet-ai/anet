cmake_minimum_required(VERSION 3.22.1)
if (POLICY CMP0147)
    # Parallel build custom build steps
    cmake_policy(SET CMP0147 NEW)
endif()

if (ANET_STATIC AND ANET_VULKAN_SHADERC_SHARED AND UNIX AND NOT APPLE AND NOT CYGWIN)
    message(FATAL_ERROR "ANET_STATIC uses -static and cannot link a shared Shaderc wrapper. Disable ANET_VULKAN_SHADERC_SHARED or ANET_STATIC.")
endif()

find_package(Vulkan REQUIRED)
# clang-cl's checked STL iterators break the Vulkan backend in Debug builds.
# Set the flag here so the separately built Shaderc library uses the same STL ABI.
if (MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    string(APPEND CMAKE_CXX_FLAGS " -D_ITERATOR_DEBUG_LEVEL=0")
endif()

include(cmake/shaderc.cmake)
anet_vk_add_shaderc()

if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # Parallel build object files
    add_definitions(/MP)
endif()

function(detect_host_compiler)
    if (CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
        find_program(HOST_C_COMPILER NAMES cl gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES cl g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    else()
        find_program(HOST_C_COMPILER NAMES gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    endif()
    set(HOST_C_COMPILER "${HOST_C_COMPILER}" PARENT_SCOPE)
    set(HOST_CXX_COMPILER "${HOST_CXX_COMPILER}" PARENT_SCOPE)
endfunction()

anet_add_backend_library(anet-vulkan
                         anet-vulkan.cpp
                         ../../include/anet-vulkan.h
                         anet-vulkan-types.h
                         anet-vulkan-push-constants.h
                         anet-vulkan-common.h
                         anet-vulkan-codegen.h
                         anet-vulkan-codegen.cpp
                         anet-vulkan-buffers.cpp
                         anet-vulkan-comm.cpp
                         anet-vulkan-debug.cpp
                        )

# hide symbols, so dlclosed duplicate copies cannot interpose them
set_target_properties(anet-vulkan PROPERTIES
                      CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN ON)

target_link_libraries(anet-vulkan PRIVATE Vulkan::Vulkan)
target_include_directories(anet-vulkan PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

if (ANET_VULKAN_CHECK_RESULTS)
    add_compile_definitions(ANET_VULKAN_CHECK_RESULTS)
    # the result-checking path computes a CPU reference graph via
    # anet_graph_compute_with_ctx(), which is defined in anet-cpu
    target_link_libraries(anet-vulkan PRIVATE anet-cpu)
endif()

if (ANET_VULKAN_DEBUG)
    add_compile_definitions(ANET_VULKAN_DEBUG)
endif()

if (ANET_VULKAN_MEMORY_DEBUG)
    add_compile_definitions(ANET_VULKAN_MEMORY_DEBUG)
endif()

if (ANET_VULKAN_SHADER_DEBUG_INFO)
    add_compile_definitions(ANET_VULKAN_SHADER_DEBUG_INFO)
endif()

if (ANET_VULKAN_VALIDATE)
    add_compile_definitions(ANET_VULKAN_VALIDATE)
endif()

if (ANET_VULKAN_RUN_TESTS)
    add_compile_definitions(ANET_VULKAN_RUN_TESTS)
    # the test path also calls anet_graph_compute_with_ctx() (anet-cpu)
    target_link_libraries(anet-vulkan PRIVATE anet-cpu)
endif()

# Set up toolchain for host compilation whether cross-compiling or not
if (CMAKE_CROSSCOMPILING)
    if (ANET_VULKAN_SHADERS_GEN_TOOLCHAIN)
        set(HOST_CMAKE_TOOLCHAIN_FILE ${ANET_VULKAN_SHADERS_GEN_TOOLCHAIN})
    else()
        detect_host_compiler()
        if (NOT HOST_C_COMPILER OR NOT HOST_CXX_COMPILER)
            message(FATAL_ERROR "Host compiler not found")
        else()
            message(STATUS "Host compiler: ${HOST_C_COMPILER} ${HOST_CXX_COMPILER}")
        endif()
        configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cmake/host-toolchain.cmake.in ${CMAKE_BINARY_DIR}/host-toolchain.cmake @ONLY)
        set(HOST_CMAKE_TOOLCHAIN_FILE ${CMAKE_BINARY_DIR}/host-toolchain.cmake)
    endif()
else()
    # For non-cross-compiling, use empty toolchain (use host compiler)
    set(HOST_CMAKE_TOOLCHAIN_FILE "")
endif()

include(ExternalProject)

if (CMAKE_CROSSCOMPILING)
    list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -DCMAKE_TOOLCHAIN_FILE=${HOST_CMAKE_TOOLCHAIN_FILE})
    message(STATUS "vulkan-shaders-gen toolchain file: ${HOST_CMAKE_TOOLCHAIN_FILE}")
endif()

ExternalProject_Add(
    vulkan-shaders-gen
    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/gen
    CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${CMAKE_BINARY_DIR}/$<CONFIG>
               -DCMAKE_INSTALL_BINDIR=.
               -DCMAKE_BUILD_TYPE=$<CONFIG>
               ${VULKAN_SHADER_GEN_CMAKE_ARGS}

    BUILD_COMMAND ${CMAKE_COMMAND} --build . --config $<CONFIG>
    BUILD_ALWAYS  TRUE

    # NOTE: When DESTDIR is set using Makefile generators and
    # "make install" triggers the build step, vulkan-shaders-gen
    # would be installed into the DESTDIR prefix, so it is unset
    # to ensure that does not happen.

    INSTALL_COMMAND ${CMAKE_COMMAND} -E env --unset=DESTDIR
                    ${CMAKE_COMMAND} --install . --config $<CONFIG>
)

set (_anet_vk_host_suffix $<IF:$<STREQUAL:${CMAKE_HOST_SYSTEM_NAME},Windows>,.exe,>)
set (_anet_vk_genshaders_dir "${CMAKE_BINARY_DIR}/$<CONFIG>")
set (_anet_vk_genshaders_cmd "${_anet_vk_genshaders_dir}/vulkan-shaders-gen${_anet_vk_host_suffix}")
set (_anet_vk_header     "${CMAKE_CURRENT_BINARY_DIR}/anet-vulkan-shaders.hpp")
set (_anet_vk_input_dir  "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders")

file(GLOB _anet_vk_shader_files CONFIGURE_DEPENDS "${_anet_vk_input_dir}/*.comp")
set_source_files_properties(${_anet_vk_shader_files} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(anet-vulkan PRIVATE ${_anet_vk_shader_files})

# Because external projects do not provide source-level tracking,
# the vulkan-shaders-gen sources need to be explicitly added to
# ensure that changes will cascade into shader re-generation.

file(GLOB _anet_vk_shaders_gen_sources
          CONFIGURE_DEPENDS "${_anet_vk_input_dir}/*.cpp"
                            "${_anet_vk_input_dir}/*.h")

set(variants "${CMAKE_CURRENT_BINARY_DIR}/anet-vulkan-shader-variants.cpp")
add_custom_command(
    OUTPUT ${_anet_vk_header} ${variants}
    COMMAND ${_anet_vk_genshaders_cmd} ${_anet_vk_header} ${variants}
    DEPENDS ${_anet_vk_shaders_gen_sources} vulkan-shaders-gen
    COMMENT "Generate Vulkan shader variant definitions"
    VERBATIM)

set(sources "${CMAKE_CURRENT_BINARY_DIR}/anet-vulkan-shader-sources.cpp")
file(GLOB includes CONFIGURE_DEPENDS "${_anet_vk_input_dir}/*.glsl")
add_custom_command(
    OUTPUT ${sources}
    COMMAND ${CMAKE_COMMAND} -DINPUT_DIR=${_anet_vk_input_dir} -DOUTPUT=${sources}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shader-sources.cmake
    DEPENDS ${_anet_vk_shader_files} ${includes} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shader-sources.cmake
    COMMENT "Embed Vulkan shader sources"
    VERBATIM)

target_sources(anet-vulkan PRIVATE ${_anet_vk_header} ${variants})
target_include_directories(anet-vulkan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
source_group("Generated Vulkan shaders" FILES ${_anet_vk_header} ${variants} ${sources})

if (ANET_VULKAN_SHADERC_SHARED)
    # A shared library exports only anet_vk_compile_shader_variant, so the Shaderc, glslang and SPIRV-Tools symbols cannot clash with other copies in a static link.
    add_library(anet-vulkan-shaderc SHARED anet-vulkan-shaderc.cpp ${sources})
    target_compile_definitions(anet-vulkan-shaderc PRIVATE ANET_VK_SHADERC_BUILD PUBLIC ANET_VK_SHADERC_SHARED)
    set_target_properties(anet-vulkan-shaderc PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    if (APPLE)
        target_link_options(anet-vulkan-shaderc PRIVATE "LINKER:-exported_symbol,_anet_vk_compile_shader_variant")
    elseif (CMAKE_EXECUTABLE_FORMAT STREQUAL "ELF")
        set(exports "${CMAKE_CURRENT_SOURCE_DIR}/cmake/shaderc.exports")
        target_link_options(anet-vulkan-shaderc PRIVATE "LINKER:--version-script=${exports}")
        set_property(TARGET anet-vulkan-shaderc APPEND PROPERTY LINK_DEPENDS "${exports}")
    endif()
    target_link_libraries(anet-vulkan-shaderc PRIVATE anet-vulkan::shaderc)
    target_link_libraries(anet-vulkan PRIVATE anet-vulkan-shaderc)
    install(TARGETS anet-vulkan-shaderc EXPORT anet-vulkan-shaderc-targets)
    install(EXPORT anet-vulkan-shaderc-targets NAMESPACE anet:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/anet)
else()
    target_sources(anet-vulkan PRIVATE anet-vulkan-shaderc.cpp ${sources})
    target_link_libraries(anet-vulkan PRIVATE anet-vulkan::shaderc)
endif()
