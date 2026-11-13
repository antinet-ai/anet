# Common sources (always compiled)
set(MEM_COMMON_SOURCES
    FixedBlockPool.cc    FixedBlockPool.h
    MemoryPoolMng.cc     MemoryPoolMng.h
    AllocatorCpu.cc      AllocatorCpu.h
    Allocator.h
    Block.h
    IDeviceContext.h
    DeviceContext.h
)

# Backend-specific sources — CMake selects which files to compile
if(ANET_VISION_NN_USE_SOPHON_BACKEND)
    set(MEM_BACKEND_SOURCES
        AllocatorSophon.cc   AllocatorSophon.h
        DeviceContextSophon.cc
    )
else()
    set(MEM_BACKEND_SOURCES
        DeviceContextCpu.cc
    )
endif()

add_library(anet_vision_mem OBJECT ${MEM_COMMON_SOURCES} ${MEM_BACKEND_SOURCES})

# Project headers (mem/ and util/ via src/)
target_include_directories(anet_vision_mem PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(anet_vision_mem PRIVATE anet_vision_common)
if(ANET_VISION_NN_USE_SOPHON_BACKEND)
    target_link_libraries(anet_vision_mem PRIVATE bmlib)
endif()
