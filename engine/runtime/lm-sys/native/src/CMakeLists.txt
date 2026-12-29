lm_add_compile_flags()

#
# libraries
#

# lm

file(GLOB LM_MODELS_SOURCES "models/*.cpp")

set(LM_CORE_SOURCES
    lm.cpp
    lm-adapter.cpp
    lm-arch.cpp
    lm-batch.cpp
    lm-chat.cpp
    lm-context.cpp
    lm-cparams.cpp
    lm-grammar.cpp
    lm-graph.cpp
    lm-hparams.cpp
    lm-impl.cpp
    lm-io.cpp
    lm-kv-cache.cpp
    lm-kv-cache-iswa.cpp
    lm-kv-cache-dsa.cpp
    lm-kv-cache-dsa-iswa.cpp
    lm-kv-cache-msa.cpp
    lm-kv-cache-dsv4.cpp
    lm-memory.cpp
    lm-moe-cache.cpp
    lm-memory-hybrid.cpp
    lm-memory-hybrid-iswa.cpp
    lm-memory-hybrid-idx.cpp
    lm-memory-recurrent.cpp
    lm-mmap.cpp
    lm-model-loader.cpp
    lm-model-saver.cpp
    lm-model.cpp
    lm-quant.cpp
    lm-sampler.cpp
    lm-vocab.cpp
    lm-vocab-regex.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(lm
            ../include/lm.h
            ${LM_CORE_SOURCES}
            unicode.h
            ${LM_MODELS_SOURCES}
            )

set_target_properties(lm PROPERTIES
    VERSION ${LM_VERSION_BASE}
    SOVERSION ${LM_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LM_CORE_SOURCES} ../include/lm.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(lm-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/lm-version.h @ONLY)

target_include_directories(lm PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(lm PUBLIC ../include)
target_compile_features   (lm PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(lm PUBLIC anet PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(lm PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(lm PRIVATE LM_BUILD)
    target_compile_definitions(lm PUBLIC  LM_SHARED)
endif()
