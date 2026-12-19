lm_add_compile_flags()

#
# libraries
#

# lm

file(GLOB LM_MODELS_SOURCES "models/*.cpp")

add_library(lm
            ../include/lm.h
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
            lm-kv-cache-dsv4.cpp
            lm-memory.cpp
            lm-memory-hybrid.cpp
            lm-memory-hybrid-iswa.cpp
            lm-memory-recurrent.cpp
            lm-mmap.cpp
            lm-model-loader.cpp
            lm-model-saver.cpp
            lm-model.cpp
            lm-quant.cpp
            lm-sampler.cpp
            lm-vocab.cpp
            unicode-data.cpp
            unicode.cpp
            unicode.h
            ${LM_MODELS_SOURCES}
            )

set_target_properties(lm PROPERTIES
    VERSION ${LM_INSTALL_VERSION}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
)

target_include_directories(lm PRIVATE .)
target_include_directories(lm PUBLIC ../include)
target_compile_features   (lm PRIVATE cxx_std_17) # don't bump

target_link_libraries(lm PUBLIC anet)

if (BUILD_SHARED_LIBS)
    set_target_properties(lm PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(lm PRIVATE LM_BUILD)
    target_compile_definitions(lm PUBLIC  LM_SHARED)
endif()
