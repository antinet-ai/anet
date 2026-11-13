add_library(anet_vision_infer OBJECT
    AiClassifierForward.cc
    AiClassifierUnify.cc            AiClassifierUnify.h
    AiCommon.cc                     AiCommon.h
    AiCommonHelper.cc
    AiComponment.cc                 AiComponment.h
    AiDetectInterface.cc            AiDetectInterface.h
    AiDetectorUnify.cc              AiDetectorUnify.h
    AiLandmarkInterface.cc          AiLandmarkInterface.h
    AiLandmarkerUnify.cc            AiLandmarkerUnify.h
    AiOcrWordClassifierUnify.cc     AiOcrWordClassifierUnify.h
    AiRecognizerInterface.cc        AiRecognizerInterface.h
    AiRecognizerUnify.cc            AiRecognizerUnify.h
    AiTrackerUnify.cc               AiTrackerUnify.h
    BmodelTool.cc                   BmodelTool.h
    DinoDetectorUnify.cc            DinoDetectorUnify.h
    InferPoolTypes.h
    Qwen3VLUnify.cc                 Qwen3VLUnify.h
    Sam2SegmenterUnify.cc           Sam2SegmenterUnify.h
)

# Project headers
target_include_directories(anet_vision_infer PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(anet_vision_infer PRIVATE anet_vision_common)

# Backend link dependencies used by AiComponment.cc and BmodelTool.cc
if(ANET_VISION_NN_USE_SOPHON_BACKEND)
    target_link_libraries(anet_vision_infer PRIVATE bmlib bmcv)
endif()

if(ANET_VISION_NN_USE_CPU_BACKEND)
    target_link_libraries(anet_vision_infer PRIVATE onnxruntime)
endif()

if(ANET_VISION_NN_USE_RKLLM_BACKEND)
    target_sources(anet_vision_infer PRIVATE RkllmVlmBackend.cc RkllmVlmBackend.h VlmEvaluationImage.h)
    set_source_files_properties(RkllmVlmBackend.cc PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    target_link_libraries(anet_vision_infer PRIVATE rknnrt rkllmrt)
    if(ANET_VISION_MODEL_GUARD)
        target_compile_definitions(anet_vision_infer PRIVATE ANET_VISION_HAS_MODEL_GUARD=1)
        target_link_libraries(anet_vision_infer PRIVATE ${ANET_VISION_MODEL_GUARD_LINK_TARGET})
    endif()
elseif(ANET_VISION_NN_USE_RKNN_BACKEND)
    target_link_libraries(anet_vision_infer PRIVATE rknnrt)
endif()
