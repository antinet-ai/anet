# Shared ANET_CHAT runtime (portable C in runtime/) plus ESP32-specific helpers.
# ANET_CHAT_HOT (IRAM placement) is defined in runtime/anet_chat_kernels.h under ESP_PLATFORM.
idf_component_register(
    SRCS "../../../runtime/anet_chat_kernels.c" "../../../runtime/anet_chat_pack.c" "../../../runtime/anet_chat.c"
         "../../../runtime/anet_chat_tok.c" "../../../runtime/anet_dialogue.c"
         "anet_chat_dual.c"
    INCLUDE_DIRS "../../../runtime" "include"
    REQUIRES freertos)
# Float determinism (global constraints): no multiply-add contraction (GCC/Xtensa fuses into
# madd.s by default), so device float results are bit-identical to the host build.
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off)
