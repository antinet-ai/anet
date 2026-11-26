# Core staging policy (anet_chat_stage.c: portable, host_test/) and the device boot shared by
# firmware/app and firmware/chat (anet_chat_boot.c: pack mmap, PSRAM arena + flash spill, autoload).
idf_component_register(
    SRCS "anet_chat_stage.c" "anet_chat_boot.c"
    INCLUDE_DIRS "include"
    REQUIRES anet_chat
    PRIV_REQUIRES esp_partition esp_timer heap esp_rom)
