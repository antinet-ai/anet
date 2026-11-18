# Settings for EMSDP target (ARC processor)

TARGET_ARCH := arc
ARC_TOOLCHAIN := mwdt


BUILD_ARC_MLI := false
ARC_MLI_PRE_COMPILED_TARGET := emsdp_em11d_em9d_dfss

MLI_LIB_DIR = arc_mli_package
$(eval $(call add_third_party_download,$(EMBARC_MLI_PRE_COMPILED_URL),$(EMBARC_MLI_PRE_COMPILED_MD5),$(MLI_LIB_DIR),))

TCF_FILE = $(PWD)/$(MAKEFILE_DIR)/downloads/$(MLI_LIB_DIR)/hw/emsdp_em11d_em9d_dfss.tcf

include $(MAKEFILE_DIR)/targets/arc/arc_common.inc

include $(MAKEFILE_DIR)/ext_libs/eyalroz_printf.inc
