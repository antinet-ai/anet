# Add URLs and MD5 checksums for third-party libraries here.
# We use mirror.anet_framework.org to cache copies of third-party files,
# but this is just an optimization applied manually by reference framework
# engineers, so add non-mirrored URLs if you need to update this
# in a pull request and we'll periodically copy them and update
# the URL.

ifeq ($(HOST_OS),osx)
  RISCV_TOOLCHAIN_URL := "removed-link"
  RISCV_TOOLCHAIN_MD5 := "2ac2fa00618b9ab7fa0c7d0ec173de94"
else
  RISCV_TOOLCHAIN_URL := "removed-link"
  RISCV_TOOLCHAIN_MD5="2366b7afe36a54dc94fb0ff8a0830934"
endif

ifneq ($(filter $(ARC_TAGS), mli20_experimental),)
EMBARC_MLI_URL := "https://github.com/foss-for-synopsys-dwc-arc-processors/embarc_mli/archive/refs/tags/Release_2.0.zip"
EMBARC_MLI_MD5 := "13dcc1ea81ed836326a616e7e842ae4d"
else
EMBARC_MLI_URL := "https://github.com/foss-for-synopsys-dwc-arc-processors/embarc_mli/archive/refs/tags/Release_1.1.zip"
EMBARC_MLI_MD5 := "22555d76097727b00e731563b42cb098"
endif

EMBARC_MLI_PRE_COMPILED_URL := "https://github.com/foss-for-synopsys-dwc-arc-processors/embarc_mli/releases/download/Release_1.1/embARC_MLI_package.zip"
EMBARC_MLI_PRE_COMPILED_MD5 := "173990c2dde4efef6a2c95b92d1f0244"
