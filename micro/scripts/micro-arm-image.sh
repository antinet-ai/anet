# Builds the micro tier's Arm build image for this machine's architecture (specs/0074 ETU-6,
# specs/0132 F4-9) and sets $image and $platform. Sourced by run-npu-suite and run-stm32f401-suite,
# which set $repository and $caller first.
build_micro_arm_image() {
  local downloads="$repository/vendor/micro-npu-downloads"
  local host_platform base toolchain toolchain_sha256 corstone300 corstone300_sha256 corstone320 \
    corstone320_sha256 archive image_log
  host_platform="linux/amd64"
  case "$(uname -m)" in
    arm64|aarch64) host_platform="linux/arm64" ;;
    x86_64) ;;
    *) echo "$caller: unsupported host $(uname -m)" >&2; return 2 ;;
  esac
  platform="${ANET_MICRO_NPU_PLATFORM:-$host_platform}"
  case "$platform" in
    linux/arm64)
      base="ubuntu@sha256:c92376659a7f14cc1f51615d73c9f4b7d8e18d59f370e02b4ed683ab4485c66c"
      toolchain="arm-gnu-toolchain-15.2.rel1-aarch64-arm-none-eabi.tar.xz"
      toolchain_sha256="d061559d814b205ed30c5b7c577c03317ec447ca51cd5a159d26b12a5bbeb20c"
      corstone300="FVP_Corstone_SSE-300_11.27_42_Linux64_armv8l.tgz"
      corstone300_sha256="32a5e84d5f5e39c2832beda5747b2cba0deafee1ac8e3909d7c3fbcad844d031"
      corstone320="FVP_Corstone_SSE-320_11.32.cs320_4_Linux_armv8.tar.gz"
      corstone320_sha256="03762ae05ca4a9bae51615b9539f58d2fa131735470fee5e67fd5d7fb0ae18b4"
      ;;
    linux/amd64)
      base="ubuntu@sha256:77eb101c607d6e3d4f5ad0c8a02c2136c689b98aba1f359e6502ba517e5c57ec"
      toolchain="arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi.tar.xz"
      toolchain_sha256="597893282ac8c6ab1a4073977f2362990184599643b4c5ee34870a8215783a16"
      corstone300="FVP_Corstone_SSE-300_11.27_42_Linux64.tgz"
      corstone300_sha256="6dfba80132b38a6c281948b12724dd0f8568572d56e549c73566275c4f273849"
      corstone320="FVP_Corstone_SSE-320_11.32.cs320_4_Linux_x86.tar.gz"
      corstone320_sha256="db7596524a3aaefa1968f6c53482a001483b232973bb669730d849f54f37adcc"
      ;;
    *) echo "$caller: unsupported platform $platform; expected linux/arm64 or linux/amd64" >&2; return 2 ;;
  esac
  for archive in "$toolchain" "$corstone300" "$corstone320"; do
    if [ ! -f "$downloads/$archive" ]; then
      echo "$caller: $downloads/$archive is missing; download it from developer.arm.com" >&2
      return 1
    fi
  done

  image="anet-micro-npu:0074-${platform#linux/}"
  if ! image_log=$(docker build --platform "$platform" -t "$image" -f "$repository/micro/docker/npu.Dockerfile" \
      --build-arg "BASE_IMAGE=$base" \
      --build-arg "TOOLCHAIN_ARCHIVE=$toolchain" --build-arg "TOOLCHAIN_SHA256=$toolchain_sha256" \
      --build-arg "CORSTONE300_ARCHIVE=$corstone300" --build-arg "CORSTONE300_SHA256=$corstone300_sha256" \
      --build-arg "CORSTONE320_ARCHIVE=$corstone320" --build-arg "CORSTONE320_SHA256=$corstone320_sha256" \
      "$downloads" 2>&1); then
    echo "$image_log" >&2
    echo "$caller: the image did not build" >&2
    return 1
  fi
}
