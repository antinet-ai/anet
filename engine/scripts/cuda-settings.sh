# The CUDA settings of each engine variant (specs/0106, CRL-3), read by engine/scripts/build-cuda
# and engine/scripts/release.sh so a release is built exactly as the tested build was.
#
#   . engine/scripts/cuda-settings.sh
#   cuda_settings <cuda|cuda-jetpack6> <linux-x86_64|linux-aarch64>
#
# sets ANET_CUDA_COMPILER_VERSION (what `nvcc --version` reports as its release, V…),
# ANET_CUDA_ARCHITECTURES (CUDAARCHS), ANET_CUDA_FEATURES (the cargo features of anet-cli and
# anet-serve) and ANET_CUDA_EXPLAIN_FEATURE (the same variant's feature of anet-explain).

cuda_settings() {
  local variant="$1" platform="$2"
  case "$variant:$platform" in
    cuda:linux-x86_64 | cuda:linux-aarch64)
      ANET_CUDA_COMPILER_VERSION="13.4.92"
      ANET_CUDA_FEATURES="anet-cli/cuda,anet-serve/cuda"
      ANET_CUDA_EXPLAIN_FEATURE="cuda"
      # Turing (75) to Blackwell (121), with PTX for 120 so a newer GPU compiles the kernels at
      # load time (specs/0085 CUD-4).
      ANET_CUDA_ARCHITECTURES="75-real;80-real;86-real;89-real;90-real;100-real;120;121-real"
      if [ "$platform" = linux-aarch64 ]; then
        # Jetson Orin (87) and Thor (110) on JetPack 7.2 get real kernels only: its driver
        # (CUDA 13.2) cannot compile PTX made by this newer toolkit (specs/0102 JET-1).
        ANET_CUDA_ARCHITECTURES="$ANET_CUDA_ARCHITECTURES;87-real;110-real"
      fi
      ;;
    cuda-jetpack6:linux-aarch64)
      ANET_CUDA_COMPILER_VERSION="12.6.85"
      ANET_CUDA_FEATURES="anet-cli/jetpack6,anet-serve/jetpack6"
      ANET_CUDA_EXPLAIN_FEATURE="jetpack6"
      # JetPack 6 runs only on Orin (specs/0102 JET-3).
      ANET_CUDA_ARCHITECTURES="87-real"
      ;;
    *)
      echo "cuda-settings: no CUDA variant $variant for $platform" >&2
      return 1
      ;;
  esac
}
