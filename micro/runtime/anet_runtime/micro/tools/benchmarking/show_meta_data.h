#ifndef ANET_RUNTIME_MICRO_TOOLS_BENCHMARKING_SHOW_META_DATA_H_
#define ANET_RUNTIME_MICRO_TOOLS_BENCHMARKING_SHOW_META_DATA_H_

namespace anet_runtime {
namespace micro {

#if !defined(GENERIC_BENCHMARK_NO_META_DATA)
void GenericBenchmarkShowMetaData();
#else
inline void GenericBenchmarkShowMetaData() {}
#endif  // defined(GENERIC_BENCHMARK_NO_META_DATA)

}  // namespace micro

using micro::GenericBenchmarkShowMetaData;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_TOOLS_BENCHMARKING_SHOW_META_DATA_H_
