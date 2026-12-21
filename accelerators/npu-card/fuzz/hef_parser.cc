// libFuzzer target for the NPU card runtime's model parser (specs/0104, CFU-1): the input is read
// as a compiled model from memory, as the card worker hands one over, and a model that parses has
// its network groups and stream descriptions read, which walks the parsed protobuf.
#include "anet_accel/hef.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <unordered_set>

namespace {

template <typename T, typename = void>
struct HasParseHefForTransfer : std::false_type {};

template <typename T>
struct HasParseHefForTransfer<
    T,
    std::void_t<decltype(T::parse_hef_for_transfer(
        std::declval<const anet_accel_rt::MemoryView &>(),
        std::declval<const std::unordered_set<std::string> &>()))>> : std::true_type {};

template <typename HefT>
void fuzz_parse_for_transfer(const anet_accel_rt::MemoryView &view)
{
    if constexpr (HasParseHefForTransfer<HefT>::value) {
        static const std::unordered_set<std::string> local_resources = {
            "tokenizer",
            "hailo-config.json",
        };
        auto transfer = HefT::parse_hef_for_transfer(view, local_resources);
        (void)transfer;
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const auto view = anet_accel_rt::MemoryView::create_const(data, size);
    fuzz_parse_for_transfer<anet_accel_rt::Hef>(view);
    auto hef = anet_accel_rt::Hef::create(view);
    if (!hef) {
        return 0;
    }
    for (const auto &name : hef->get_network_groups_names()) {
        auto streams = hef->get_all_stream_infos(name);
        auto inputs = hef->get_input_vstream_infos(name);
        auto outputs = hef->get_output_vstream_infos(name);
        (void)streams;
        (void)inputs;
        (void)outputs;
    }
    return 0;
}
