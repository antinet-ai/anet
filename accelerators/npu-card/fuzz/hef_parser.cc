// libFuzzer target for the NPU card runtime's model parser (specs/0104, CFU-1): the input is read
// as a compiled model from memory, as the card worker hands one over, and a model that parses has
// its network groups and stream descriptions read, which walks the parsed protobuf.
#include "anet_accel/hef.hpp"

#include <cstddef>
#include <cstdint>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    auto hef = anet_accel_rt::Hef::create(anet_accel_rt::MemoryView::create_const(data, size));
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
