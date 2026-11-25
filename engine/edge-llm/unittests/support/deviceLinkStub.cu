// Empty CUDA translation unit that gives each test executable a device-link
// step. anetEdgeLlmCore is compiled with separable compilation, so an executable
// that pulls one of its .cu members through a host-side call also inherits that
// member's `__cudaRegisterLinkedBinary_*` reference, which only a device link
// resolves. A target built purely from .cpp sources gets no such step.
//
// The same stub exists for the Python bindings; see
// python/nanobind/device_link_stub.cu.
