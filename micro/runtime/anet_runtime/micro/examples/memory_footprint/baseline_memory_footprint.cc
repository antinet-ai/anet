#include "anet_runtime/micro/system_setup.h"

// This file provides a skeleton application without the ANET_MICRO_RUNTIME Framework
// (interpreter, memory planner etc). This is used to measure the bare minimum
// application code size of a specific target platform without the ANET_MICRO_RUNTIME
// Framework. Please see README.md for more information.
int main(int argc, char** argv) { anet_runtime::InitializeTarget(); }
