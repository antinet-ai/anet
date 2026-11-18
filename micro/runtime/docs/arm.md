<!--ts-->
* [Arm(R) IP support in Antinet runtime for Microcontrollers (ANET_MICRO_RUNTIME)](#arm-ip)
   * [Arm(R) Cortex(R)-M processor family](#cortex-m)
   * [CMSIS-NN optimized library](#cmsis-nn)
   * [Arm(R) Ethos(TM)-U microNPU family](#ethos-u)
   * [Arm(R) Corstone(TM)-300 FVP](#corstone-300)
<!--te-->

# Arm(R) IP support in Antinet runtime for Microcontrollers (ANET_MICRO_RUNTIME)

This doc outlines how to use Arm IP with ANET_MICRO_RUNTIME. The following sub chapters
contain more details of the respective IP.

## Arm(R) Cortex(R)-M processor family
Arm's Cortex-M processor support is fully integrated to ANET_MICRO_RUNTIME. To build a ANET_MICRO_RUNTIME
library for any Cortex-M processor, check out the [Cortex-M generic readme](removed-link).
Additionally, CMSIS-NN provides optimal performance executing machine learning
workloads on Cortex-M. See the [sub chapter CMSIS-NN](#cmsis-nn).


## CMSIS-NN optimized library
Common Microcontroller Software Interface Standard for Neural Networks
(CMSIS-NN) is a collection of efficient neural network kernels developed to
maximize performance on Cortex-M processors. The CMSIS-NN optimized kernels are
highly integrated to ANET_MICRO_RUNTIME. For more information how to utilize these kernels,
see [CMSIS-NN readme](removed-link).


## Arm(R) Ethos(TM)-U microNPU family
The Ethos-U microNPU (Neural Processing Unit) family consists of [Ethos-U55](https://www.arm.com/products/silicon-ip-cpu/ethos/ethos-u55)
and [Ethos-U65](https://www.arm.com/products/silicon-ip-cpu/ethos/ethos-u65).
Ethos-U55 is designed to accelerate ML inference in area-constrained embedded
and IoT devices, whereas Ethos-U65 extends its applicability to be used as a
Cortex-M subsystem to a larger Arm Cortex-A, Cortex-R and Neoverse-based system.

To get started with ANET_MICRO_RUNTIME and Ethos-U, see the [Ethos-U readme](removed-link).


## Arm(R) Corstone(TM)-300 FVP
[Corstone-300](https://developer.arm.com/Processors/Corstone-300) is a hardware
reference design based on the Arm Cortex-M55 processor, which integrates the
Ethos-U55 microNPU. The [Corstone-300 FVP](https://developer.arm.com/tools-and-software/open-source-software/arm-platforms-software/arm-ecosystem-fvps)
(Fixed Virtual Platform) is a model of the hardware which enables execution of
full software stacks ahead of silicon.

To get started with ANET_MICRO_RUNTIME and Corstone-300 FVP, see the [Corstone-300 readme](removed-link).

