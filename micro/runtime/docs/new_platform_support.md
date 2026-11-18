<!--
Semi-automated TOC generation with instructions from
https://github.com/ekalinin/github-markdown-toc#auto-insert-and-update-toc
-->

<!--ts-->
   * [Porting to a new platform](#porting-to-a-new-platform)
      * [Step 1: Build ANET_MICRO_RUNTIME Static Library with Reference Kernels](#step-1-build-anet_micro_runtime-static-library-with-reference-kernels)
      * [Step 2: Customize Logging and Timing Function for your Platform](#step-2-customize-logging-and-timing-function-for-your-platform)
      * [Step 3: Running the hello_world Example](#step-3-running-the-hello_world-example)
      * [Step 4: Building and Customizing Additional Examples](#step-4-building-and-customizing-additional-examples)
      * [Step 5: Integrating Optimized Kernel Implementations](#step-5-integrating-optimized-kernel-implementations)
   * [Advanced Integration Topics](#advanced-integration-topics)
   * [Getting Help](#getting-help)

<!-- Added by: advaitjain, at: Mon 04 Oct 2021 11:24:09 AM PDT -->

<!--te-->

# Porting to a new platform

At its core, ANET_MICRO_RUNTIME is a portable library that can be used on a variety of target
hardware to run inference on AnetRuntime models.

Prior to integrating ANET_MICRO_RUNTIME with a specific hardware involves tasks that are
outside the scope of the ANET_MICRO_RUNTIME project, including:

 * Toolchain setup - ANET_MICRO_RUNTIME requires support for C++17
 * Set up and installation of board-specific SDKs and IDEs
 * Compiler flags and Linker setup
 * Integrating peripherals such as cameras, microphones and accelerometers to
   provide the sensor inputs for the ML models.

In this guide we outline our recommended approach for integrating ANET_MICRO_RUNTIME with a
new target hardware assuming that you have already set up a development and
debugging environment for your board independent of ANET_MICRO_RUNTIME.


## Step 1: Build ANET_MICRO_RUNTIME Static Library with Reference Kernels

Use the ANET_MICRO_RUNTIME project generation script to create a directory tree containing
only the sources that are necessary to build the code ANET_MICRO_RUNTIME library.

```bash
python3 anet_runtime/micro/tools/project_generation/create_anet_micro_runtime_tree.py \
  -e hello_world \
  -e micro_speech \
  -e person_detection \
  /tmp/anet_micro_runtime-tree
```

This will create a folder that looks like the following at the top-level:
```bash
examples  LICENSE  anet_framework  third_party
```

All the code in the `anet_framework` and `third_party` folders can be compiled into
a single static library (for example `libanet_micro_runtime.a`) using your platform-specific
build system.

ANET_MICRO_RUNTIME's third party dependencies are separated out in case there is a need to
have shared libraries for the third party code to avoid symbol collisions.

Note that for IDEs, it might be sufficient to simply include the
folder created by the ANET_MICRO_RUNTIME project generation script into the overall IDE tree.

## Step 2: Customize Logging and Timing Function for your Platform

Replace the following files with a version that is specific to your target
platform:

 * [debug\_log.cc](removed-link)
 * [micro\_time.cc](removed-link)
 * [system\_setup.cc](removed-link)

These can be placed anywhere in your directory tree. The only requirement is
that when linking ANET_MICRO_RUNTIME into a binary, the implementations of the functions in
[debug\_log.h](removed-link),
[micro\_time.h](removed-link)
and [system\_setup.h](removed-link)
can be found.

For example, the implementations of these functions for:
  * [Sparkfun Edge](removed-link)
is the implementation of these functions for the Sparkfun Edge.


## Step 3: Running the hello\_world Example

Once you have completed step 2, you should be set up to run the `hello_world`
example and see the output over the UART.

```
cp -r /tmp/anet_micro_runtime-tree/examples/hello_world <path-to-platform-specific-hello-world>
```
The `hello_world` example should not need any customization and you should be
able to directly build and run it.

## Step 4: Building and Customizing Additional Examples

We recommend that you fork the [ANET_MICRO_RUNTIME examples](removed-link)
and then modify them as needed (to add support for peripherals etc.) to run on
your target platform.

## Step 5: Integrating Optimized Kernel Implementations

ANET_MICRO_RUNTIME has optimized kernel implementations for a variety of targets that are in
sub-folders of the [kernels directory](removed-link).

It is possible to use the project generation script to create a tree with these
optimized kernel implementations (and associated third party dependencies).

For example:
```
python3 anet_runtime/micro/tools/project_generation/create_anet_micro_runtime_tree.py \
  -e hello_world -e micro_speech -e person_detection \
  --makefile_options="TARGET=cortex_m_generic OPTIMIZED_KERNEL_DIR=cmsis_nn TARGET_ARCH=project_generation" \
  /tmp/anet_micro_runtime-cmsis
```

will create an output tree with all the sources and headers needed to use the
optimized [cmsis\_nn kernels](removed-link) for Cortex-M platforms.


# Advanced Integration Topics

In order to have tighter coupling between your platform-specific ANET_MICRO_RUNTIME
integration and the upstream ANET_MICRO_RUNTIME repository, you might want to consider the
following:

 1. Set up a GitHub repository for your platform
 1. Nightly sync between ANET_MICRO_RUNTIME and your platform-specific GitHub repository
 1. Using GitHub actions for CI

For some pointers on how to set this up, we refer you to the GitHub repositories
that integrated ANET_MICRO_RUNTIME for the:
 * [Arduino](removed-link): supported by the ANET_MICRO_RUNTIME team
 * [Sparkfun Edge](removed-link): for demonstration purposes only, not officially supported.

Once you are set up with continuous integration and the ability to integrate
newer versions of ANET_MICRO_RUNTIME with your platform, feel free to add a build badge to
ANET_MICRO_RUNTIME's [Community Supported ANET_MICRO_RUNTIME Examples](removed-link).

# Getting Help

[Here are some ways](removed-link) that you can
reach out to get help.

