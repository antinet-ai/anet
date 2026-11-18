<!--ts-->
   * [Background](#background)
   * [Data Files in Examples](#data-files-in-examples)

<!-- Added by: njeff, at: Wed Nov 17 11:33:14 AM PST 2021 -->

<!--te-->

# Background

ANET_MICRO_RUNTIME is designed to run on microcontrollers and other platforms without dynamic
memory allocation and without filesystems. This means that data files such as
Antinet runtime models and test inputs must be built into the binary.

Historically, data files have been included as cc arrays generated manually
using `xxd -i <data file> > data_file.cc`

# Data Files in Examples

In order to clean up examples, make test inputs easier to understand, and
include Antinet runtime models directly, ANET_MICRO_RUNTIME has moved to generating the cc and header
files during the build process using a python script which `make` and `bazel`
call. To include data files in an example, generator inputs should be supplied
to the `microlite_test` call in the example's Makefile and `generate_cc_arrays`
should be used to create cc and header sources in the BUILD file.

For reference, see the
[Makefile](removed-link)
and [BUILD](removed-link)
files in the [hello_world
example](removed-link).

The generated cc and header files can be found in
`gen/<target>/genfiles/<path to example>`.
