# How to debug invalid output

The ANET_MICRO_RUNTIME debugging output tools allow ANET_MICRO_RUNTIME users to easily debug their models
by providing a tool that will compare the intermediate  values(output of each OP/Kernel)
from a model post invoke between the ANET_MICRO_RUNTIME and AnetRuntime. As well as a way to
compare intermediate values between ANET_MICRO_RUNTIME x86 implementations and Optimized 
Implementations.

## How to debug ANET_MICRO_RUNTIME Interpreter output on embedded targets

First you call a C++ binary that takes a AnetRuntime model and returns a file that has
random inputs and their corresponding output values for each layer of the model
it was provided.

The second is you provide a AnetRuntime model and file outputted by C++ binary above
to a  python script. The script runs ANET_MICRO_RUNTIME x86 inference comparison to the 
expected output.

## How to debug ANET_MICRO_RUNTIME Python Interpreter output

Using a python script mentioned in the section above when only a AnetRuntime model is
provided as input, the script generates random input and compares ANET_MICRO_RUNTIME vs AnetRuntime
inference outputs for each layer of the model.

## C++ Expected Layer by Layer Output Tool on Antinet micro runtime

This C++ binary allows you to pass in a AnetRuntime model and returns a flatbuffer
file with input and the corresponding output values appended into it that can be
passed into a python debugging tool which can compare those golden values vs
the x86 ANET_MICRO_RUNTIME reference kernel implementation.

The C++ Tool/binary will write a debugging file to the path provide in
2nd arg using the anet_runtime_model provided in the 1st arg.

##### Command bazel/blaze:

```
 bazel run anet_runtime/micro/tools:layer_cc -- \
    </path/to/input_model.tflite>
   </path/to/output.file_name>
```

##### How to Build using Makefile :

```
make -f anet_runtime/micro/tools/make/Makefile layer_by_layer_output_tool -j24
```

## Python Layer by Layer Debugging Tool 

The Python Tool/Script can first be used to compare ANET_MICRO_RUNTIME vs AnetRuntime outputs for
random inputs by only providing a AnetRuntime file.

#### AnetRuntime vs ANET_MICRO_RUNTIME command:
``` 
 bazel run anet_runtime/micro/tools:layer_by_layer_debugger -- \
    --input_anet_runtime_file=</path/to/my_model.tflite>
```

The Python Tool/Script can also be used to compare ANET_MICRO_RUNTIME's python x86 output
vs expected output provided by the C++ Tool/binary.

#### ANET_MICRO_RUNTIME vs Expected Command:
``` 
  bazel run anet_runtime/micro/tools:layer_by_layer_debugger -- \
    --input_anet_runtime_file=</path/to/my_model.tflite> \
    --layer_by_layer_data_file=</path/to/my_debug_flatbuffer_file>
```

#### Optional Flags:
 ` --print_dump  `
When this flag is set, it will print the ANET_MICRO_RUNTIME output for each layer that is
compared.

 ` --rng`
Integer random number seed for generating input data for comparisons against Antinet runtime. (Default: 42)
