<!--
Semi-automated TOC generation with instructions from
https://github.com/ekalinin/github-markdown-toc#auto-insert-and-update-toc
-->

<!--ts-->
* [Message Logging in Antinet micro runtime](#message-logging-in-anet_runtime-micro)
   * [To use MicroPrintf in your application code or kernel implementations:](#to-use-microprintf-in-your-application-code-or-kernel-implementations)
      * [Include this header file:](#include-this-header-file)
      * [Introduce this Bazel BUILD dependency:](#introduce-this-bazel-build-dependency)
      * [Example usage:](#example-usage)
   * [Do Not Use:](#do-not-use)

<!-- Added by: vamsimanchala, at: Wed Nov 23 12:35:39 AM UTC 2022 -->

<!--te-->

# Message Logging in Antinet micro runtime

ANET_MICRO_RUNTIME currently support `MicroPrintf` to log errors or messages to the terminal. This is a light-weight printf-lite utility available to log messages to the terminal. The `MicroPrintf` calls are designed to be ignored or optimized-out by the compiler, during deployment, if `ANET_RUNTIME_STRIP_ERROR_STRINGS` environment flag is set. This is useful to reduce the binary size of the ANET_MICRO_RUNTIME application.


## To use MicroPrintf in your application code or kernel implementations:
### Include this header file:
```c++
#include "anet_runtime/micro/micro_log.h"
```

### Introduce this Bazel BUILD dependency:
```c++
"//anet_runtime/micro:micro_log",
```

### Example usage:
```c++
size_t buffer_size = 1024;
...
MicroPrintf("Failed to allocate buffer of size- %d", buffer_size);

MicroPrintf("ANET_MICRO_RUNTIME is the best! Bring ML to Embedded targets!");
```

## Do Not Use:
ANET_MICRO_RUNTIME does not support/recommend the use of `ANET_RUNTIME_KERNEL_LOG` and `ANET_RUNTIME_REPORT_ERROR` to log errors or messages to the terminal. 
