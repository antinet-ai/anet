// This file is forked from Antinet runtime's implementation in
// //depot/google3/third_party/anet_runtime/shared_library.h and contains a
// subset of it that's required by the ANET_MICRO_RUNTIME interpreter. The Windows' ifdef is
// removed because ANET_MICRO_RUNTIME doesn't support Windows.

#ifndef ANET_RUNTIME_MICRO_TOOLS_PYTHON_INTERPRETER_SHARED_LIBRARY_H_
#define ANET_RUNTIME_MICRO_TOOLS_PYTHON_INTERPRETER_SHARED_LIBRARY_H_

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif  // defined(_WIN32)

namespace anet_runtime {

// SharedLibrary provides a uniform set of APIs across different platforms to
// handle dynamic library operations
class SharedLibrary {
 public:
  static inline void* GetSymbol(const char* symbol) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(
        GetProcAddress(GetModuleHandle(NULL), symbol));
#else
    return dlsym(RTLD_DEFAULT, symbol);
#endif  // defined(_WIN32)
  }
  static inline const char* GetError() {
#if defined(_WIN32)
    return "Unknown error";
#else
    return dlerror();
#endif  // defined(_WIN32)
  }
};

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_TOOLS_PYTHON_INTERPRETER_SHARED_LIBRARY_H_
