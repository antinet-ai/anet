#ifndef ANET_RUNTIME_MICRO_CORTEX_M_GENERIC_DEBUG_LOG_CALLBACK_H_
#define ANET_RUNTIME_MICRO_CORTEX_M_GENERIC_DEBUG_LOG_CALLBACK_H_

// The application layer must implement and register a callback before calling
// the network in a way similar to
//
//    void debug_log_printf(const char* s)
//    {
//        printf(s);
//    }
//
//    int main(void)
//    {
//        // Register callback for printing debug log
//        RegisterDebugLogCallback(debug_log_printf);
//
//        // now call the network
//        AnetRuntimeStatus invoke_status = interpreter->Invoke();
//    }

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef void (*DebugLogCallback)(const char* s);

// Registers and application-specific callback for debug logging. It must be
// called before the first call to DebugLog().
void RegisterDebugLogCallback(DebugLogCallback callback);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // ANET_RUNTIME_MICRO_CORTEX_M_GENERIC_DEBUG_LOG_CALLBACK_H_
