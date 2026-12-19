#if defined(_WIN32)
#define ANET_NPU_LM_TEST_EXPORT __declspec(dllexport)
#else
#define ANET_NPU_LM_TEST_EXPORT __attribute__((visibility("default")))
#endif

/* Indexed by the fake extension's ANET_NPU_LM_TEST_EVENT_* values. Kept here because
 * the host test links this library too, so both sides see one counter set. */
static int g_event_counts[2];

ANET_NPU_LM_TEST_EXPORT int anet_npu_lm_test_model_extension_dependency(void) {
    return 1;
}

ANET_NPU_LM_TEST_EXPORT void anet_npu_lm_test_record_event(int event) {
    if (event >= 0 && event < (int)(sizeof(g_event_counts) /
                                    sizeof(g_event_counts[0]))) {
        ++g_event_counts[event];
    }
}

ANET_NPU_LM_TEST_EXPORT int anet_npu_lm_test_event_count(int event) {
    if (event < 0 || event >= (int)(sizeof(g_event_counts) /
                                    sizeof(g_event_counts[0]))) {
        return -1;
    }
    return g_event_counts[event];
}
