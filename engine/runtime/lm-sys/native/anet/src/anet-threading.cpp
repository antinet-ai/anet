#include "anet-threading.h"
#include <mutex>

std::mutex anet_critical_section_mutex;

void anet_critical_section_start() {
    anet_critical_section_mutex.lock();
}

void anet_critical_section_end(void) {
    anet_critical_section_mutex.unlock();
}
