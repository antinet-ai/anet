/* A check that stops the board when an ESP-IDF call fails, in every build. ESP-IDF's own
 * ESP_ERROR_CHECK compiles to nothing when NDEBUG is defined, as it is in every Release build of
 * the micro tree, so a failed allocation or driver start went on unnoticed (found on the original
 * ESP32 on 2026-12-01, specs/0122: a refused 148 KB allocation left the link service NULL).
 * esp_system_abort names the failed call and restarts the board. Shared by the Espressif images. */
#ifndef ANET_ESP_REQUIRE_H_
#define ANET_ESP_REQUIRE_H_

#include "esp_err.h"
#include "esp_system.h"

static inline void anet_esp_require(esp_err_t result, const char* call) {
  if (result != ESP_OK) {
    esp_system_abort(call);
  }
}

#define ANET_ESP_REQUIRE(call) anet_esp_require((call), #call)

#endif  // ANET_ESP_REQUIRE_H_
