// The check a relocatable model passes before the STM32N6 backend installs it (specs/0105, N6-3):
// an Ed25519 signature, under the device key, over "anet micro model v1\n" followed by the
// model's SHA-512. The message is the one anet-trust's micro_model module signs.
#ifndef ANET_MICRO_STM32N6_MODEL_SIGNATURE_H_
#define ANET_MICRO_STM32N6_MODEL_SIGNATURE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ANET_MICRO_N6_SIGNATURE_BYTES 64
#define ANET_MICRO_N6_DEVICE_KEY_BYTES 32
#define ANET_MICRO_N6_DIGEST_BYTES 64

typedef enum {
  ANET_MICRO_N6_OK = 0,
  ANET_MICRO_N6_INVALID_ARGUMENT,
  ANET_MICRO_N6_SIGNATURE_INVALID,
  ANET_MICRO_N6_MODEL_CHANGED,
  ANET_MICRO_N6_NOT_RELOCATABLE,
  ANET_MICRO_N6_MEMORY_TOO_SMALL,
  ANET_MICRO_N6_INSTALL_FAILED,
  ANET_MICRO_N6_BUFFER_INDEX,
  ANET_MICRO_N6_BUFFER_SIZE,
} anet_micro_n6_status;

// A model whose signature verified, with the digest it verified, so the install can check the
// bytes did not change in between.
typedef struct {
  const uint8_t* model;
  size_t size;
  uint8_t digest[ANET_MICRO_N6_DIGEST_BYTES];
} anet_micro_n6_verified_model;

// Fills `verified` and returns ANET_MICRO_N6_OK only when the signature verifies.
anet_micro_n6_status anet_micro_n6_verify_model(
    const uint8_t* model, size_t size,
    const uint8_t signature[ANET_MICRO_N6_SIGNATURE_BYTES],
    const uint8_t device_key[ANET_MICRO_N6_DEVICE_KEY_BYTES],
    anet_micro_n6_verified_model* verified);

// ANET_MICRO_N6_OK when the verified model's bytes still have the digest that verified.
anet_micro_n6_status anet_micro_n6_still_verified(const anet_micro_n6_verified_model* verified);

const char* anet_micro_n6_status_name(anet_micro_n6_status status);

#ifdef __cplusplus
}
#endif

#endif  // ANET_MICRO_STM32N6_MODEL_SIGNATURE_H_
