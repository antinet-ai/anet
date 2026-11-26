// The check every device-side model passes before any of its bytes are used (specs/0105 N6-3,
// shared by every target since specs/0112 ES3-6): an Ed25519 signature, under the device key,
// over "anet micro model v1\n" followed by the model's SHA-512. The message is the one
// anet-trust's micro_model module signs.
#ifndef ANET_MICRO_MODEL_SIGNATURE_H_
#define ANET_MICRO_MODEL_SIGNATURE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ANET_MICRO_SIGNATURE_BYTES 64
#define ANET_MICRO_DEVICE_KEY_BYTES 32
#define ANET_MICRO_SIGNED_DIGEST_BYTES 64

typedef enum {
  ANET_MICRO_SIGNATURE_OK = 0,
  ANET_MICRO_SIGNATURE_INVALID_ARGUMENT,
  ANET_MICRO_SIGNATURE_DOES_NOT_VERIFY,
  ANET_MICRO_SIGNATURE_MODEL_CHANGED,
} anet_micro_signature_status;

// A model whose signature verified, with the digest it verified, so a later step can check the
// bytes did not change in between.
typedef struct {
  const uint8_t* model;
  size_t size;
  uint8_t digest[ANET_MICRO_SIGNED_DIGEST_BYTES];
} anet_micro_verified_model;

// Fills `verified` and returns ANET_MICRO_SIGNATURE_OK only when the signature verifies.
anet_micro_signature_status anet_micro_verify_model(
    const uint8_t* model, size_t size,
    const uint8_t signature[ANET_MICRO_SIGNATURE_BYTES],
    const uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES],
    anet_micro_verified_model* verified);

// ANET_MICRO_SIGNATURE_OK when the verified model's bytes still have the digest that verified.
anet_micro_signature_status anet_micro_still_verified(const anet_micro_verified_model* verified);

const char* anet_micro_signature_status_name(anet_micro_signature_status status);

#ifdef __cplusplus
}
#endif

#endif  // ANET_MICRO_MODEL_SIGNATURE_H_
