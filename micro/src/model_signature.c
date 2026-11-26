#include "model_signature.h"

#include <string.h>

#include "monocypher-ed25519.h"
#include "monocypher.h"

static const char kDomain[] = "anet micro model v1\n";
#define DOMAIN_BYTES (sizeof(kDomain) - 1)

anet_micro_signature_status anet_micro_verify_model(
    const uint8_t* model, size_t size,
    const uint8_t signature[ANET_MICRO_SIGNATURE_BYTES],
    const uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES],
    anet_micro_verified_model* verified) {
  if (model == NULL || size == 0 || signature == NULL || device_key == NULL || verified == NULL) {
    return ANET_MICRO_SIGNATURE_INVALID_ARGUMENT;
  }
  uint8_t message[DOMAIN_BYTES + ANET_MICRO_SIGNED_DIGEST_BYTES];
  memcpy(message, kDomain, DOMAIN_BYTES);
  crypto_sha512(message + DOMAIN_BYTES, model, size);
  if (crypto_ed25519_check(signature, device_key, message, sizeof(message)) != 0) {
    crypto_wipe(message, sizeof(message));
    return ANET_MICRO_SIGNATURE_DOES_NOT_VERIFY;
  }
  verified->model = model;
  verified->size = size;
  memcpy(verified->digest, message + DOMAIN_BYTES, ANET_MICRO_SIGNED_DIGEST_BYTES);
  crypto_wipe(message, sizeof(message));
  return ANET_MICRO_SIGNATURE_OK;
}

anet_micro_signature_status anet_micro_still_verified(const anet_micro_verified_model* verified) {
  if (verified == NULL || verified->model == NULL || verified->size == 0) {
    return ANET_MICRO_SIGNATURE_INVALID_ARGUMENT;
  }
  uint8_t digest[ANET_MICRO_SIGNED_DIGEST_BYTES];
  crypto_sha512(digest, verified->model, verified->size);
  int same = crypto_verify64(digest, verified->digest) == 0;
  crypto_wipe(digest, sizeof(digest));
  return same ? ANET_MICRO_SIGNATURE_OK : ANET_MICRO_SIGNATURE_MODEL_CHANGED;
}

const char* anet_micro_signature_status_name(anet_micro_signature_status status) {
  switch (status) {
    case ANET_MICRO_SIGNATURE_OK: return "ok";
    case ANET_MICRO_SIGNATURE_INVALID_ARGUMENT: return "invalid argument";
    case ANET_MICRO_SIGNATURE_DOES_NOT_VERIFY: return "the model's signature does not verify";
    case ANET_MICRO_SIGNATURE_MODEL_CHANGED: return "the model changed after its signature verified";
  }
  return "unknown status";
}
