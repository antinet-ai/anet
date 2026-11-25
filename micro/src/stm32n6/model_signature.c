#include "model_signature.h"

#include <string.h>

#include "monocypher-ed25519.h"
#include "monocypher.h"

static const char kDomain[] = "anet micro model v1\n";
#define DOMAIN_BYTES (sizeof(kDomain) - 1)

anet_micro_n6_status anet_micro_n6_verify_model(
    const uint8_t* model, size_t size,
    const uint8_t signature[ANET_MICRO_N6_SIGNATURE_BYTES],
    const uint8_t device_key[ANET_MICRO_N6_DEVICE_KEY_BYTES],
    anet_micro_n6_verified_model* verified) {
  if (model == NULL || size == 0 || signature == NULL || device_key == NULL || verified == NULL) {
    return ANET_MICRO_N6_INVALID_ARGUMENT;
  }
  uint8_t message[DOMAIN_BYTES + ANET_MICRO_N6_DIGEST_BYTES];
  memcpy(message, kDomain, DOMAIN_BYTES);
  crypto_sha512(message + DOMAIN_BYTES, model, size);
  if (crypto_ed25519_check(signature, device_key, message, sizeof(message)) != 0) {
    crypto_wipe(message, sizeof(message));
    return ANET_MICRO_N6_SIGNATURE_INVALID;
  }
  verified->model = model;
  verified->size = size;
  memcpy(verified->digest, message + DOMAIN_BYTES, ANET_MICRO_N6_DIGEST_BYTES);
  crypto_wipe(message, sizeof(message));
  return ANET_MICRO_N6_OK;
}

anet_micro_n6_status anet_micro_n6_still_verified(const anet_micro_n6_verified_model* verified) {
  if (verified == NULL || verified->model == NULL || verified->size == 0) {
    return ANET_MICRO_N6_INVALID_ARGUMENT;
  }
  uint8_t digest[ANET_MICRO_N6_DIGEST_BYTES];
  crypto_sha512(digest, verified->model, verified->size);
  int same = crypto_verify64(digest, verified->digest) == 0;
  crypto_wipe(digest, sizeof(digest));
  return same ? ANET_MICRO_N6_OK : ANET_MICRO_N6_MODEL_CHANGED;
}

const char* anet_micro_n6_status_name(anet_micro_n6_status status) {
  switch (status) {
    case ANET_MICRO_N6_OK: return "ok";
    case ANET_MICRO_N6_INVALID_ARGUMENT: return "invalid argument";
    case ANET_MICRO_N6_SIGNATURE_INVALID: return "the model's signature does not verify";
    case ANET_MICRO_N6_MODEL_CHANGED: return "the model changed after its signature verified";
    case ANET_MICRO_N6_NOT_RELOCATABLE: return "the file is not a relocatable model this runtime loads";
    case ANET_MICRO_N6_MEMORY_TOO_SMALL: return "the memory given is smaller than the model needs";
    case ANET_MICRO_N6_INSTALL_FAILED: return "the runtime refused to install the model";
    case ANET_MICRO_N6_BUFFER_INDEX: return "the model has no buffer with that index";
    case ANET_MICRO_N6_BUFFER_SIZE: return "the buffer's size differs from the model's";
  }
  return "unknown status";
}
