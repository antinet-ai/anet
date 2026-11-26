// The device-side check of a model's signature (specs/0105, N6-3 and N6-7; shared since specs/0112,
// ES3-6). The fixture's model,
// test key and signature are those of anet-trust's micro_model tests, where the signature is made
// by the signer and matched against one computed independently, so passing here shows the two
// sides agree on the message and the algorithm.
#include <cstring>

#include "check.h"
#include "model_signature.h"
#if defined(ANET_MICRO_STM32N6_NPU)
#include "stm32n6/npu_backend.h"
#endif
#include "test_list.h"

namespace anet_micro_test {
namespace {

constexpr size_t kFixtureModelBytes = 4096;
// Byte i of the fixture model is (31 i + 7) mod 256.
uint8_t fixture_model[kFixtureModelBytes];

constexpr char kFixtureDeviceKey[] =
    "79b5562e8fe654f94078b112e8a98ba7901f853ae695bed7e0e3910bad049664";
constexpr char kFixtureSignature[] =
    "d67be1849a822e3e4f1443a50e56c394cf5088cfc29ce8e0736910c231c2f151"
    "0ab55cb67e4afc66308897df71a43fe4ee4af46f5c88ccf303c16db60d462504";

void ParseHex(const char* hex, uint8_t* bytes, size_t size) {
  for (size_t index = 0; index < size; ++index) {
    auto nibble = [](char c) -> uint8_t {
      return static_cast<uint8_t>(c <= '9' ? c - '0' : c - 'a' + 10);
    };
    bytes[index] = static_cast<uint8_t>((nibble(hex[2 * index]) << 4) | nibble(hex[2 * index + 1]));
  }
}

struct Fixture {
  uint8_t key[ANET_MICRO_DEVICE_KEY_BYTES];
  uint8_t signature[ANET_MICRO_SIGNATURE_BYTES];
};

Fixture MakeFixture() {
  for (size_t index = 0; index < kFixtureModelBytes; ++index) {
    fixture_model[index] = static_cast<uint8_t>((31 * index + 7) % 256);
  }
  Fixture fixture;
  ParseHex(kFixtureDeviceKey, fixture.key, sizeof(fixture.key));
  ParseHex(kFixtureSignature, fixture.signature, sizeof(fixture.signature));
  return fixture;
}

}  // namespace

void ASignedModelVerifiesUnderItsDeviceKey() {
  Fixture fixture = MakeFixture();
  anet_micro_verified_model verified;
  ANET_CHECK(anet_micro_verify_model(fixture_model, kFixtureModelBytes, fixture.signature,
                                        fixture.key, &verified) == ANET_MICRO_SIGNATURE_OK);
  ANET_CHECK(verified.model == fixture_model && verified.size == kFixtureModelBytes);
  ANET_CHECK(anet_micro_still_verified(&verified) == ANET_MICRO_SIGNATURE_OK);
}

void AChangedModelSignatureOrKeyIsRefused() {
  Fixture fixture = MakeFixture();
  anet_micro_verified_model verified;
  fixture_model[1000] ^= 1;
  ANET_CHECK(anet_micro_verify_model(fixture_model, kFixtureModelBytes, fixture.signature,
                                        fixture.key, &verified) ==
             ANET_MICRO_SIGNATURE_DOES_NOT_VERIFY);
  fixture = MakeFixture();
  fixture.signature[10] ^= 1;
  ANET_CHECK(anet_micro_verify_model(fixture_model, kFixtureModelBytes, fixture.signature,
                                        fixture.key, &verified) ==
             ANET_MICRO_SIGNATURE_DOES_NOT_VERIFY);
  fixture = MakeFixture();
  fixture.key[0] ^= 1;
  ANET_CHECK(anet_micro_verify_model(fixture_model, kFixtureModelBytes, fixture.signature,
                                        fixture.key, &verified) ==
             ANET_MICRO_SIGNATURE_DOES_NOT_VERIFY);
  ANET_CHECK(anet_micro_verify_model(fixture_model, 0, fixture.signature, fixture.key,
                                     &verified) == ANET_MICRO_SIGNATURE_INVALID_ARGUMENT);
}

void AModelChangedAfterVerifyingIsCaught() {
  Fixture fixture = MakeFixture();
  anet_micro_verified_model verified;
  ANET_CHECK(anet_micro_verify_model(fixture_model, kFixtureModelBytes, fixture.signature,
                                        fixture.key, &verified) == ANET_MICRO_SIGNATURE_OK);
  fixture_model[kFixtureModelBytes - 1] ^= 0x80;
  ANET_CHECK(anet_micro_still_verified(&verified) == ANET_MICRO_SIGNATURE_MODEL_CHANGED);
}

#if defined(ANET_MICRO_STM32N6_NPU)
// On the board: a file whose signature verifies but which is not a relocatable model is refused
// before the runtime reads it, and nothing is marked installed (specs/0105, N6-4).
void AVerifiedFileThatIsNotARelocatableModelIsRefused() {
  Fixture fixture = MakeFixture();
  anet_micro_verified_model verified;
  ANET_CHECK(anet_micro_verify_model(fixture_model, kFixtureModelBytes, fixture.signature,
                                        fixture.key, &verified) == ANET_MICRO_SIGNATURE_OK);
  alignas(8) static uint8_t exec_ram[4096];
  const anet_micro_n6_memory memory = {exec_ram, sizeof(exec_ram), nullptr, 0};
  anet_micro_n6_model model{};
  ANET_CHECK(anet_micro_n6_install(&verified, &memory, &model) == ANET_MICRO_N6_NOT_RELOCATABLE);
  ANET_CHECK(model.installed == 0);
  const uint8_t* inputs[1] = {fixture_model};
  const size_t input_sizes[1] = {1};
  ANET_CHECK(anet_micro_n6_run(&model, inputs, input_sizes, 1, nullptr, nullptr, 0) ==
             ANET_MICRO_N6_INVALID_ARGUMENT);
}
#endif

}  // namespace anet_micro_test
