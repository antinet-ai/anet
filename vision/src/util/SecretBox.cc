#include "util/SecretBox.h"

#include <mutex>
#include <stdexcept>
#include <string_view>

#include "cryptopp/aes.h"
#include "cryptopp/gcm.h"
#include "cryptopp/osrng.h"
#include "util/CipherUtil.h"

namespace anet::vision::util::secrets {
namespace {

    constexpr std::string_view kPrefix = "anet-secret:v1:";
    constexpr std::size_t kKeyBytes    = 32;
    constexpr std::size_t kNonceBytes  = 12;
    constexpr std::size_t kTagBytes    = 16;

    std::mutex& KeyMutex() {
        static std::mutex mutex;
        return mutex;
    }

    std::string& Key() {
        static std::string key;
        return key;
    }

    std::string InstalledKey() {
        std::lock_guard<std::mutex> lock(KeyMutex());
        if (Key().size() != kKeyBytes) {
            throw std::runtime_error("no secrets key was handed over by the service");
        }
        return Key();
    }

}  // namespace

void Install(const std::string& key) {
    if (key.size() != kKeyBytes) {
        throw std::invalid_argument("the secrets key is not 32 bytes");
    }
    std::lock_guard<std::mutex> lock(KeyMutex());
    Key() = key;
}

std::string Seal(const std::string& plain) {
    const auto key = InstalledKey();
    std::string nonce(kNonceBytes, '\0');
    CryptoPP::AutoSeededRandomPool random;
    random.GenerateBlock(reinterpret_cast<CryptoPP::byte*>(nonce.data()), nonce.size());
    std::string sealed(nonce.size() + plain.size() + kTagBytes, '\0');
    sealed.replace(0, nonce.size(), nonce);
    CryptoPP::GCM<CryptoPP::AES>::Encryption cipher;
    cipher.SetKeyWithIV(reinterpret_cast<const CryptoPP::byte*>(key.data()), key.size(),
                        reinterpret_cast<const CryptoPP::byte*>(nonce.data()), nonce.size());
    cipher.EncryptAndAuthenticate(reinterpret_cast<CryptoPP::byte*>(&sealed[kNonceBytes]),
                                  reinterpret_cast<CryptoPP::byte*>(&sealed[kNonceBytes + plain.size()]),
                                  kTagBytes, reinterpret_cast<const CryptoPP::byte*>(nonce.data()),
                                  static_cast<int>(nonce.size()), nullptr, 0,
                                  reinterpret_cast<const CryptoPP::byte*>(plain.data()), plain.size());
    return std::string(kPrefix) + EncBase64(sealed);
}

std::string Open(const std::string& sealed_text) {
    if (!IsSealed(sealed_text)) {
        throw std::runtime_error("a stored credential is not sealed");
    }
    const auto key    = InstalledKey();
    const auto sealed = DecBase64(sealed_text.substr(kPrefix.size()));
    if (sealed.size() < kNonceBytes + kTagBytes) {
        throw std::runtime_error("a sealed credential is too short");
    }
    const auto length = sealed.size() - kNonceBytes - kTagBytes;
    std::string plain(length, '\0');
    CryptoPP::GCM<CryptoPP::AES>::Decryption cipher;
    cipher.SetKeyWithIV(reinterpret_cast<const CryptoPP::byte*>(key.data()), key.size(),
                        reinterpret_cast<const CryptoPP::byte*>(sealed.data()), kNonceBytes);
    const bool verified = cipher.DecryptAndVerify(
        reinterpret_cast<CryptoPP::byte*>(plain.data()),
        reinterpret_cast<const CryptoPP::byte*>(sealed.data() + kNonceBytes + length), kTagBytes,
        reinterpret_cast<const CryptoPP::byte*>(sealed.data()), static_cast<int>(kNonceBytes), nullptr, 0,
        reinterpret_cast<const CryptoPP::byte*>(sealed.data() + kNonceBytes), length);
    if (!verified) {
        throw std::runtime_error("a sealed credential does not open under this site's key");
    }
    return plain;
}

std::string SealOrEmpty(const std::string& plain) {
    return plain.empty() ? std::string() : Seal(plain);
}

std::string OpenOrEmpty(const std::string& stored) {
    return stored.empty() ? std::string() : Open(stored);
}

bool IsSecretParamKey(const std::string& key) {
    constexpr std::string_view kSuffix = "api_key";
    return key.size() >= kSuffix.size() &&
           key.compare(key.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0 &&
           (key.size() == kSuffix.size() || key[key.size() - kSuffix.size() - 1] == '.');
}

bool IsSealed(const std::string& text) {
    return text.rfind(kPrefix, 0) == 0;
}

std::string RedactUrlPassword(const std::string& url) {
    const auto scheme = url.find("://");
    if (scheme == std::string::npos) {
        return url;
    }
    const auto authority_end = url.find_first_of("/?#", scheme + 3);
    const auto at = url.rfind('@', authority_end == std::string::npos ? url.size() : authority_end);
    if (at == std::string::npos || at < scheme + 3) {
        return url;
    }
    const auto colon = url.find(':', scheme + 3);
    if (colon == std::string::npos || colon > at) {
        return url;
    }
    return url.substr(0, colon + 1) + kRedacted + url.substr(at);
}

}  // namespace anet::vision::util::secrets
