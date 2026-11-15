#pragma once

#include <string>

namespace anet::vision::util::secrets {

/// Credentials at rest (specs/0033, VEG-6 and VEG-7): AES-256-GCM under the
/// 32-byte key the service derives from the site key and hands over in the
/// hello, which this process keeps in memory only.
void Install(const std::string& key);

/// `anet-secret:v1:` and base64 of nonce, ciphertext and tag.
std::string Seal(const std::string& plain);

/// Throws when the text is not sealed or does not open under the key.
std::string Open(const std::string& sealed);

bool IsSealed(const std::string& text);

/// Seal and Open for a stored field where empty means "none": empty stays
/// empty, anything else must be sealed.
std::string SealOrEmpty(const std::string& plain);
std::string OpenOrEmpty(const std::string& stored);

/// Task parameters holding a remote model's API key.
bool IsSecretParamKey(const std::string& key);

/// A stream URL with the password of its user information replaced by
/// `***` (VEG-8).
std::string RedactUrlPassword(const std::string& url);

inline constexpr const char* kRedacted = "***";

}  // namespace anet::vision::util::secrets
