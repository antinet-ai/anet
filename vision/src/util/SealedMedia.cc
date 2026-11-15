#include "util/SealedMedia.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>

#include "cryptopp/aes.h"
#include "cryptopp/gcm.h"
#include "cryptopp/osrng.h"

namespace anet::vision::util::media {
namespace {

    constexpr std::string_view kMagic  = "ANETMED1";
    constexpr std::size_t kRandomBytes = 8;
    constexpr std::size_t kHeaderBytes = 16;
    constexpr std::size_t kTagBytes    = 16;
    constexpr std::size_t kSealedChunk = kChunkBytes + kTagBytes;
    constexpr std::size_t kKeyBytes    = 32;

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
            throw std::runtime_error("no media key was handed over by the service");
        }
        return Key();
    }

    std::string Nonce(const std::string& file_random, std::uint64_t index) {
        std::string nonce = file_random;
        for (int shift = 24; shift >= 0; shift -= 8) {
            nonce.push_back(static_cast<char>((index >> shift) & 0xff));
        }
        return nonce;
    }

    /// One chunk sealed: its content then its tag. The last chunk is marked
    /// in the associated data so a truncated file fails.
    std::string SealChunk(const std::string& key, const std::string& file_random, std::uint64_t index,
                          std::string_view content, bool last) {
        const auto nonce          = Nonce(file_random, index);
        const CryptoPP::byte mark = last ? 1 : 0;
        std::string sealed(content.size() + kTagBytes, '\0');
        CryptoPP::GCM<CryptoPP::AES>::Encryption cipher;
        cipher.SetKeyWithIV(reinterpret_cast<const CryptoPP::byte*>(key.data()), key.size(),
                            reinterpret_cast<const CryptoPP::byte*>(nonce.data()), nonce.size());
        cipher.EncryptAndAuthenticate(
            reinterpret_cast<CryptoPP::byte*>(sealed.data()),
            reinterpret_cast<CryptoPP::byte*>(sealed.data() + content.size()), kTagBytes,
            reinterpret_cast<const CryptoPP::byte*>(nonce.data()), static_cast<int>(nonce.size()), &mark, 1,
            reinterpret_cast<const CryptoPP::byte*>(content.data()), content.size());
        return sealed;
    }

    void WriteAllTo(int fd, std::string_view bytes) {
        while (!bytes.empty()) {
            const auto written = write(fd, bytes.data(), bytes.size());
            if (written < 0 && errno == EINTR) {
                continue;
            }
            if (written <= 0) {
                throw std::runtime_error(std::string("a sealed media file could not be written: ") +
                                         std::strerror(errno));
            }
            bytes.remove_prefix(static_cast<std::size_t>(written));
        }
    }

    void ReadAllAt(int fd, char* out, std::size_t length, std::uint64_t offset) {
        std::size_t filled = 0;
        while (filled < length) {
            const auto count = pread(fd, out + filled, length - filled, static_cast<off_t>(offset + filled));
            if (count < 0 && errno == EINTR) {
                continue;
            }
            if (count <= 0) {
                throw std::runtime_error("a sealed media file ended early or could not be read");
            }
            filled += static_cast<std::size_t>(count);
        }
    }

    /// Seals content handed chunk by chunk into a new file at `path`.
    template <typename NextChunk>
    bool WriteSealed(const std::string& path, std::uint64_t size, NextChunk&& next_chunk) {
        const auto key = InstalledKey();
        std::string file_random(kRandomBytes, '\0');
        CryptoPP::AutoSeededRandomPool random;
        random.GenerateBlock(reinterpret_cast<CryptoPP::byte*>(file_random.data()), file_random.size());
        const auto temporary = path + ".sealing";
        const int fd = open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) {
            return false;
        }
        try {
            WriteAllTo(fd, std::string(kMagic) + file_random);
            const std::uint64_t chunks = size == 0 ? 1 : (size + kChunkBytes - 1) / kChunkBytes;
            std::string content;
            for (std::uint64_t index = 0; index < chunks; ++index) {
                const auto length = static_cast<std::size_t>(
                    std::min<std::uint64_t>(kChunkBytes, size - index * kChunkBytes));
                next_chunk(index * kChunkBytes, length, content);
                WriteAllTo(fd, SealChunk(key, file_random, index, content, index + 1 == chunks));
            }
            if (fsync(fd) != 0) {
                throw std::runtime_error("a sealed media file could not be synced");
            }
        } catch (const std::exception&) {
            close(fd);
            unlink(temporary.c_str());
            return false;
        }
        close(fd);
        if (rename(temporary.c_str(), path.c_str()) != 0) {
            unlink(temporary.c_str());
            return false;
        }
        return true;
    }

}  // namespace

void InstallKey(const std::string& key) {
    if (key.size() != kKeyBytes) {
        throw std::invalid_argument("the media key is not 32 bytes");
    }
    std::lock_guard<std::mutex> lock(KeyMutex());
    Key() = key;
}

namespace {
    std::atomic<std::uint64_t>& Retention() {
        static std::atomic<std::uint64_t> days{0};
        return days;
    }
}  // namespace

void SetRetentionDays(std::uint64_t days) {
    Retention().store(days);
}

std::uint64_t RetentionDays() {
    return Retention().load();
}

bool WriteSealedFile(const std::string& path, std::string_view content) {
    return WriteSealed(path, content.size(),
                       [content](std::uint64_t offset, std::size_t length, std::string& out) {
                           out.assign(content.substr(static_cast<std::size_t>(offset), length));
                       });
}

bool SealFile(const std::string& plain_path, const std::string& sealed_path) {
    const int fd = open(plain_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    struct stat status {};
    if (fd < 0 || fstat(fd, &status) != 0 || !S_ISREG(status.st_mode)) {
        if (fd >= 0) {
            close(fd);
        }
        return false;
    }
    bool sealed = false;
    try {
        sealed = WriteSealed(sealed_path, static_cast<std::uint64_t>(status.st_size),
                             [fd](std::uint64_t offset, std::size_t length, std::string& out) {
                                 out.resize(length);
                                 ReadAllAt(fd, out.data(), length, offset);
                             });
    } catch (const std::exception&) {
        sealed = false;
    }
    close(fd);
    if (sealed) {
        unlink(plain_path.c_str());
    }
    return sealed;
}

bool IsSealed(int fd) {
    char magic[kMagic.size()];
    std::size_t filled = 0;
    while (filled < sizeof(magic)) {
        const auto count = pread(fd, magic + filled, sizeof(magic) - filled, static_cast<off_t>(filled));
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            return false;
        }
        filled += static_cast<std::size_t>(count);
    }
    return std::string_view(magic, sizeof(magic)) == kMagic;
}

Reader::Reader(int fd) : fd_(fd) {
    struct stat status {};
    if (fstat(fd, &status) != 0 || !S_ISREG(status.st_mode)) {
        throw std::runtime_error("a sealed media file is not a regular file");
    }
    const auto total = static_cast<std::uint64_t>(status.st_size);
    if (total < kHeaderBytes + kTagBytes || !IsSealed(fd)) {
        throw std::runtime_error("a media file is not sealed");
    }
    file_random_.resize(kRandomBytes);
    ReadAllAt(fd, file_random_.data(), kRandomBytes, kMagic.size());
    const auto body = total - kHeaderBytes;
    chunks_         = (body + kSealedChunk - 1) / kSealedChunk;
    const auto last = body - (chunks_ - 1) * kSealedChunk;
    if (last < kTagBytes) {
        throw std::runtime_error("a sealed media file is truncated");
    }
    size_ = body - chunks_ * kTagBytes;
}

void Reader::LoadChunk(std::uint64_t index) {
    if (index == loaded_index_) {
        return;
    }
    const bool last          = index + 1 == chunks_;
    const auto content_bytes = last ? static_cast<std::size_t>(size_ - index * kChunkBytes) : kChunkBytes;
    std::string sealed(content_bytes + kTagBytes, '\0');
    ReadAllAt(fd_, sealed.data(), sealed.size(), kHeaderBytes + index * kSealedChunk);
    const auto key            = InstalledKey();
    const auto nonce          = Nonce(file_random_, index);
    const CryptoPP::byte mark = last ? 1 : 0;
    loaded_.assign(content_bytes, '\0');
    CryptoPP::GCM<CryptoPP::AES>::Decryption cipher;
    cipher.SetKeyWithIV(reinterpret_cast<const CryptoPP::byte*>(key.data()), key.size(),
                        reinterpret_cast<const CryptoPP::byte*>(nonce.data()), nonce.size());
    const bool verified = cipher.DecryptAndVerify(
        reinterpret_cast<CryptoPP::byte*>(loaded_.data()),
        reinterpret_cast<const CryptoPP::byte*>(sealed.data() + content_bytes), kTagBytes,
        reinterpret_cast<const CryptoPP::byte*>(nonce.data()), static_cast<int>(nonce.size()), &mark, 1,
        reinterpret_cast<const CryptoPP::byte*>(sealed.data()), content_bytes);
    if (!verified) {
        loaded_index_ = UINT64_MAX;
        loaded_.clear();
        throw std::runtime_error("a chunk of a sealed media file does not open under this site's key");
    }
    loaded_index_ = index;
}

void Reader::Read(std::uint64_t offset, std::size_t length, std::string& out) {
    if (offset > size_ || length > size_ - offset) {
        throw std::out_of_range("a read past the end of a sealed media file");
    }
    out.clear();
    out.reserve(length);
    while (out.size() < length) {
        const auto position = offset + out.size();
        const auto index    = position / kChunkBytes;
        LoadChunk(index);
        const auto within = static_cast<std::size_t>(position - index * kChunkBytes);
        const auto take   = std::min(length - out.size(), loaded_.size() - within);
        out.append(loaded_, within, take);
    }
}

std::string ReadSealedFile(const std::string& path, std::uint64_t max_bytes) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        throw std::runtime_error("the media file " + path + " cannot be opened");
    }
    try {
        Reader reader(fd);
        if (reader.Size() > max_bytes) {
            throw std::runtime_error("the media file " + path + " is larger than its bound");
        }
        std::string content;
        reader.Read(0, static_cast<std::size_t>(reader.Size()), content);
        close(fd);
        return content;
    } catch (...) {
        close(fd);
        throw;
    }
}

}  // namespace anet::vision::util::media
