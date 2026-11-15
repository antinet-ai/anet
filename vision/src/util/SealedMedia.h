#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace anet::vision::util::media {

/// Alarm pictures and clips at rest (specs/0040, VEV-2): a header, then the
/// content in 64 KiB chunks, each AES-256-GCM under the media key the
/// service hands over in the hello, which this process keeps in memory.
inline constexpr std::size_t kChunkBytes = 64 * 1024;

void InstallKey(const std::string& key);

/// How long alarms and their media are kept, from the site's records
/// retention (specs/0040, VEV-4).
void SetRetentionDays(std::uint64_t days);
[[nodiscard]] std::uint64_t RetentionDays();

/// Writes `content` sealed to `path` through a temporary file and a rename,
/// readable by this account only.
[[nodiscard]] bool WriteSealedFile(const std::string& path, std::string_view content);

/// Seals the plain file at `plain_path` into `sealed_path` chunk by chunk
/// and removes the plain file.
[[nodiscard]] bool SealFile(const std::string& plain_path, const std::string& sealed_path);

/// Whether the descriptor's file starts with the sealed media header.
[[nodiscard]] bool IsSealed(int fd);

/// Reads a sealed file by range, opening only the chunks it needs. Every
/// failure throws, naming what failed.
class Reader {
public:
    /// Takes no ownership of `fd`.
    explicit Reader(int fd);
    [[nodiscard]] std::uint64_t Size() const {
        return size_;
    }
    /// Replaces `out` with the `length` bytes of content at `offset`.
    void Read(std::uint64_t offset, std::size_t length, std::string& out);

private:
    void LoadChunk(std::uint64_t index);

    int fd_;
    std::string file_random_;
    std::uint64_t chunks_{0};
    std::uint64_t size_{0};
    std::uint64_t loaded_index_{UINT64_MAX};
    std::string loaded_;
};

/// The whole content of a sealed file, refused above `max_bytes`.
[[nodiscard]] std::string ReadSealedFile(const std::string& path, std::uint64_t max_bytes);

}  // namespace anet::vision::util::media
