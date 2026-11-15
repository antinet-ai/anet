#include <fcntl.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "catch_amalgamated.hpp"
#include "flow/channel/AlgChannelDemux.h"
#include "util/SealedMedia.h"

using namespace anet::vision;
namespace sealed = anet::vision::util::media;

namespace {

std::string Pattern(std::size_t size) {
    std::string bytes(size, '\0');
    for (std::size_t index = 0; index < size; ++index) {
        bytes[index] = static_cast<char>((index * 7) % 251);
    }
    return bytes;
}

std::string ReadRaw(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), {}};
}

void WriteRaw(const std::filesystem::path& path, const std::string& bytes) {
    std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
}

struct OpenFile {
    explicit OpenFile(const std::filesystem::path& path) : fd(open(path.c_str(), O_RDONLY | O_CLOEXEC)) {}
    ~OpenFile() {
        if (fd >= 0)
            close(fd);
    }
    int fd;
};

}  // namespace

TEST_CASE("Sealed media holds no plaintext and reads back whole and by any range", "[sealed-media]") {
    const auto root =
        std::filesystem::temp_directory_path() / ("anet_sealed_media_" + std::to_string(getpid()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    for (const std::size_t size :
         {std::size_t{0}, std::size_t{1}, sealed::kChunkBytes, sealed::kChunkBytes * 3 + 17}) {
        INFO(size);
        const auto content = Pattern(size);
        const auto path    = root / ("file-" + std::to_string(size));
        REQUIRE(sealed::WriteSealedFile(path.string(), content));
        const auto raw = ReadRaw(path);
        if (size >= 64) {
            CHECK(raw.find(content.substr(0, 64)) == std::string::npos);
        }
        CHECK(sealed::ReadSealedFile(path.string(), size + 1) == content);
        OpenFile file(path);
        sealed::Reader reader(file.fd);
        REQUIRE(reader.Size() == size);
        std::string piece;
        for (const auto& [offset, length] :
             std::vector<std::pair<std::size_t, std::size_t>>{{0, size}, {size / 3, size / 3}, {size, 0}}) {
            reader.Read(offset, length, piece);
            CHECK(piece == content.substr(offset, length));
        }
        CHECK_THROWS(reader.Read(size, 1, piece));
    }
    CHECK_THROWS(sealed::ReadSealedFile((root / "file-1").string(), 0));

    const auto content = Pattern(sealed::kChunkBytes * 2 + 100);
    const auto path    = root / "tampered";
    REQUIRE(sealed::WriteSealedFile(path.string(), content));
    const auto original = ReadRaw(path);
    SECTION("a changed byte") {
        auto changed = original;
        changed[100] = static_cast<char>(changed[100] ^ 1);
        WriteRaw(path, changed);
        CHECK_THROWS(sealed::ReadSealedFile(path.string(), content.size()));
    }
    SECTION("two chunks swapped") {
        const std::size_t header = 16;
        const std::size_t sealed = sealed::kChunkBytes + 16;
        auto swapped             = original;
        std::copy(original.begin() + header + sealed, original.begin() + header + 2 * sealed,
                  swapped.begin() + header);
        std::copy(original.begin() + header, original.begin() + header + sealed,
                  swapped.begin() + header + sealed);
        WriteRaw(path, swapped);
        CHECK_THROWS(sealed::ReadSealedFile(path.string(), content.size()));
    }
    SECTION("the last chunk dropped") {
        WriteRaw(path, original.substr(0, 16 + 2 * (sealed::kChunkBytes + 16)));
        CHECK_THROWS(sealed::ReadSealedFile(path.string(), content.size()));
    }
    SECTION("a plain file") {
        WriteRaw(path, content);
        OpenFile file(path);
        CHECK_FALSE(sealed::IsSealed(file.fd));
        CHECK_THROWS(sealed::ReadSealedFile(path.string(), content.size()));
    }
    SECTION("a clip sealed when it ends") {
        const auto plain = root / "clip.tmp";
        WriteRaw(plain, content);
        REQUIRE(sealed::SealFile(plain.string(), (root / "clip.mp4").string()));
        CHECK_FALSE(std::filesystem::exists(plain));
        CHECK(sealed::ReadSealedFile((root / "clip.mp4").string(), content.size()) == content);
    }
    std::filesystem::remove_all(root);
}

TEST_CASE("A stream that fails to open is retried after a doubling delay", "[sealed-media][reconnect]") {
    using std::chrono::milliseconds;
    CHECK(AlgChannelDemux::ReconnectDelay(0) == milliseconds(1000));
    CHECK(AlgChannelDemux::ReconnectDelay(1) == milliseconds(2000));
    CHECK(AlgChannelDemux::ReconnectDelay(5) == milliseconds(32000));
    CHECK(AlgChannelDemux::ReconnectDelay(6) == milliseconds(60000));
    CHECK(AlgChannelDemux::ReconnectDelay(1000) == milliseconds(60000));
}
