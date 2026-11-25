#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace anet_edge_llm
{
namespace file_io
{

/*!
 * @brief Memory-mapped file reader
 *
 * Provides efficient file reading using memory mapping (mmap).
 * The file contents are mapped directly into memory without copying.
 */
class MmapReader
{
public:
    enum class Mode
    {
        //! Read-only shared file mapping.
        kReadOnly,
        //! Writable copy-on-write mapping; writes cannot modify the file.
        kCopyOnWrite,
    };

    //! @brief Default constructor
    MmapReader() noexcept;

    /*!
     * @brief Construct and load file
     * @param fp Path to file to load
     * @param mode Mapping protection and sharing mode
     * @throws std::runtime_error If file cannot be loaded
     */
    explicit MmapReader(std::filesystem::path const& fp, Mode mode = Mode::kReadOnly);

    //! @brief Deleted copy constructor
    MmapReader(MmapReader const&) = delete;

    //! @brief Deleted copy assignment operator
    MmapReader& operator=(MmapReader const&) = delete;

    //! @brief Destructor
    ~MmapReader() noexcept;

    //! @brief Release mapped memory
    void release() noexcept;

    /*!
     * @brief Load and memory-map a file
     * @param fp Path to file to load
     * @param mode Mapping protection and sharing mode
     * @return True on success, false on failure
     */
    bool loadFile(std::filesystem::path const& fp, Mode mode = Mode::kReadOnly);

    //! @brief Get mapped data as byte array
    //! @return Const pointer to byte data
    int8_t const* getByteData() const noexcept;

    //! @brief Get mapped data as void pointer
    //! @return Const pointer to data
    void const* getData() const noexcept;

    //! @brief Get size of mapped data
    //! @return Size in bytes
    size_t getSize() const noexcept;

private:
    void* mData;   //!< Pointer to mapped memory
    size_t mBytes; //!< Size of mapped data in bytes
};

} // namespace file_io
} // namespace anet_edge_llm
