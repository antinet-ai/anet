// SPDX-License-Identifier: (GPL-2.0 WITH Linux-syscall-note) AND MIT
/**
 * Copyright (c) 2019-2026 AnetAccel Technologies Ltd. All rights reserved.
 **/

#ifndef _ANET_ACCEL_IOCTL_COMMON_H_
#define _ANET_ACCEL_IOCTL_COMMON_H_

#define ANET_ACCEL_DRV_VER_MAJOR 5
#define ANET_ACCEL_DRV_VER_MINOR 5
#define ANET_ACCEL_DRV_VER_REVISION 0

#define _STRINGIFY_EXPANDED( x ) #x
#define _STRINGIFY_NUMBER( x ) _STRINGIFY_EXPANDED(x)
#define ANET_ACCEL_DRV_VER _STRINGIFY_NUMBER(ANET_ACCEL_DRV_VER_MAJOR) "." _STRINGIFY_NUMBER(ANET_ACCEL_DRV_VER_MINOR) "."  _STRINGIFY_NUMBER(ANET_ACCEL_DRV_VER_REVISION)

#define ANET_ACCEL_DEV_NAME "h1x"

// This value is not easily changeable.
// For example: the channel interrupts ioctls assume we have up to 40 channels
#define MAX_VDMA_CHANNELS_PER_ENGINE           (40)
#define VDMA_CHANNELS_PER_ENGINE_PER_DIRECTION (16)
#define MAX_VDMA_ENGINES                       (3)
#define SIZE_OF_VDMA_DESCRIPTOR                (16)
#define VDMA_DEST_CHANNELS_START               (16)
#define MAX_SG_DESCS_COUNT                     (64 * 1024u)
#define MIN_SG_DESCS_COUNT                     (2u)

#define DEFAULT_SG_PAGE_SIZE (512)
#define MIN_SG_PAGE_SIZE     (64)

#define MAX_CCB_DESCS_COUNT          (0x00040000)
#define MIN_CCB_DESCS_COUNT          (16)
#define MIN_EXTENDED_CCB_DESCS_COUNT (32)

#define DEFAULT_CCB_PAGE_SIZE (512)
#define MIN_CCB_PAGE_SIZE     (512)
#define MAX_CCB_PAGE_SIZE     (4096)

#define SRAM_BUFFER_PAGE_SIZE      (512)
#define SRAM_BUFFER_MIN_DESCRIPTORS (2)
#define SRAM_BUFFER_MAX_DESCRIPTORS (0x00100000)

#define ANET_ACCEL_VDMA_MAX_ONGOING_TRANSFERS      (128)
#define ANET_ACCEL_VDMA_MAX_ONGOING_TRANSFERS_MASK (ANET_ACCEL_VDMA_MAX_ONGOING_TRANSFERS - 1)

#define INVALID_DRIVER_HANDLE_VALUE ((uintptr_t)-1)

// Used by windows and unix driver to raise the right CPU control handle to the FW. The same as in pcie_service FW
enum anet_accel_pcie_nnc_interrupt_masks {
    FW_ACCESS_APP_CPU_CONTROL_MASK    =  (1 << 0),
    FW_ACCESS_CORE_CPU_CONTROL_MASK   =  (1 << 1),
    FW_ACCESS_DRIVER_SHUTDOWN_MASK    =  (1 << 2),
    FW_ACCESS_SOFT_RESET_MASK         =  (1 << 3),
};

enum anet_accel_pcie_soc_interrupt_masks {
    FW_ACCESS_SOC_CONTROL_MASK       =   (1 << 3),
};

#define INVALID_VDMA_CHANNEL                (0xff)

#define ANET_ACCEL_DMA_DIRECTION_EQUALS(curr, other) (curr == ANET_ACCEL_DMA_BIDIRECTIONAL || curr == other)

#if !defined(__cplusplus) && defined(NTDDI_VERSION)
#include <wdm.h>
typedef ULONG uint32_t;
typedef UCHAR uint8_t;
typedef USHORT uint16_t;
typedef ULONGLONG uint64_t;
#endif /*  !defined(__cplusplus) && defined(NTDDI_VERSION) */


#ifdef _WIN32

#include <initguid.h>

#if !defined(bool) && !defined(__cplusplus)
typedef uint8_t bool;
#endif // !defined(bool) && !defined(__cplusplus)

#if !defined(INT_MAX)
#define INT_MAX 0x7FFFFFFF
#endif // !defined(INT_MAX)

// {d88d31f1-fede-4e71-ac2a-6ce0018c1501}
DEFINE_GUID (GUID_DEVINTERFACE_AnetAccelKM_NNC,
    0xd88d31f1,0xfede,0x4e71,0xac,0x2a,0x6c,0xe0,0x01,0x8c,0x15,0x01);

// {7f16047d-64b8-207a-0092-e970893970a2}
DEFINE_GUID (GUID_DEVINTERFACE_AnetAccelKM_SOC,
    0x7f16047d,0x64b8,0x207a,0x00,0x92,0xe9,0x70,0x89,0x39,0x70,0xa2);

#define ANET_ACCEL_GENERAL_IOCTL_MAGIC   0
#define ANET_ACCEL_VDMA_IOCTL_MAGIC      1
#define ANET_ACCEL_SOC_IOCTL_MAGIC       2
#define ANET_ACCEL_PCI_EP_IOCTL_MAGIC    3
#define ANET_ACCEL_NNC_IOCTL_MAGIC       4

#define ANET_ACCEL_IOCTL_COMPATIBLE                  CTL_CODE(FILE_DEVICE_UNKNOWN, 0x802, METHOD_BUFFERED, FILE_ANY_ACCESS)


typedef struct tCompatibleAnetAccelIoctlParam
{
    union {
        struct {
            ULONG Size : 16;
            ULONG Code : 8;
            ULONG Type : 6;
            ULONG Read : 1;
            ULONG Write : 1;
        } bits;
        ULONG value;
    } u;
} tCompatibleAnetAccelIoctlParam;

static ULONG FORCEINLINE _IOC_(ULONG nr, ULONG type, ULONG size, bool read, bool write)
{
    struct tCompatibleAnetAccelIoctlParam param;
    param.u.bits.Code = nr;
    param.u.bits.Size = size;
    param.u.bits.Type = type;
    param.u.bits.Read = read ? 1 : 0;
    param.u.bits.Write = write ? 1 : 0;
    return param.u.value;
}

#define _IOW_(type,nr,size) _IOC_(nr, type, sizeof(size), true, false)
#define _IOR_(type,nr,size) _IOC_(nr, type, sizeof(size), false, true)
#define _IOWR_(type,nr,size) _IOC_(nr, type, sizeof(size), true, true)
#define _IO_(type,nr) _IOC_(nr, type, 0, false, false)

#elif defined(__linux__) // #ifdef _WIN32
#ifndef __KERNEL__
// include the userspace headers only if this file is included by user space program
// It is discourged to include them when compiling the driver (https://lwn.net/Articles/113349/)
#include <stdint.h>
#include <sys/types.h>
#else
#include <linux/types.h>
#include <linux/limits.h>
#include <linux/kernel.h>
#endif // ifndef __KERNEL__

#include <linux/ioctl.h>

#define _IOW_       _IOW
#define _IOR_       _IOR
#define _IOWR_      _IOWR
#define _IO_        _IO

#define ANET_ACCEL_GENERAL_IOCTL_MAGIC   'g'
#define ANET_ACCEL_VDMA_IOCTL_MAGIC      'v'
#define ANET_ACCEL_SOC_IOCTL_MAGIC       's'
#define ANET_ACCEL_NNC_IOCTL_MAGIC       'n'
#define ANET_ACCEL_PCI_EP_IOCTL_MAGIC    'p'

#else // #ifdef _WIN32
#error "unsupported platform!"
#endif

#pragma pack(push, 1)

typedef struct {
    uint16_t is_buffer_in_use;
    uint16_t buffer_len;
} anet_accel_d2h_buffer_details_t;

// This struct is the same as `enum dma_data_direction` (defined in linux/dma-direction)
enum anet_accel_dma_data_direction {
    ANET_ACCEL_DMA_BIDIRECTIONAL = 0,
    ANET_ACCEL_DMA_TO_DEVICE = 1,
    ANET_ACCEL_DMA_FROM_DEVICE = 2,
    ANET_ACCEL_DMA_NONE = 3,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_DMA_MAX_ENUM = INT_MAX,
};

// Enum that states what type of buffer we are working with in the driver
enum anet_accel_dma_buffer_type {
    ANET_ACCEL_DMA_USER_PTR_BUFFER = 0,
    ANET_ACCEL_DMA_DMABUF_BUFFER = 1,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_DMA_BUFFER_MAX_ENUM = INT_MAX,
};

/* structure used in ioctl ANET_ACCEL_VDMA_BUFFER_MAP and ANET_ACCEL_VDMA_BUFFER_UNMAP */
struct anet_accel_vdma_buffer_params {
    uintptr_t addr_or_fd;                    // in
    size_t size;                             // in
    enum anet_accel_dma_data_direction direction; // in
    enum anet_accel_dma_buffer_type type;         // in
    size_t mapped_handle;                    // out
};

/* structure used in ioctl ANET_ACCEL_DESC_LIST_CREATE */
struct anet_accel_desc_list_create_params {
    size_t desc_count;          // in
    uint16_t desc_page_size;    // in
    uintptr_t desc_handle;      // out
    uint64_t dma_address;       // out
};

/* structure used in ioctl ANET_ACCEL_DESC_LIST_RELEASE */
struct anet_accel_desc_list_release_params {
    uintptr_t desc_handle;      // in
};

struct anet_accel_write_action_list_params {
    uint8_t *data;              // in
    size_t size;                // in
    uint64_t dma_address;       // out
};

/**
 * Structure used in ioctl ANET_ACCEL_DESC_LIST_PROGRAM.
 * Programs the descriptors list (desc_handle), starting from starting_desc, with the given buffer.
 * Program transfers_count transfers each of size transfer_size.
 *
 * NOTE: starting_desc must be 0 or the current descriptor.
 * NOTE: the jumps are always aligned to desc_page_size, so the actual programmed size is
 * ALIGN(transfer_size, desc_page_size) * transfers_count.
 */
struct anet_accel_desc_list_program_params {
    size_t buffer_handle;       // in
    size_t buffer_offset;       // in
    size_t transfer_size;       // in
    uint32_t transfers_count;   // in
    uintptr_t desc_handle;      // in
    uint8_t channel_index;      // in
    uint32_t starting_desc;     // in
};

/* structure used in ioctl ANET_ACCEL_VDMA_CANCEL_PREPARED_TRANSFER */
struct anet_accel_vdma_cancel_prepared_transfer_params {
    uintptr_t desc_handle;      // in
};

/* structure used in ioctl ANET_ACCEL_VDMA_ENABLE_CHANNELS */
struct anet_accel_vdma_enable_channels_params {
    uint64_t channels_bitmap_per_engine[MAX_VDMA_ENGINES];  // in
};

/* structure used in ioctl ANET_ACCEL_VDMA_DISABLE_CHANNELS */
struct anet_accel_vdma_disable_channels_params {
    uint64_t channels_bitmap_per_engine[MAX_VDMA_ENGINES];  // in
};

/* structure used in ioctl ANET_ACCEL_VDMA_INTERRUPTS_WAIT */
struct anet_accel_vdma_interrupts_channel_data {
    uint8_t engine_index;
    uint8_t channel_index;

#define ANET_ACCEL_VDMA_TRANSFER_DATA_CHANNEL_NOT_ACTIVE  (0xff)

    // Either amount of transfers done or one of the above defines
    uint8_t data;
};

struct anet_accel_vdma_interrupts_wait_params {
    uint64_t channels_bitmap_per_engine[MAX_VDMA_ENGINES];          // in
    uint8_t channels_count;                                         // out
    struct anet_accel_vdma_interrupts_channel_data
        irq_data[MAX_VDMA_CHANNELS_PER_ENGINE * MAX_VDMA_ENGINES];  // out
};

/* structure used in ioctl ANET_ACCEL_FW_CONTROL */
#define MAX_CONTROL_LENGTH  (1500)

#if !defined(ANET_ACCEL_EMULATOR)
#define FW_CONTROL_DEFAULT_TIMEOUT_MS (1000)
#else /* !defined(ANET_ACCEL_EMULATOR) */
#define FW_CONTROL_DEFAULT_TIMEOUT_MS (50000)
#endif /* !defined(ANET_ACCEL_EMULATOR) */

/* structure used in ioctl ANET_ACCEL_FW_CONTROL and ANET_ACCEL_READ_LOG */
enum anet_accel_cpu_id {
    ANET_ACCEL_CPU_ID_CPU0 = 0,
    ANET_ACCEL_CPU_ID_CPU1,
    ANET_ACCEL_CPU_ID_NONE,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_CPU_MAX_ENUM = INT_MAX,
};

struct anet_accel_fw_control {
    // buffer_len+buffer must be in this order at the start of the struct
    uint32_t  buffer_len;
    uint8_t   buffer[MAX_CONTROL_LENGTH];
    enum anet_accel_cpu_id cpu_id;
};


/* structure used in ioctl ANET_ACCEL_VDMA_BUFFER_SYNC */
enum anet_accel_vdma_buffer_sync_type {
    ANET_ACCEL_SYNC_FOR_CPU,
    ANET_ACCEL_SYNC_FOR_DEVICE,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_SYNC_MAX_ENUM = INT_MAX,
};

struct anet_accel_vdma_buffer_sync_params {
    size_t handle;                              // in
    enum anet_accel_vdma_buffer_sync_type sync_type; // in
    size_t offset;                              // in
    size_t count;                               // in
};

/* structure used in ioctl ANET_ACCEL_READ_NOTIFICATION */
#define MAX_NOTIFICATION_LENGTH  (1500)

struct anet_accel_d2h_notification {
    size_t buffer_len;                       // out
    uint8_t buffer[MAX_NOTIFICATION_LENGTH]; // out
};

enum anet_accel_board_type {
    ANET_ACCEL_BOARD_TYPE_ANET_ACCEL15 = 0,
    ANET_ACCEL_BOARD_TYPE_ANET_ACCEL15L,
    ANET_ACCEL_BOARD_TYPE_ANET_ACCEL10H,
    ANET_ACCEL_BOARD_TYPE_ANET_ACCEL15H_ACCELERATOR_MODE,
    ANET_ACCEL_BOARD_TYPE_MARS,
    ANET_ACCEL_BOARD_TYPE_COUNT,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_BOARD_TYPE_MAX_ENUM = INT_MAX
};

enum anet_accel_dev_type {
    ANET_ACCEL_DEV_TYPE_INTEGRATED, /* Devices that are integrated and sit on the system bus, like Integrated-NNC in H15 */
    ANET_ACCEL_DEV_TYPE_DISCRETE,   /* External device, connected via an iterface such as PCIe, for example H10H */

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_DEV_TYPE_MAX_ENUM = INT_MAX
};

enum anet_accel_dma_type {
    ANET_ACCEL_DMA_TYPE_PCIE,
    ANET_ACCEL_DMA_TYPE_DRAM,
    ANET_ACCEL_DMA_TYPE_PCI_EP,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_DMA_TYPE_MAX_ENUM = INT_MAX,
};

struct anet_accel_device_properties {
    uint16_t                     desc_max_page_size;
    enum anet_accel_board_type        board_type;
    enum anet_accel_dma_type          dma_type;
    size_t                       dma_engines_count;
    bool                         is_fw_loaded;
};

struct anet_accel_driver_info {
    uint32_t major_version;
    uint32_t minor_version;
    uint32_t revision_version;
};

/* structure used in ioctl ANET_ACCEL_READ_LOG */
#define MAX_FW_LOG_BUFFER_LENGTH  (512)

struct anet_accel_read_log_params {
    enum anet_accel_cpu_id cpu_id;                   // in
    uint8_t buffer[MAX_FW_LOG_BUFFER_LENGTH];   // out
    size_t buffer_size;                         // in
    size_t read_bytes;                          // out
    uint8_t should_clear;                       // in
};

struct anet_accel_mark_as_in_use_params {
    bool in_use;           // out
};

/* structure used in ioctl ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_ALLOC */
struct anet_accel_allocate_continuous_buffer_params {
    size_t buffer_size;         // in
    uintptr_t buffer_handle;    // out
    uint64_t dma_address;       // out
};

/* structure used in ioctl ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_FREE */
struct anet_accel_free_continuous_buffer_params {
    uintptr_t buffer_handle;    // in
};

/* structures used in ioctl ANET_ACCEL_VDMA_LAUNCH_TRANSFER and ANET_ACCEL_VDMA_PREPARE_TRANSFER */
struct anet_accel_vdma_transfer_buffer {
    enum anet_accel_dma_buffer_type buffer_type; // in
    uintptr_t addr_or_fd;                   // in
    uint32_t size;                          // in
};

// The size is a tradeoff between ioctl/stack buffers size and the amount of buffers we
// want to transfer. (If user mode wants to transfer more buffers, it should call the
// ioctl multiple times).
#define ANET_ACCEL_MAX_BUFFERS_PER_SINGLE_TRANSFER (8)

struct anet_accel_vdma_transfer_params {
    uint8_t engine_index;                                                             // in
    uint8_t channel_index;                                                            // in
    uintptr_t desc_handle;                                                            // in
    bool is_programmed; /* If true, assumes desc-list is already programmed. */       // in
    uint8_t buffers_count;                                                            // in
    struct anet_accel_vdma_transfer_buffer buffers[ANET_ACCEL_MAX_BUFFERS_PER_SINGLE_TRANSFER]; // in
};

/* structure used in ioctl ANET_ACCEL_SOC_CONNECT */
struct anet_accel_soc_connect_params {
    uint16_t port_number;           // in
    uint8_t input_channel_index;    // out
    uint8_t output_channel_index;   // out
    uintptr_t input_desc_handle;    // in
    uintptr_t output_desc_handle;   // in
};

/* structure used in ioctl ANET_ACCEL_SOC_CLOSE */
struct anet_accel_soc_close_params {
    uint8_t input_channel_index;    // in
    uint8_t output_channel_index;   // in
};

/* structure used in ioctl ANET_ACCEL_PCI_EP_ACCEPT */
struct anet_accel_pci_ep_accept_params {
    uint16_t port_number;           // in
    uint8_t input_channel_index;    // out
    uint8_t output_channel_index;   // out
    uintptr_t input_desc_handle;    // in
    uintptr_t output_desc_handle;   // in
};

/* structure used in ioctl ANET_ACCEL_PCI_EP_CLOSE */
struct anet_accel_pci_ep_close_params {
    uint8_t input_channel_index;    // in
    uint8_t output_channel_index;   // in
};

#ifdef _WIN32
struct tCompatibleAnetAccelIoctlData
{
    tCompatibleAnetAccelIoctlParam Parameters;
    ULONG_PTR Value;
    union {
        struct anet_accel_vdma_enable_channels_params VdmaEnableChannels;
        struct anet_accel_vdma_disable_channels_params VdmaDisableChannels;
        struct anet_accel_vdma_interrupts_wait_params VdmaInterruptsWait;
        struct anet_accel_vdma_buffer_sync_params VdmaBufferSync;
        struct anet_accel_fw_control FirmwareControl;
        struct anet_accel_vdma_buffer_params VdmaBufferParams;
        struct anet_accel_desc_list_create_params DescListCreate;
        struct anet_accel_desc_list_release_params DescListReleaseParam;
        struct anet_accel_desc_list_program_params DescListProgram;
        struct anet_accel_d2h_notification D2HNotification;
        struct anet_accel_device_properties DeviceProperties;
        struct anet_accel_driver_info DriverInfo;
        struct anet_accel_read_log_params ReadLog;
        struct anet_accel_mark_as_in_use_params MarkAsInUse;
        struct anet_accel_vdma_transfer_params VdmaTransfer;
        struct anet_accel_soc_connect_params ConnectParams;
        struct anet_accel_soc_close_params SocCloseParams;
        struct anet_accel_pci_ep_accept_params AcceptParams;
        struct anet_accel_pci_ep_close_params PciEpCloseParams;
        struct anet_accel_write_action_list_params WriteActionListParams;
        struct anet_accel_vdma_cancel_prepared_transfer_params DescListResetParams;
    } Buffer;
};
#endif // _WIN32

#pragma pack(pop)

enum anet_accel_general_ioctl_code {
    ANET_ACCEL_QUERY_DEVICE_PROPERTIES_CODE,
    ANET_ACCEL_QUERY_DRIVER_INFO_CODE,

    // Must be last
    ANET_ACCEL_GENERAL_IOCTL_MAX_NR,
};

#define ANET_ACCEL_QUERY_DEVICE_PROPERTIES   _IOW_(ANET_ACCEL_GENERAL_IOCTL_MAGIC,   ANET_ACCEL_QUERY_DEVICE_PROPERTIES_CODE,    struct anet_accel_device_properties)
#define ANET_ACCEL_QUERY_DRIVER_INFO         _IOW_(ANET_ACCEL_GENERAL_IOCTL_MAGIC,   ANET_ACCEL_QUERY_DRIVER_INFO_CODE,          struct anet_accel_driver_info)

enum anet_accel_vdma_ioctl_code {
    ANET_ACCEL_VDMA_ENABLE_CHANNELS_CODE,
    ANET_ACCEL_VDMA_DISABLE_CHANNELS_CODE,
    ANET_ACCEL_VDMA_INTERRUPTS_WAIT_CODE,
    ANET_ACCEL_VDMA_BUFFER_MAP_CODE,
    ANET_ACCEL_VDMA_BUFFER_UNMAP_CODE,
    ANET_ACCEL_VDMA_BUFFER_SYNC_CODE,
    ANET_ACCEL_DESC_LIST_CREATE_CODE,
    ANET_ACCEL_DESC_LIST_RELEASE_CODE,
    ANET_ACCEL_DESC_LIST_PROGRAM_CODE,
    ANET_ACCEL_MARK_AS_IN_USE_CODE,
    ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_ALLOC_CODE,
    ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_FREE_CODE,
    ANET_ACCEL_VDMA_LAUNCH_TRANSFER_CODE,
    ANET_ACCEL_VDMA_PREPARE_TRANSFER_CODE,
    ANET_ACCEL_VDMA_CANCEL_PREPARED_TRANSFER_CODE,

    // Must be last
    ANET_ACCEL_VDMA_IOCTL_MAX_NR,
};

#define ANET_ACCEL_VDMA_ENABLE_CHANNELS            _IOR_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_VDMA_ENABLE_CHANNELS_CODE,              struct anet_accel_vdma_enable_channels_params)
#define ANET_ACCEL_VDMA_DISABLE_CHANNELS           _IOR_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_VDMA_DISABLE_CHANNELS_CODE,             struct anet_accel_vdma_disable_channels_params)
#define ANET_ACCEL_VDMA_INTERRUPTS_WAIT            _IOWR_(ANET_ACCEL_VDMA_IOCTL_MAGIC, ANET_ACCEL_VDMA_INTERRUPTS_WAIT_CODE,              struct anet_accel_vdma_interrupts_wait_params)

#define ANET_ACCEL_VDMA_BUFFER_MAP                 _IOWR_(ANET_ACCEL_VDMA_IOCTL_MAGIC, ANET_ACCEL_VDMA_BUFFER_MAP_CODE,                   struct anet_accel_vdma_buffer_params)
#define ANET_ACCEL_VDMA_BUFFER_UNMAP               _IOR_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_VDMA_BUFFER_UNMAP_CODE,                 struct anet_accel_vdma_buffer_params)
#define ANET_ACCEL_VDMA_BUFFER_SYNC                _IOR_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_VDMA_BUFFER_SYNC_CODE,                  struct anet_accel_vdma_buffer_sync_params)

#define ANET_ACCEL_DESC_LIST_CREATE                _IOWR_(ANET_ACCEL_VDMA_IOCTL_MAGIC, ANET_ACCEL_DESC_LIST_CREATE_CODE,                  struct anet_accel_desc_list_create_params)
#define ANET_ACCEL_DESC_LIST_RELEASE               _IOR_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_DESC_LIST_RELEASE_CODE,                 struct anet_accel_desc_list_release_params)
#define ANET_ACCEL_DESC_LIST_PROGRAM               _IOR_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_DESC_LIST_PROGRAM_CODE,                 struct anet_accel_desc_list_program_params)

#define ANET_ACCEL_MARK_AS_IN_USE                  _IOW_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_MARK_AS_IN_USE_CODE,                    struct anet_accel_mark_as_in_use_params)

#define ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_ALLOC    _IOWR_(ANET_ACCEL_VDMA_IOCTL_MAGIC, ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_ALLOC_CODE,      struct anet_accel_allocate_continuous_buffer_params)
#define ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_FREE     _IOR_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_VDMA_CONTINUOUS_BUFFER_FREE_CODE,       struct anet_accel_free_continuous_buffer_params)

#define ANET_ACCEL_VDMA_LAUNCH_TRANSFER            _IOR_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_VDMA_LAUNCH_TRANSFER_CODE,              struct anet_accel_vdma_transfer_params)
#define ANET_ACCEL_VDMA_PREPARE_TRANSFER           _IOR_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_VDMA_PREPARE_TRANSFER_CODE,             struct anet_accel_vdma_transfer_params)
#define ANET_ACCEL_VDMA_CANCEL_PREPARED_TRANSFER   _IOR_(ANET_ACCEL_VDMA_IOCTL_MAGIC,  ANET_ACCEL_VDMA_CANCEL_PREPARED_TRANSFER_CODE,     struct anet_accel_vdma_cancel_prepared_transfer_params)

enum anet_accel_nnc_ioctl_code {
    ANET_ACCEL_FW_CONTROL_CODE,
    ANET_ACCEL_READ_NOTIFICATION_CODE,
    ANET_ACCEL_DISABLE_NOTIFICATION_CODE,
    ANET_ACCEL_READ_LOG_CODE,
    ANET_ACCEL_RESET_NN_CORE_CODE,
    ANET_ACCEL_WRITE_ACTION_LIST_CODE,

    // Must be last
    ANET_ACCEL_NNC_IOCTL_MAX_NR
};

#define ANET_ACCEL_FW_CONTROL                _IOWR_(ANET_ACCEL_NNC_IOCTL_MAGIC,  ANET_ACCEL_FW_CONTROL_CODE,                 struct anet_accel_fw_control)
#define ANET_ACCEL_READ_NOTIFICATION         _IOW_(ANET_ACCEL_NNC_IOCTL_MAGIC,   ANET_ACCEL_READ_NOTIFICATION_CODE,          struct anet_accel_d2h_notification)
#define ANET_ACCEL_DISABLE_NOTIFICATION      _IO_(ANET_ACCEL_NNC_IOCTL_MAGIC,    ANET_ACCEL_DISABLE_NOTIFICATION_CODE)
#define ANET_ACCEL_READ_LOG                  _IOWR_(ANET_ACCEL_NNC_IOCTL_MAGIC,  ANET_ACCEL_READ_LOG_CODE,                   struct anet_accel_read_log_params)
#define ANET_ACCEL_RESET_NN_CORE             _IO_(ANET_ACCEL_NNC_IOCTL_MAGIC,    ANET_ACCEL_RESET_NN_CORE_CODE)
#define ANET_ACCEL_WRITE_ACTION_LIST         _IOW_(ANET_ACCEL_NNC_IOCTL_MAGIC,    ANET_ACCEL_WRITE_ACTION_LIST_CODE,     struct anet_accel_write_action_list_params)

enum anet_accel_soc_ioctl_code {
    ANET_ACCEL_SOC_CONNECT_CODE,
    ANET_ACCEL_SOC_CLOSE_CODE,
    ANET_ACCEL_SOC_POWER_OFF_CODE,
    // Must be last
    ANET_ACCEL_SOC_IOCTL_MAX_NR,
};

#define ANET_ACCEL_SOC_CONNECT       _IOWR_(ANET_ACCEL_SOC_IOCTL_MAGIC, ANET_ACCEL_SOC_CONNECT_CODE, struct anet_accel_soc_connect_params)
#define ANET_ACCEL_SOC_CLOSE         _IOR_(ANET_ACCEL_SOC_IOCTL_MAGIC,  ANET_ACCEL_SOC_CLOSE_CODE,   struct anet_accel_soc_close_params)
#define ANET_ACCEL_SOC_POWER_OFF     _IO_(ANET_ACCEL_SOC_IOCTL_MAGIC,   ANET_ACCEL_SOC_POWER_OFF_CODE)

enum anet_accel_pci_ep_ioctl_code {
    ANET_ACCEL_PCI_EP_ACCEPT_CODE,
    ANET_ACCEL_PCI_EP_CLOSE_CODE,

    // Must be last
    ANET_ACCEL_PCI_EP_IOCTL_MAX_NR,
};

#define ANET_ACCEL_PCI_EP_ACCEPT         _IOWR_(ANET_ACCEL_PCI_EP_IOCTL_MAGIC,  ANET_ACCEL_PCI_EP_ACCEPT_CODE,  struct anet_accel_pci_ep_accept_params)
#define ANET_ACCEL_PCI_EP_CLOSE          _IOR_(ANET_ACCEL_PCI_EP_IOCTL_MAGIC,   ANET_ACCEL_PCI_EP_CLOSE_CODE,   struct anet_accel_pci_ep_close_params)

#endif /* _ANET_ACCEL_IOCTL_COMMON_H_ */
