/**
 * Copyright (c) 2019-2025 AnetAccel Technologies Ltd. All rights reserved.
 * Distributed under the MIT license (https://opensource.org/licenses/MIT)
 **/
/**
 * @file anet_accel_rt.h
 * @brief C API for AnetAccelRT library.
 *
 * C API for AnetAccel runtime (AnetAccelRT) library for neural network inference on AnetAccel devices.
 **/

#ifndef _ANET_ACCEL_RT_H_
#define _ANET_ACCEL_RT_H_

#ifdef __cplusplus
extern "C" {
#endif

#include "platform.h"

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <limits.h>


/** @defgroup group_defines AnetAccelRT API definitions
 *  @{
 */

#define ANET_ACCEL_MAX_ENUM (INT_MAX)
#define ANET_ACCEL_INFINITE (UINT32_MAX)
#define ANET_ACCEL_DEFAULT_ETH_SCAN_TIMEOUT_MS (10000)
#define ANET_ACCEL_DEFAULT_ETH_CONTROL_PORT (22401)
#define ANET_ACCEL_DEFAULT_ETH_DEVICE_PORT (0)
#define ANET_ACCEL_DEFAULT_ETH_MAX_PAYLOAD_SIZE (1456)
#define ANET_ACCEL_DEFAULT_ETH_MAX_NUMBER_OF_RETRIES (3)
#define ANET_ACCEL_ETH_ADDRESS_ANY ("0.0.0.0")
#define ANET_ACCEL_ETH_PORT_ANY (0)
#define ANET_ACCEL_MAX_NAME_SIZE (128)
#define ANET_ACCEL_MAX_STREAM_NAME_SIZE (ANET_ACCEL_MAX_NAME_SIZE)
#define ANET_ACCEL_MAX_BOARD_NAME_LENGTH (32) /* 'ANET_ACCEL_MAX_BOARD_NAME_LENGTH' is used by the ::anet_accel_device_identity_t board_name field, which is deprecated  */
#define ANET_ACCEL_MAX_DEVICE_ID_LENGTH (32)
#define ANET_ACCEL_MAX_SERIAL_NUMBER_LENGTH (16)
#define ANET_ACCEL_MAX_PART_NUMBER_LENGTH (16)
#define ANET_ACCEL_MAX_PRODUCT_NAME_LENGTH (42)
#define ANET_ACCEL_DEFAULT_INIT_SAMPLING_PERIOD_US (ANET_ACCEL_SAMPLING_PERIOD_1100US)
#define ANET_ACCEL_DEFAULT_INIT_AVERAGING_FACTOR (ANET_ACCEL_AVERAGE_FACTOR_256)
#define ANET_ACCEL_DEFAULT_BUFFERS_THRESHOLD (0)
#define ANET_ACCEL_DEFAULT_MAX_ETHERNET_BANDWIDTH_BYTES_PER_SEC (106300000)
#define ANET_ACCEL_MAX_STREAMS_COUNT (40)
#define ANET_ACCEL_DEFAULT_BATCH_SIZE (0)
#define ANET_ACCEL_MAX_NETWORK_GROUPS (8)
#define ANET_ACCEL_MAX_NETWORK_GROUP_NAME_SIZE (ANET_ACCEL_MAX_NAME_SIZE)
/* Network name is always attached to network group name with '/' separator */
#define ANET_ACCEL_MAX_NETWORK_NAME_SIZE (ANET_ACCEL_MAX_NETWORK_GROUP_NAME_SIZE + 1 + ANET_ACCEL_MAX_NAME_SIZE)
#define ANET_ACCEL_MAX_NETWORKS_IN_NETWORK_GROUP (8)
#define ANET_ACCEL_PCIE_ANY_DOMAIN (UINT32_MAX)
#define ANET_ACCEL_DEFAULT_VSTREAM_QUEUE_SIZE (2)
#define ANET_ACCEL_DEFAULT_VSTREAM_TIMEOUT_MS (10000)
#define ANET_ACCEL_DEFAULT_ASYNC_INFER_TIMEOUT_MS (10000)
#define ANET_ACCEL_DEFAULT_ASYNC_INFER_QUEUE_SIZE (2)
#define ANET_ACCEL_DEFAULT_DEVICE_COUNT (1)

#define ANET_ACCEL_SOC_ID_LENGTH (32)
#define ANET_ACCEL_ETH_MAC_LENGTH (6)
#define ANET_ACCEL_UNIT_LEVEL_TRACKING_BYTES_LENGTH (12)
#define ANET_ACCEL_SOC_PM_VALUES_BYTES_LENGTH (24)
#define ANET_ACCEL_GPIO_MASK_VALUES_LENGTH (16)
#define ANET_ACCEL_MAX_TEMPERATURE_THROTTLING_LEVELS_NUMBER (4)

#define ANET_ACCEL_UNIQUE_VDEVICE_GROUP_ID ("UNIQUE")
#define ANET_ACCEL_DEFAULT_VDEVICE_GROUP_ID ANET_ACCEL_UNIQUE_VDEVICE_GROUP_ID

#define ANET_ACCEL_SCHEDULER_PRIORITY_NORMAL (16)
#define ANET_ACCEL_SCHEDULER_PRIORITY_MAX (31)
#define ANET_ACCEL_SCHEDULER_PRIORITY_MIN (0)

#define MAX_NUMBER_OF_PLANES (4)
#define NUMBER_OF_PLANES_NV12_NV21 (2)
#define NUMBER_OF_PLANES_I420 (3)

typedef float float32_t;
typedef double float64_t;
typedef uint16_t nms_bbox_counter_t;

/** AnetAccelRT return codes */
#define ANET_ACCEL_STATUS_VARIABLES\
    ANET_ACCEL_STATUS__X(0,  ANET_ACCEL_SUCCESS                                 /*!< Success - No error */)\
    ANET_ACCEL_STATUS__X(1,  ANET_ACCEL_UNINITIALIZED                           /*!< No error code was initialized */)\
    ANET_ACCEL_STATUS__X(2,  ANET_ACCEL_INVALID_ARGUMENT                        /*!< Invalid argument passed to function */)\
    ANET_ACCEL_STATUS__X(3,  ANET_ACCEL_OUT_OF_HOST_MEMORY                      /*!< Cannot allocate more memory at host */)\
    ANET_ACCEL_STATUS__X(4,  ANET_ACCEL_TIMEOUT                                 /*!< Received a timeout */)\
    ANET_ACCEL_STATUS__X(5,  ANET_ACCEL_INSUFFICIENT_BUFFER                     /*!< Buffer is insufficient */)\
    ANET_ACCEL_STATUS__X(6,  ANET_ACCEL_INVALID_OPERATION                       /*!< Invalid operation */)\
    ANET_ACCEL_STATUS__X(7,  ANET_ACCEL_NOT_IMPLEMENTED                         /*!< Code has not been implemented */)\
    ANET_ACCEL_STATUS__X(8,  ANET_ACCEL_INTERNAL_FAILURE                        /*!< Unexpected internal failure */)\
    ANET_ACCEL_STATUS__X(9,  ANET_ACCEL_DATA_ALIGNMENT_FAILURE                  /*!< Data is not aligned */)\
    ANET_ACCEL_STATUS__X(10, ANET_ACCEL_CHUNK_TOO_LARGE                         /*!< Chunk too large */)\
    ANET_ACCEL_STATUS__X(11, ANET_ACCEL_INVALID_LOGGER_LEVEL                    /*!< Used non-compiled level */)\
    ANET_ACCEL_STATUS__X(12, ANET_ACCEL_CLOSE_FAILURE                           /*!< Failed to close fd */)\
    ANET_ACCEL_STATUS__X(13, ANET_ACCEL_OPEN_FILE_FAILURE                       /*!< Failed to open file */)\
    ANET_ACCEL_STATUS__X(14, ANET_ACCEL_FILE_OPERATION_FAILURE                  /*!< File operation failure */)\
    ANET_ACCEL_STATUS__X(15, ANET_ACCEL_UNSUPPORTED_CONTROL_PROTOCOL_VERSION    /*!< Unsupported control protocol version */)\
    ANET_ACCEL_STATUS__X(16, ANET_ACCEL_UNSUPPORTED_FW_VERSION                  /*!< Unsupported firmware version */)\
    ANET_ACCEL_STATUS__X(17, ANET_ACCEL_INVALID_CONTROL_RESPONSE                /*!< Invalid control response */)\
    ANET_ACCEL_STATUS__X(18, ANET_ACCEL_FW_CONTROL_FAILURE                      /*!< Control failed in firmware */)\
    ANET_ACCEL_STATUS__X(19, ANET_ACCEL_ETH_FAILURE                             /*!< Ethernet operation has failed */)\
    ANET_ACCEL_STATUS__X(20, ANET_ACCEL_ETH_INTERFACE_NOT_FOUND                 /*!< Ethernet interface not found */)\
    ANET_ACCEL_STATUS__X(21, ANET_ACCEL_ETH_RECV_FAILURE                        /*!< Ethernet failed at recv operation */)\
    ANET_ACCEL_STATUS__X(22, ANET_ACCEL_ETH_SEND_FAILURE                        /*!< Ethernet failed at send operation */)\
    ANET_ACCEL_STATUS__X(23, ANET_ACCEL_INVALID_FIRMWARE                        /*!< Firmware bin is invalid */)\
    ANET_ACCEL_STATUS__X(24, ANET_ACCEL_INVALID_CONTEXT_COUNT                   /*!< Host build too many contexts */)\
    ANET_ACCEL_STATUS__X(25, ANET_ACCEL_INVALID_FRAME                           /*!< Part or all of the result data is invalid */)\
    ANET_ACCEL_STATUS__X(26, ANET_ACCEL_INVALID_HEF                             /*!< Invalid HEF */)\
    ANET_ACCEL_STATUS__X(27, ANET_ACCEL_PCIE_NOT_SUPPORTED_ON_PLATFORM          /*!< PCIe not supported on platform */)\
    ANET_ACCEL_STATUS__X(28, ANET_ACCEL_INTERRUPTED_BY_SIGNAL                   /*!< Blocking syscall was interrupted by a signal */)\
    ANET_ACCEL_STATUS__X(29, ANET_ACCEL_START_VDMA_CHANNEL_FAIL                 /*!< Starting VDMA channel failure */)\
    ANET_ACCEL_STATUS__X(30, ANET_ACCEL_SYNC_VDMA_BUFFER_FAIL                   /*!< Synchronizing VDMA buffer failure */)\
    ANET_ACCEL_STATUS__X(31, ANET_ACCEL_STOP_VDMA_CHANNEL_FAIL                  /*!< Stopping VDMA channel failure */)\
    ANET_ACCEL_STATUS__X(32, ANET_ACCEL_CLOSE_VDMA_CHANNEL_FAIL                 /*!< Closing VDMA channel failure */)\
    ANET_ACCEL_STATUS__X(33, ANET_ACCEL_ATR_TABLES_CONF_VALIDATION_FAIL         /*!< Validating address translation tables failure, for FW control use */)\
    ANET_ACCEL_STATUS__X(34, ANET_ACCEL_EVENT_CREATE_FAIL                       /*!< Creating event failure */)\
    ANET_ACCEL_STATUS__X(35, ANET_ACCEL_READ_EVENT_FAIL                         /*!< Reading event failure */)\
    ANET_ACCEL_STATUS__X(36, ANET_ACCEL_DRIVER_OPERATION_FAILED                 /*!< Driver operation (i.e ioctl) returned failure. Read driver log for more info (dmesg for linux) */)\
    ANET_ACCEL_STATUS__X(37, ANET_ACCEL_INVALID_FIRMWARE_MAGIC                  /*!< Invalid FW magic */)\
    ANET_ACCEL_STATUS__X(38, ANET_ACCEL_INVALID_FIRMWARE_CODE_SIZE              /*!< Invalid FW code size */)\
    ANET_ACCEL_STATUS__X(39, ANET_ACCEL_INVALID_KEY_CERTIFICATE_SIZE            /*!< Invalid key certificate size */)\
    ANET_ACCEL_STATUS__X(40, ANET_ACCEL_INVALID_CONTENT_CERTIFICATE_SIZE        /*!< Invalid content certificate size */)\
    ANET_ACCEL_STATUS__X(41, ANET_ACCEL_MISMATCHING_FIRMWARE_BUFFER_SIZES       /*!< FW buffer sizes mismatch */)\
    ANET_ACCEL_STATUS__X(42, ANET_ACCEL_INVALID_FIRMWARE_CPU_ID                 /*!< Invalid CPU ID in FW */)\
    ANET_ACCEL_STATUS__X(43, ANET_ACCEL_CONTROL_RESPONSE_MD5_MISMATCH           /*!< deprecated, reserved (transport-level MD5 removed) */)\
    ANET_ACCEL_STATUS__X(44, ANET_ACCEL_GET_CONTROL_RESPONSE_FAIL               /*!< Get control response failed */)\
    ANET_ACCEL_STATUS__X(45, ANET_ACCEL_GET_D2H_EVENT_MESSAGE_FAIL              /*!< Reading device-to-host message failure */)\
    ANET_ACCEL_STATUS__X(46, ANET_ACCEL_MUTEX_INIT_FAIL                         /*!< Mutex initialization failure */)\
    ANET_ACCEL_STATUS__X(47, ANET_ACCEL_OUT_OF_DESCRIPTORS                      /*!< Cannot allocate more descriptors */)\
    ANET_ACCEL_STATUS__X(48, ANET_ACCEL_UNSUPPORTED_OPCODE                      /*!< Unsupported opcode was sent to device */)\
    ANET_ACCEL_STATUS__X(49, ANET_ACCEL_USER_MODE_RATE_LIMITER_NOT_SUPPORTED    /*!< User mode rate limiter not supported on platform */)\
    ANET_ACCEL_STATUS__X(50, ANET_ACCEL_RATE_LIMIT_MAXIMUM_BANDWIDTH_EXCEEDED   /*!< Rate limit exceeded ANET_ACCEL_DEFAULT_MAX_ETHERNET_BANDWIDTH_BYTES_PER_SEC */)\
    ANET_ACCEL_STATUS__X(51, ANET_ACCEL_ANSI_TO_UTF16_CONVERSION_FAILED         /*!< Failed converting ANSI string to UNICODE */)\
    ANET_ACCEL_STATUS__X(52, ANET_ACCEL_UTF16_TO_ANSI_CONVERSION_FAILED         /*!< Failed converting UNICODE string to ANSI */)\
    ANET_ACCEL_STATUS__X(53, ANET_ACCEL_UNEXPECTED_INTERFACE_INFO_FAILURE       /*!< Failed retrieving interface info */)\
    ANET_ACCEL_STATUS__X(54, ANET_ACCEL_UNEXPECTED_ARP_TABLE_FAILURE            /*!< Failed retrieving arp table */)\
    ANET_ACCEL_STATUS__X(55, ANET_ACCEL_MAC_ADDRESS_NOT_FOUND                   /*!< MAC address not found in the arp table */)\
    ANET_ACCEL_STATUS__X(56, ANET_ACCEL_NO_IPV4_INTERFACES_FOUND                /*!< No interfaces found with an IPv4 address */)\
    ANET_ACCEL_STATUS__X(57, ANET_ACCEL_SHUTDOWN_EVENT_SIGNALED                 /*!< A shutdown event has been signaled */)\
    ANET_ACCEL_STATUS__X(58, ANET_ACCEL_THREAD_ALREADY_ACTIVATED                /*!< The given thread has already been activated */)\
    ANET_ACCEL_STATUS__X(59, ANET_ACCEL_THREAD_NOT_ACTIVATED                    /*!< The given thread has not been activated */)\
    ANET_ACCEL_STATUS__X(60, ANET_ACCEL_THREAD_NOT_JOINABLE                     /*!< The given thread is not joinable */)\
    ANET_ACCEL_STATUS__X(61, ANET_ACCEL_NOT_FOUND                               /*!< Could not find element */)\
    ANET_ACCEL_STATUS__X(62, ANET_ACCEL_COMMUNICATION_CLOSED                    /*!< The communication between endpoints is closed */)\
    ANET_ACCEL_STATUS__X(63, ANET_ACCEL_STREAM_ABORT                            /*!< Stream recv/send was aborted */)\
    ANET_ACCEL_STATUS__X(64, ANET_ACCEL_DRIVER_NOT_INSTALLED                    /*!< Driver is not installed/running on the system. */)\
    ANET_ACCEL_STATUS__X(65, ANET_ACCEL_NOT_AVAILABLE                           /*!< Component is not available */)\
    ANET_ACCEL_STATUS__X(66, ANET_ACCEL_TRAFFIC_CONTROL_FAILURE                 /*!< Traffic control failure */)\
    ANET_ACCEL_STATUS__X(67, ANET_ACCEL_INVALID_SECOND_STAGE                    /*!< Second stage bin is invalid */)\
    ANET_ACCEL_STATUS__X(68, ANET_ACCEL_INVALID_PIPELINE                        /*!< Pipeline is invalid */)\
    ANET_ACCEL_STATUS__X(69, ANET_ACCEL_NETWORK_GROUP_NOT_ACTIVATED             /*!< Network group is not activated */)\
    ANET_ACCEL_STATUS__X(70, ANET_ACCEL_VSTREAM_PIPELINE_NOT_ACTIVATED          /*!< VStream pipeline is not activated */)\
    ANET_ACCEL_STATUS__X(71, ANET_ACCEL_OUT_OF_FW_MEMORY                        /*!< Cannot allocate more memory at fw */)\
    ANET_ACCEL_STATUS__X(72, ANET_ACCEL_STREAM_NOT_ACTIVATED                    /*!< Stream is not activated */)\
    ANET_ACCEL_STATUS__X(73, ANET_ACCEL_DEVICE_IN_USE                           /*!< The device is already in use */)\
    ANET_ACCEL_STATUS__X(74, ANET_ACCEL_OUT_OF_PHYSICAL_DEVICES                 /*!< There are not enough physical devices */)\
    ANET_ACCEL_STATUS__X(75, ANET_ACCEL_INVALID_DEVICE_ARCHITECTURE             /*!< Invalid device architecture */)\
    ANET_ACCEL_STATUS__X(76, ANET_ACCEL_INVALID_DRIVER_VERSION                  /*!< Invalid driver version */)\
    ANET_ACCEL_STATUS__X(77, ANET_ACCEL_RPC_FAILED                              /*!< RPC failed */)\
    ANET_ACCEL_STATUS__X(78, ANET_ACCEL_INVALID_SERVICE_VERSION                 /*!< Invalid service version */)\
    ANET_ACCEL_STATUS__X(79, ANET_ACCEL_NOT_SUPPORTED                           /*!< Not supported operation */)\
    ANET_ACCEL_STATUS__X(80, ANET_ACCEL_NMS_BURST_INVALID_DATA                  /*!< Invalid data in NMS burst */)\
    ANET_ACCEL_STATUS__X(81, ANET_ACCEL_OUT_OF_HOST_CMA_MEMORY                  /*!< Cannot allocate more CMA memory at host */)\
    ANET_ACCEL_STATUS__X(82, ANET_ACCEL_QUEUE_IS_FULL                           /*!< Cannot push more items into the queue */)\
    ANET_ACCEL_STATUS__X(83, ANET_ACCEL_DMA_MAPPING_ALREADY_EXISTS              /*!< DMA mapping already exists */)\
    ANET_ACCEL_STATUS__X(84, ANET_ACCEL_CANT_MEET_BUFFER_REQUIREMENTS           /*!< can't meet buffer requirements */)\
    ANET_ACCEL_STATUS__X(85, ANET_ACCEL_DRIVER_INVALID_RESPONSE                 /*!< Driver returned invalid response. Make sure the driver version is the same as libanet_accel_rt  */)\
    ANET_ACCEL_STATUS__X(86, ANET_ACCEL_DRIVER_INVALID_IOCTL                    /*!< Driver cannot handle ioctl. Can happen on libanet_accel_rt vs driver version mismatch or when ioctl function is not supported */)\
    ANET_ACCEL_STATUS__X(87, ANET_ACCEL_DRIVER_TIMEOUT                          /*!< Driver operation returned a timeout. Device reset may be required. */)\
    ANET_ACCEL_STATUS__X(88, ANET_ACCEL_DRIVER_INTERRUPTED                      /*!< Driver operation interrupted by system request (i.e can happen on application exit) */)\
    ANET_ACCEL_STATUS__X(89, ANET_ACCEL_CONNECTION_REFUSED                      /*!< Connection was refused by other side */)\
    ANET_ACCEL_STATUS__X(90, ANET_ACCEL_DRIVER_WAIT_CANCELED                    /*!< Driver operation was canceled */)\
    ANET_ACCEL_STATUS__X(91, ANET_ACCEL_HEF_FILE_CORRUPTED                      /*!< HEF file is corrupted */)\
    ANET_ACCEL_STATUS__X(92, ANET_ACCEL_HEF_NOT_SUPPORTED                       /*!< HEF file is not supported. Make sure the DFC version is compatible. */)\
    ANET_ACCEL_STATUS__X(93, ANET_ACCEL_HEF_NOT_COMPATIBLE_WITH_DEVICE          /*!< HEF file is not compatible with device. */)\

typedef enum {
#define ANET_ACCEL_STATUS__X(value, name) name = value,
    ANET_ACCEL_STATUS_VARIABLES
#undef ANET_ACCEL_STATUS__X

    /** Must be last! */
    ANET_ACCEL_STATUS_COUNT,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_STATUS_MAX_ENUM                       = ANET_ACCEL_MAX_ENUM
} anet_accel_status;

#define ANET_ACCEL_STREAM_ABORTED_BY_USER ANET_ACCEL_STREAM_ABORT /* 'ANET_ACCEL_STREAM_ABORTED_BY_USER' is deprecated. Use 'ANET_ACCEL_STREAM_ABORT' instead */
#define ANET_ACCEL_DRIVER_FAIL ANET_ACCEL_DRIVER_OPERATION_FAILED /* 'ANET_ACCEL_DRIVER_FAIL' is deprecated. Use 'ANET_ACCEL_DRIVER_OPERATION_FAILED' instead */
#define ANET_ACCEL_PCIE_DRIVER_NOT_INSTALLED ANET_ACCEL_DRIVER_NOT_INSTALLED /* 'ANET_ACCEL_PCIE_DRIVER_NOT_INSTALLED' is deprecated. Use 'ANET_ACCEL_DRIVER_NOT_INSTALLED' instead */

/** AnetAccelRT library version */
typedef struct {
    uint32_t major;
    uint32_t minor;
    uint32_t revision;
} anet_accel_version_t;

/** Represents the device (chip) */
typedef struct _anet_accel_device *anet_accel_device;

/** Represents a virtual device which manages several physical devices */
typedef struct _anet_accel_vdevice *anet_accel_vdevice;

/** Compiled HEF model that can be loaded to AnetAccel devices */
typedef struct _anet_accel_hef *anet_accel_hef;

/** Input (host to device) stream representation */
typedef struct _anet_accel_input_stream *anet_accel_input_stream;

/** Output (device to host) stream representation */
typedef struct _anet_accel_output_stream *anet_accel_output_stream;

/** Loaded network_group that can be activated */
typedef struct _anet_accel_configured_network_group *anet_accel_configured_network_group;

/** Activated network_group that can be used to send/receive data */
typedef struct _anet_accel_activated_network_group *anet_accel_activated_network_group;

/** Object used for input stream transformation, store all necessary allocated buffers */
typedef struct _anet_accel_input_transform_context *anet_accel_input_transform_context;

/** Object used for output stream transformation, store all necessary allocated buffers */
typedef struct _anet_accel_output_transform_context *anet_accel_output_transform_context;

/** Object used to demux muxed stream */
typedef struct _anet_accel_output_demuxer *anet_accel_output_demuxer;

/** Input virtual stream */
typedef struct _anet_accel_input_vstream *anet_accel_input_vstream;

/** Output virtual stream */
typedef struct _anet_accel_output_vstream *anet_accel_output_vstream;

/** Enum that represents the type of devices that would be measured */
typedef enum anet_accel_dvm_options_e {
    /** VDD_CORE DVM */
    ANET_ACCEL_DVM_OPTIONS_VDD_CORE = 0,

    /** VDD_IO DVM */
    ANET_ACCEL_DVM_OPTIONS_VDD_IO,

    /** MIPI_AVDD DVM */
    ANET_ACCEL_DVM_OPTIONS_MIPI_AVDD,

    /** MIPI_AVDD_H DVM */
    ANET_ACCEL_DVM_OPTIONS_MIPI_AVDD_H,

    /** USB_AVDD_IO DVM */
    ANET_ACCEL_DVM_OPTIONS_USB_AVDD_IO,

    /** VDD_TOP DVM */
    ANET_ACCEL_DVM_OPTIONS_VDD_TOP,

    /** USB_AVDD_IO_HV DVM */
    ANET_ACCEL_DVM_OPTIONS_USB_AVDD_IO_HV,

    /** AVDD_H DVM */
    ANET_ACCEL_DVM_OPTIONS_AVDD_H,

    /** SDIO_VDD_IO DVM */
    ANET_ACCEL_DVM_OPTIONS_SDIO_VDD_IO,

    /** OVERCURRENT_PROTECTION DVM */
    ANET_ACCEL_DVM_OPTIONS_OVERCURRENT_PROTECTION,

    /** Must be last! */
    ANET_ACCEL_DVM_OPTIONS_COUNT,

    /** Select the default DVM option according to the supported features */
    ANET_ACCEL_DVM_OPTIONS_AUTO = INT_MAX,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_DVM_OPTIONS_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_dvm_options_t;

/** Enum that represents what would be measured on the selected device */
typedef enum anet_accel_power_measurement_types_e {
    /** SHUNT_VOLTAGE measurement type, measured in mV */
    ANET_ACCEL_POWER_MEASUREMENT_TYPES__SHUNT_VOLTAGE = 0,

    /** BUS_VOLTAGE measurement type, measured in mV */
    ANET_ACCEL_POWER_MEASUREMENT_TYPES__BUS_VOLTAGE,

    /** POWER measurement type, measured in W */
    ANET_ACCEL_POWER_MEASUREMENT_TYPES__POWER,

    /** CURRENT measurement type, measured in mA */
    ANET_ACCEL_POWER_MEASUREMENT_TYPES__CURRENT,

    /** Must be last! */
    ANET_ACCEL_POWER_MEASUREMENT_TYPES__COUNT,

    /** Select the default measurement type according to the supported features */
    ANET_ACCEL_POWER_MEASUREMENT_TYPES__AUTO = INT_MAX,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_POWER_MEASUREMENT_TYPES__MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_power_measurement_types_t;

/** Enum that represents all the bit options and related conversion times for each bit setting for Bus Voltage and Shunt Voltage */
typedef enum anet_accel_sampling_period_e {
    ANET_ACCEL_SAMPLING_PERIOD_140US = 0,
    ANET_ACCEL_SAMPLING_PERIOD_204US,
    ANET_ACCEL_SAMPLING_PERIOD_332US,
    ANET_ACCEL_SAMPLING_PERIOD_588US,
    ANET_ACCEL_SAMPLING_PERIOD_1100US,
    ANET_ACCEL_SAMPLING_PERIOD_2116US,
    ANET_ACCEL_SAMPLING_PERIOD_4156US,
    ANET_ACCEL_SAMPLING_PERIOD_8244US,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_SAMPLING_PERIOD_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_sampling_period_t;

/** Enum that represents all the AVG bit settings and related number of averages for each bit setting */
typedef enum anet_accel_averaging_factor_e {
    ANET_ACCEL_AVERAGE_FACTOR_1 = 0,
    ANET_ACCEL_AVERAGE_FACTOR_4,
    ANET_ACCEL_AVERAGE_FACTOR_16,
    ANET_ACCEL_AVERAGE_FACTOR_64,
    ANET_ACCEL_AVERAGE_FACTOR_128,
    ANET_ACCEL_AVERAGE_FACTOR_256,
    ANET_ACCEL_AVERAGE_FACTOR_512,
    ANET_ACCEL_AVERAGE_FACTOR_1024,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_AVERAGE_FACTOR_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_averaging_factor_t;

/** Enum that represents buffers on the device for power measurements storing */
typedef enum anet_accel_measurement_buffer_index_e {
    ANET_ACCEL_MEASUREMENT_BUFFER_INDEX_0 = 0,
    ANET_ACCEL_MEASUREMENT_BUFFER_INDEX_1,
    ANET_ACCEL_MEASUREMENT_BUFFER_INDEX_2,
    ANET_ACCEL_MEASUREMENT_BUFFER_INDEX_3,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_MEASUREMENT_BUFFER_INDEX_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_measurement_buffer_index_t;

/** Data of the power measurement samples */
typedef struct {
    float32_t average_value;
    float32_t average_time_value_milliseconds;
    float32_t min_value;
    float32_t max_value;
    uint32_t total_number_of_samples;
} anet_accel_power_measurement_data_t;

/** Additional scan params, for future compatibility */
typedef struct _anet_accel_scan_devices_params_t anet_accel_scan_devices_params_t;

/** Ethernet device information */
typedef struct {
    struct sockaddr_in host_address;
    struct sockaddr_in device_address;
    uint32_t timeout_millis;
    uint8_t max_number_of_attempts;
    uint16_t max_payload_size;
} anet_accel_eth_device_info_t;

/** PCIe device information */
typedef struct {
    uint32_t domain;
    uint32_t bus;
    uint32_t device;
    uint32_t func;
} anet_accel_pcie_device_info_t;

/** AnetAccel device ID string - BDF for PCIe devices, IP address for Ethernet devices. **/
typedef struct {
    char id[ANET_ACCEL_MAX_DEVICE_ID_LENGTH];
} anet_accel_device_id_t;

/** AnetAccel device type */
typedef enum {
    ANET_ACCEL_DEVICE_TYPE_PCIE,
    ANET_ACCEL_DEVICE_TYPE_ETH, /* Deprecated: Ethernet devices no longer supported for anet_accel8 */
    ANET_ACCEL_DEVICE_TYPE_INTEGRATED,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_DEVICE_TYPE_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_device_type_t;

/** Scheduler algorithm */
typedef enum anet_accel_scheduling_algorithm_e {
    /** Scheduling disabled */
    ANET_ACCEL_SCHEDULING_ALGORITHM_NONE = 0,
    /** Round Robin */
    ANET_ACCEL_SCHEDULING_ALGORITHM_ROUND_ROBIN,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_SCHEDULING_ALGORITHM_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_scheduling_algorithm_t;

/** Virtual device parameters */
typedef struct {
    /**
     * Requested number of physical devices. if @a device_ids is not NULL represents
     * the number of ::anet_accel_device_id_t in @a device_ids.
     */
    uint32_t device_count;

    /**
     * Specific device ids to create the vdevice from. If NULL, the vdevice will try to occupy
     * devices from the available pool.
     */
    anet_accel_device_id_t *device_ids;

    /** The scheduling algorithm to use for network group scheduling */
    anet_accel_scheduling_algorithm_t scheduling_algorithm;
    /** Key for using a shared VDevice. To create a unique VDevice, use ANET_ACCEL_UNIQUE_VDEVICE_GROUP_ID */
    const char *group_id;
    /** Flag specifies whether to create the VDevice in AnetAccelRT service or not. Defaults to false */
    bool multi_process_service;
} anet_accel_vdevice_params_t;

/** Device architecture */
typedef enum anet_accel_device_architecture_e {
    ANET_ACCEL_ARCH_ANET_ACCEL8_A0 = 0,
    ANET_ACCEL_ARCH_ANET_ACCEL8,
    ANET_ACCEL_ARCH_ANET_ACCEL8L,
    ANET_ACCEL_ARCH_ANET_ACCEL15H,
    ANET_ACCEL_ARCH_ANET_ACCEL15L,
    ANET_ACCEL_ARCH_ANET_ACCEL15M,
    ANET_ACCEL_ARCH_ANET_ACCEL10H,
    ANET_ACCEL_ARCH_MARS,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_ARCH_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_device_architecture_t;

typedef enum {
    ANET_ACCEL_CPU_ID_0 = 0,
    ANET_ACCEL_CPU_ID_1,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_CPU_ID_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_cpu_id_t;

/** AnetAccel firmware version */
typedef struct {
    uint32_t major;
    uint32_t minor;
    uint32_t revision;
} anet_accel_firmware_version_t;

/** AnetAccel device identity */
typedef struct {
    uint32_t protocol_version;
    anet_accel_firmware_version_t fw_version;
    uint32_t logger_version;
    uint8_t board_name_length DEPRECATED("board_name_length is deprecated. Use product_name_length instead.");
    char board_name[ANET_ACCEL_MAX_BOARD_NAME_LENGTH] DEPRECATED("board_name is deprecated. Use product_name instead.");
    bool is_release;
    bool extended_context_switch_buffer;
    anet_accel_device_architecture_t device_architecture;
    uint8_t serial_number_length;
    char serial_number[ANET_ACCEL_MAX_SERIAL_NUMBER_LENGTH];
    uint8_t part_number_length;
    char part_number[ANET_ACCEL_MAX_PART_NUMBER_LENGTH];
    uint8_t product_name_length;
    char product_name[ANET_ACCEL_MAX_PRODUCT_NAME_LENGTH];
} anet_accel_device_identity_t;

typedef struct {
    bool is_release;
    bool extended_context_switch_buffer;
    anet_accel_firmware_version_t fw_version;
} anet_accel_core_information_t;

/* AnetAccel device boot source */
typedef enum {
    ANET_ACCEL_DEVICE_BOOT_SOURCE_INVALID = 0,
    ANET_ACCEL_DEVICE_BOOT_SOURCE_PCIE,
    ANET_ACCEL_DEVICE_BOOT_SOURCE_FLASH,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_DEVICE_BOOT_SOURCE_MAX = ANET_ACCEL_MAX_ENUM
} anet_accel_device_boot_source_t;

/** AnetAccel device supported features */
typedef struct {
    /** Is ethernet supported */
    bool ethernet;
    /** Is mipi supported */
    bool mipi;
    /** Is pcie supported */
    bool pcie;
    /** Is current monitoring supported */
    bool current_monitoring;
    /** Is current mdio supported */
    bool mdio;
} anet_accel_device_supported_features_t;

/** AnetAccel extended device information */
typedef struct {
    /** The core clock rate */
    uint32_t neural_network_core_clock_rate;
    /** AnetAccel device supported features */
    anet_accel_device_supported_features_t supported_features;
    /** Device boot source */
    anet_accel_device_boot_source_t boot_source;
    /** SOC id */
    uint8_t soc_id[ANET_ACCEL_SOC_ID_LENGTH];
    /** Device lcs */
    uint8_t lcs;
    /** Device Ethernet Mac address */
    uint8_t eth_mac_address[ANET_ACCEL_ETH_MAC_LENGTH];
    /** AnetAccel device unit level tracking id*/
    uint8_t unit_level_tracking_id[ANET_ACCEL_UNIT_LEVEL_TRACKING_BYTES_LENGTH];
    /** AnetAccel device pm values */
    uint8_t soc_pm_values[ANET_ACCEL_SOC_PM_VALUES_BYTES_LENGTH]; 
    /** AnetAccel device GPIO mask values */
    uint16_t gpio_mask;
} anet_accel_extended_device_information_t;

/** Endianness (byte order) */
typedef enum {
    ANET_ACCEL_BIG_ENDIAN = 0,
    ANET_ACCEL_LITTLE_ENDIAN = 1,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_ENDIANNESS_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_endianness_t;

/** I2C slave configuration */
typedef struct {
    anet_accel_endianness_t endianness;
    uint16_t slave_address;
    uint8_t register_address_size;
    uint8_t bus_index;
    bool should_hold_bus;
} anet_accel_i2c_slave_config_t;

/** Firmware user config information */
typedef struct {
    uint32_t version;
    uint32_t entry_count;
    uint32_t total_size;
} anet_accel_fw_user_config_information_t;

/** Data format types */
typedef enum {
    /**
     * Chosen automatically to match the format expected by the device, usually UINT8.
     * Can be checked using ::anet_accel_stream_info_t format.type.
     */
    ANET_ACCEL_FORMAT_TYPE_AUTO                  = 0,

    /** Data format type uint8_t - 1 byte per item, host/device side */
    ANET_ACCEL_FORMAT_TYPE_UINT8                 = 1,

    /** Data format type uint16_t - 2 bytes per item, host/device side */
    ANET_ACCEL_FORMAT_TYPE_UINT16                = 2,

    /** Data format type float32_t - used only on host side (Translated in the quantization process) */
    ANET_ACCEL_FORMAT_TYPE_FLOAT32               = 3,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_FORMAT_TYPE_MAX_ENUM              = ANET_ACCEL_MAX_ENUM
} anet_accel_format_type_t;

/**
 * Data format orders, i.e. how the rows, columns and features are ordered:
 *  - N: Number of images in the batch
 *  - H: Height of the image
 *  - W: Width of the image
 *  - C: Number of channels of the image (e.g. 3 for RGB, 1 for grayscale...)
 */
typedef enum {
    /**
     * Chosen automatically to match the format expected by the device.
     */
    ANET_ACCEL_FORMAT_ORDER_AUTO                             = 0,

    /**
     *  - Host side: [N, H, W, C]
     *  - Device side: [N, H, W, C], where width is padded to 8 bytes
     */
    ANET_ACCEL_FORMAT_ORDER_NHWC                             = 1,

    /**
     *  - Not used for host side
     *  - Device side: [N, H, C, W], where width is padded to 8 bytes
     */
    ANET_ACCEL_FORMAT_ORDER_NHCW                             = 2,

    /**
     * FCR means first channels (features) are sent to HW:
     *  - Host side: [N, H, W, C]
     *  - Device side: [N, H, W, C]:
     *      - Input - channels are expected to be aligned to 8 bytes
     *      - Output - width is padded to 8 bytes
     */
    ANET_ACCEL_FORMAT_ORDER_FCR                              = 3,

    /**
     * F8CR means first 8-channels X width are sent to HW:
     *  - Host side: [N, H, W, C]
     *  - Device side: [N, H, W, 8C], where channels are padded to 8 elements:
     *  - ROW1:
     *      - W X 8C_1, W X 8C_2, ... , W X 8C_n
     *  - ROW2:
     *      - W X 8C_1, W X 8C_2, ... , W X 8C_n
     * ...
     */
    ANET_ACCEL_FORMAT_ORDER_F8CR                             = 4,

    /**
     * Output format of argmax layer:
     * - Host side: [N, H, W, 1]
     * - Device side: [N, H, W, 1], where width is padded to 8 bytes
     */
    ANET_ACCEL_FORMAT_ORDER_NHW                              = 5,

    /**
     * Channels only:
     * - Host side: [N,C]
     * - Device side: [N, C], where channels are padded to 8 bytes
     */
    ANET_ACCEL_FORMAT_ORDER_NC                               = 6,

    /**
     * Bayer format:
     * - Host side: [N, H, W, 1]
     * - Device side: [N, H, W, 1], where width is padded to 8 bytes
     */
    ANET_ACCEL_FORMAT_ORDER_BAYER_RGB                        = 7,

    /**
     * Bayer format, same as ::ANET_ACCEL_FORMAT_ORDER_BAYER_RGB where
     * Channel is 12 bit
     */
    ANET_ACCEL_FORMAT_ORDER_12_BIT_BAYER_RGB                 = 8,

    /**
     * Deprecated. Should use ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_CLASS, ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_SCORE (user formats)
     * or ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_ON_CHIP (device format) instead.
     */
    ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS                        = 9,

    /**
     * - Not used for host side
     * - Device side: [N, H, W, C], where channels are 4 (RGB + 1 padded zero byte) and width is padded to 8 elements
     */
    ANET_ACCEL_FORMAT_ORDER_RGB888                           = 10,

    /**
     * - Host side: [N, C, H, W]
     * - Not used for device side
     */
    ANET_ACCEL_FORMAT_ORDER_NCHW                             = 11,

    /**
     * YUV format, encoding 2 pixels in 32 bits
     *      [Y0, U0, Y1, V0] represents [Y0, U0, V0], [Y1, U0, V0]
     * - Host side: [Y0, U0, Y1, V0]
     * - Device side: [Y0, U0, Y1, V0]
     */
    ANET_ACCEL_FORMAT_ORDER_YUY2                             = 12,

    /**
     * YUV format, encoding 8 pixels in 96 bits
     *      [Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7, U0, V0, U1, V1] represents
     *          [Y0, U0, V0], [Y1, U0, V0], [Y2, U0, V0], [Y3, U0, V0], [Y4, U1, V1], [Y5, U1, V1], [Y6, U1, V1], [Y7, U1, V1]
     * - Not used for device side
     */
    ANET_ACCEL_FORMAT_ORDER_NV12                             = 13,

    /**
     * YUV format, encoding 8 pixels in 96 bits
     *      [Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7, V0, U0, V1, U1] represents
     *          [Y0, V0, U0], [Y1, V0, U0], [Y2, V0, U0], [Y3, V0, U0], [Y4, V1, U1], [Y5, V1, U1], [Y6, V1, U1], [Y7, V1, U1]
     * - Not used for device side
     */
    ANET_ACCEL_FORMAT_ORDER_NV21                             = 14,

    /**
     * Internal implementation for ANET_ACCEL_FORMAT_ORDER_NV12 format
     *      [Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7, U0, V0, U1, V1] is represented by [Y0, Y1, Y2, Y3, U0, V0, Y4, Y5, Y6, Y7, U1, V1]
     * - Not used for host side
     */
    ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_YYUV                       = 15,

    /**
     * Internal implementation for ANET_ACCEL_FORMAT_ORDER_NV21 format
     *      [Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7, V0, U0, V1, U1] is represented by [Y0, Y1, Y2, Y3, V0, U0, Y4, Y5, Y6, Y7, V1, U1]
     * - Not used for host side
     */
    ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_YYVU                       = 16,

    /**
     * RGB, where every row is padded to 4.
     * - Host side: [N, H, W, C], where width*channels are padded to 4.
     * - Not used for device side
     */
    ANET_ACCEL_FORMAT_ORDER_RGB4                             = 17,

    /**
     * YUV format, encoding 8 pixels in 96 bits
     *      [Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7, U0, U1, V0, V1] represents
     *          [Y0, U0, V0,], [Y1, U0, V0], [Y2, U0, V0], [Y3, U0, V0], [Y4, U1, V1], [Y5, U1, V1], [Y6, U1, V1], [Y7, U1, V1]
     * - Not used for device side
     */
    ANET_ACCEL_FORMAT_ORDER_I420                             = 18,

    /**
     * Internal implementation for ANET_ACCEL_FORMAT_ORDER_I420 format
     *      [Y0, Y1, Y2, Y3, Y4, Y5, Y6, Y7, U0, U1, V0, V1] is represented by [Y0, Y1, Y2, Y3, U0, V0, Y4, Y5, Y6, Y7, U1, V1]
     * - Not used for host side
     */
    ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_YYYYUV                     = 19,

    /**
     * NMS_WITH_BYTE_MASK format
     *
     * - Host side
     *      \code
     *      struct (packed) {
     *          uint16_t detections_count;
     *          anet_accel_detection_with_byte_mask_t[detections_count];
     *      };
     *      \endcode
     *
     *      The host format type supported ::ANET_ACCEL_FORMAT_TYPE_FLOAT32.
     *
     * - Not used for device side
     */
    ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_WITH_BYTE_MASK         = 20,

    /**
     * NMS bbox
     * - Device side
     *
     *      Result of NMS layer on chip (Internal implementation)
     *
     * - Not used for host side
     */
    ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_ON_CHIP                = 21,

    /**
     * NMS bbox
     * - Host side
     *
     *      For each class (::anet_accel_nms_shape_t.number_of_classes), the layout is
     *          \code
     *          struct (packed) {
     *              float32_t bbox_count;
     *              anet_accel_bbox_float32_t bbox[bbox_count];
     *          };
     *          \endcode
     *
     *
     *      Maximum amount of bboxes per class is ::anet_accel_nms_shape_t.max_bboxes_per_class.
     *
     * - Not used for device side
     */
    ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_CLASS               = 22,

    /**
     * NMS bbox
     * - Host side
     *
     *      For all classes the layout is
     *          \code
     *          struct (packed) {
     *              uint16_t bbox_count;
     *              anet_accel_detection_t bbox[bbox_count];
     *          };
     *          \endcode
     *
     *
     *      Maximum amount of bboxes is ::anet_accel_nms_shape_t.max_bboxes_total.
     *      It is possible to use ::anet_accel_detections_t to parse the data.
     *
     * - Not used for device side
     */
    ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_BY_SCORE               = 23,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_FORMAT_ORDER_MAX_ENUM             = ANET_ACCEL_MAX_ENUM
} anet_accel_format_order_t;

/** Data format flags */
typedef enum {
    ANET_ACCEL_FORMAT_FLAGS_NONE                 = 0,

    /**
     * If not set, AnetAccelRT performs the quantization (scaling) step.
     * If set:
     * - Input data: AnetAccelRT assumes that the data is already quantized (scaled) by the user,
     *   so it does not perform the quantization (scaling) step.
     * - Output data: The data will be returned to the user without rescaling (i.e., the data won't be rescaled by AnetAccelRT).
     * @note This flag is deprecated and its usage is ignored. Determine whether to quantize (or de-quantize) the data will be decided by
     *       the src-data and dst-data types.
     */
    ANET_ACCEL_FORMAT_FLAGS_QUANTIZED            = 1 << 0,

    /**
     * If set, the frame height/width are transposed. Supported orders:
     *      - ::ANET_ACCEL_FORMAT_ORDER_NHWC
     *      - ::ANET_ACCEL_FORMAT_ORDER_NHW
     *      - ::ANET_ACCEL_FORMAT_ORDER_BAYER_RGB
     *      - ::ANET_ACCEL_FORMAT_ORDER_12_BIT_BAYER_RGB
     *      - ::ANET_ACCEL_FORMAT_ORDER_FCR
     *      - ::ANET_ACCEL_FORMAT_ORDER_F8CR
     * 
     * When set on host side, ::anet_accel_stream_info_t shape of the stream will be a transposed version of the host buffer
     * (The height and width will be swapped)
     */
    ANET_ACCEL_FORMAT_FLAGS_TRANSPOSED          = 1 << 1,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_FORMAT_FLAGS_MAX_ENUM             = ANET_ACCEL_MAX_ENUM
} anet_accel_format_flags_t;

/** AnetAccel data format */
typedef struct {
    anet_accel_format_type_t type;
    anet_accel_format_order_t order;
    anet_accel_format_flags_t flags;
} anet_accel_format_t;

/** Indicates how transformations on the data should be done */
typedef enum {
    /** The vstream will not run the transformation (The data will be in hw format) */
    ANET_ACCEL_STREAM_NO_TRANSFORM               = 0,

    /** The transformation process will be part of the vstream send/recv (The data will be in host format). */
    ANET_ACCEL_STREAM_TRANSFORM_COPY             = 1,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_STREAM_MAX_ENUM                   = ANET_ACCEL_MAX_ENUM
} anet_accel_stream_transform_mode_t;

/** Stream direction - host to device or device to host */
typedef enum {
    ANET_ACCEL_H2D_STREAM                    = 0,
    ANET_ACCEL_D2H_STREAM                    = 1,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_STREAM_DIRECTION_MAX_ENUM     = ANET_ACCEL_MAX_ENUM
} anet_accel_stream_direction_t;

/** Stream flags */
typedef enum {
    ANET_ACCEL_STREAM_FLAGS_NONE     = 0,        /*!< No flags */
    ANET_ACCEL_STREAM_FLAGS_ASYNC    = 1 << 0,   /*!< Async stream */

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_STREAM_FLAGS_MAX_ENUM     = ANET_ACCEL_MAX_ENUM
} anet_accel_stream_flags_t;

/** AnetAccel dma buffer direction */
typedef enum {
    /** Buffers sent from the host (H) to the device (D). Used for input streams */
    ANET_ACCEL_DMA_BUFFER_DIRECTION_H2D    = 0,

    /** Buffers received from the device (D) to the host (H). Used for output streams */
    ANET_ACCEL_DMA_BUFFER_DIRECTION_D2H    = 1,

    /** Buffers can be used both send to the device and received from the device */
    ANET_ACCEL_DMA_BUFFER_DIRECTION_BOTH   = 2,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_DMA_BUFFER_DIRECTION_MAX_ENUM  = ANET_ACCEL_MAX_ENUM
} anet_accel_dma_buffer_direction_t;

// ************************************* NOTE - START ************************************* //
// Dma buffer allocation isn't currently supported and is for internal use only             //
// **************************************************************************************** //
/** AnetAccel buffer flags */
typedef enum {
    ANET_ACCEL_BUFFER_FLAGS_NONE             = 0,        /*!< No flags - heap allocated buffer */
    ANET_ACCEL_BUFFER_FLAGS_DMA              = 1 << 0,   /*!< Buffer is mapped to DMA (will be page aligned implicitly) */
    ANET_ACCEL_BUFFER_FLAGS_CONTINUOUS       = 1 << 1,   /*!< Buffer is physically continuous (will be page aligned implicitly) */
    ANET_ACCEL_BUFFER_FLAGS_SHARED_MEMORY    = 1 << 2,   /*!< Buffer is shared memory (will be page aligned implicitly) */

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_BUFFER_FLAGS_MAX_ENUM     = ANET_ACCEL_MAX_ENUM
} anet_accel_buffer_flags_t;

/** AnetAccel buffer parameters */
typedef struct {
    anet_accel_buffer_flags_t flags;
} anet_accel_buffer_parameters_t;
// ************************************** NOTE - END ************************************** //
// Dma buffer allocation isn't currently supported and is for internal use only             //
// **************************************************************************************** //

/** Input or output data transform parameters */
typedef struct {
    anet_accel_stream_transform_mode_t transform_mode;
    anet_accel_format_t user_buffer_format;
} anet_accel_transform_params_t;

/** Demuxer params */
typedef struct {
    EMPTY_STRUCT_PLACEHOLDER
} anet_accel_demux_params_t;

/** Quantization information.
 * Property of ::anet_accel_stream_info_t, ::anet_accel_vstream_info_t.\n 
 * AnetAccel devices require input data to be quantized/scaled before it is sent. Similarly, data outputted
 * from the device needs to be 'de-quantized'/rescaled as well.
 * Each input/output layer is assigned two floating point values that are parameters to an input/output
 * transformation: qp_zp (zero_point) and qp_scale. These values are stored in the HEF.
 * - Input transformation: Input data is divided by qp_scale and then qp_zp is added to the result.
 * - Output transformation: qp_zp is subtracted from output data and then the result is multiplied by qp_scale.
*/
typedef struct {
    /** zero_point */
    float32_t qp_zp;

    /** scale */
    float32_t qp_scale;

    /** min limit value */
    float32_t limvals_min;

    /** max limit value */
    float32_t limvals_max;
} anet_accel_quant_info_t;

/** Ethernet input stream (host to device) parameters */
typedef struct {
    struct sockaddr_in host_address;
    port_t device_port;
    bool is_sync_enabled;
    uint32_t frames_per_sync;
    uint16_t max_payload_size;

    /**
     * Stream may be rate limited by setting this member to te desired rate other than zero.
     * The limition will only effect the corresponding stream (other network traffic won't be effected).
     * - On linux the "Traffic Control" tool will be used to limit the network rate (see `man tc`):
     *   - This will result in external processes being created at the creation and destruction of the stream
     *   - `sudo` privileges are required.
     *   - Alternatively, use the command line tool `anet_accel_rtcli udp-rate-limiter`, which is also implemented using "Traffic Control".
     *     In this case this member must be set to zero.
     * - On Windows user-mode rate limiting (via a token-bucket) is used:
     *   - User-mode rate limiting is designed to consistently keep the stream at the desired rate, however fluctuations will occur.
     *     This member parameter provides an upper bound on the bandwidth at which the stream will operate.
     */
    uint32_t rate_limit_bytes_per_sec;

    uint32_t buffers_threshold;
} anet_accel_eth_input_stream_params_t;

/** Ethernet output stream (device to host) parameters */
typedef struct {
    struct sockaddr_in host_address;
    port_t device_port;
    bool is_sync_enabled;
    uint16_t max_payload_size;
    uint32_t buffers_threshold;
} anet_accel_eth_output_stream_params_t;

/** PCIe input stream (host to device) parameters */
typedef struct {
    EMPTY_STRUCT_PLACEHOLDER
} anet_accel_pcie_input_stream_params_t;

/** PCIe output stream (device to host) parameters */
typedef struct {
    EMPTY_STRUCT_PLACEHOLDER
} anet_accel_pcie_output_stream_params_t;

/** Indicates amount of pixels per clock on a MIPI stream **/
typedef enum {
    ANET_ACCEL_MIPI_PIXELS_PER_CLOCK_1        = 0b0,
    ANET_ACCEL_MIPI_PIXELS_PER_CLOCK_2        = 0b01,
    ANET_ACCEL_MIPI_PIXELS_PER_CLOCK_4        = 0b10,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_MIPI_PIXELS_PER_CLOCK_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_mipi_pixels_per_clock_t;

/** Indicates Range of MIPI clock selection for a MIPI stream **/
typedef enum {
    ANET_ACCEL_MIPI_CLOCK_SELECTION_80_TO_100_MBPS    = 0b00000,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_100_TO_120_MBPS   = 0b00001,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_120_TO_160_MBPS   = 0b00010,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_160_TO_200_MBPS   = 0b00011,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_200_TO_240_MBPS   = 0b00100,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_240_TO_280_MBPS   = 0b00101,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_280_TO_320_MBPS   = 0b00110,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_320_TO_360_MBPS   = 0b00111,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_360_TO_400_MBPS   = 0b01000,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_400_TO_480_MBPS   = 0b01001,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_480_TO_560_MBPS   = 0b01010,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_560_TO_640_MBPS   = 0b01011,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_640_TO_720_MBPS   = 0b01100,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_720_TO_800_MBPS   = 0b01101,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_800_TO_880_MBPS   = 0b01110,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_880_TO_1040_MBPS  = 0b01111,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_1040_TO_1200_MBPS = 0b10000,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_1200_TO_1350_MBPS = 0b10001,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_1350_TO_1500_MBPS = 0b10010,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_1500_TO_1750_MBPS = 0b10011,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_1750_TO_2000_MBPS = 0b10100,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_2000_TO_2250_MBPS = 0b10101,
    ANET_ACCEL_MIPI_CLOCK_SELECTION_2250_TO_2500_MBPS = 0b10110,

    /** The clock selection is calculated from the data rate. **/
    ANET_ACCEL_MIPI_CLOCK_SELECTION_AUTOMATIC         = 0b111111,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_MIPI_CLOCK_SELECTION_MAX_ENUM          = ANET_ACCEL_MAX_ENUM
} anet_accel_mipi_clock_selection_t;

/** Indicates MIPI Rx data type **/
typedef enum {
    ANET_ACCEL_MIPI_RX_TYPE_RGB_444  = 0x20,
    ANET_ACCEL_MIPI_RX_TYPE_RGB_555  = 0x21,
    ANET_ACCEL_MIPI_RX_TYPE_RGB_565  = 0x22,
    ANET_ACCEL_MIPI_RX_TYPE_RGB_666  = 0x23,
    ANET_ACCEL_MIPI_RX_TYPE_RGB_888  = 0x24,
    ANET_ACCEL_MIPI_RX_TYPE_RAW_6    = 0x28,
    ANET_ACCEL_MIPI_RX_TYPE_RAW_7    = 0x29,
    ANET_ACCEL_MIPI_RX_TYPE_RAW_8    = 0x2a,
    ANET_ACCEL_MIPI_RX_TYPE_RAW_10   = 0x2b,
    ANET_ACCEL_MIPI_RX_TYPE_RAW_12   = 0x2c,
    ANET_ACCEL_MIPI_RX_TYPE_RAW_14   = 0x2d,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_MIPI_RX_TYPE_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_mipi_data_type_rx_t;

/** Indicates ISP input bayer pixel order **/
typedef enum {
    ANET_ACCEL_MIPI_ISP_IMG_IN_ORDER_B_FIRST  = 0,
    ANET_ACCEL_MIPI_ISP_IMG_IN_ORDER_GB_FIRST = 1,
    ANET_ACCEL_MIPI_ISP_IMG_IN_ORDER_GR_FIRST = 2,
    ANET_ACCEL_MIPI_ISP_IMG_IN_ORDER_R_FIRST  = 3,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_MIPI_ISP_IMG_IN_ORDER_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_mipi_isp_image_in_order_t;

/** Indicates ISP output data type **/
typedef enum {
    ANET_ACCEL_MIPI_IMG_OUT_DATA_TYPE_RGB_888  = 0x24,
    ANET_ACCEL_MIPI_IMG_OUT_DATA_TYPE_YUV_422  = 0x1E,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_MIPI_IMG_OUT_DATA_TYPE_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_mipi_isp_image_out_data_type_t;

typedef enum {
    ANET_ACCEL_MIPI_ISP_LIGHT_FREQUENCY_60HZ = 0,
    ANET_ACCEL_MIPI_ISP_LIGHT_FREQUENCY_50HZ = 1,

    /** Max enum value to maintain ABI Integrity */
    ISP_LIGHT_FREQUENCY_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_mipi_isp_light_frequency_t;

/** MIPI params */
typedef struct {
    /** The width in pixels of the image that enter to the mipi CSI. The sensor output.
     *  When isp_enable and isp_crop_enable is false, is also the stream input. **/
    uint16_t img_width_pixels; // sensor_out == mipi_in == ISP_in

    /** The height in pixels of the image that enter to the mipi CSI. The sensor output. 
     *  When isp_enable and isp_crop_enable is false, is also the stream input. **/ 
    uint16_t img_height_pixels; // sensor_out == mipi_in == ISP_in

    /** Number of pixels transmitted at each clock.**/
    anet_accel_mipi_pixels_per_clock_t pixels_per_clock;

    /** Number of lanes to use. **/
    uint8_t number_of_lanes;

    /** Selection of clock range that would be used.
     *  Setting ::ANET_ACCEL_MIPI_CLOCK_SELECTION_AUTOMATIC means that the
     *  clock selection is calculated from the data rate. **/
    anet_accel_mipi_clock_selection_t clock_selection;

    /** The virtual channel index of the MIPI dphy. **/
    uint8_t virtual_channel_index;

    /** Rate of the passed data (MHz). **/
    uint32_t data_rate;
} anet_accel_mipi_common_params_t;

/** ISP params */
typedef struct {
    /** The ISP Rx bayer pixel order. Only relevant when the ISP is enabled. **/
    anet_accel_mipi_isp_image_in_order_t isp_img_in_order;

    /** The data type that the mipi will take out. Only relevant when the ISP is enabled. **/
    anet_accel_mipi_isp_image_out_data_type_t isp_img_out_data_type;

    /** Enable the crop feature in the ISP. Only relevant when the ISP is enabled. **/
    bool isp_crop_enable;

    /** The width in pixels of the output window that the ISP take out. The stream input.
     *  Useful when isp_crop_enable is True. Only relevant when the ISP is enabled. **/
    uint16_t isp_crop_output_width_pixels;

    /** The height in pixels of the output window that the ISP take out. The stream input.
     *  Useful when isp_crop_enable is True. Only relevant when the ISP is enabled. **/
    uint16_t isp_crop_output_height_pixels;

    /** The width start point of the output window that the ISP take out. 
     *  Useful when isp_crop_enable is True. Only relevant when the ISP is enabled. **/
    uint16_t isp_crop_output_width_start_offset_pixels;

    /** The height start point of the output window that the ISP take out. 
     *  Useful when isp_crop_enable is True. Only relevant when the ISP is enabled. **/
    uint16_t isp_crop_output_height_start_offset_pixels;

    /** Enable Test pattern from the ISP. Only relevant when the ISP is enabled. **/
    bool isp_test_pattern_enable;

    /** Don't load the ISP configuration file from the FLASH. Only relevant when the ISP is enabled. **/
    bool isp_configuration_bypass;

    /** Enable the run-time Auto Exposure in the ISP. Only relevant when the ISP is enabled. **/
    bool isp_run_time_ae_enable;

    /** Enable the run-time Auto White Balance in the ISP. Only relevant when the ISP is enabled. **/
    bool isp_run_time_awb_enable;

    /** Enable the run-time Adaptive Function in the ISP. Only relevant when the ISP is enabled. **/
    bool isp_run_time_adt_enable;

    /** Enable the run-time Auto Focus in the ISP. Only relevant when the ISP is enabled. **/
    bool isp_run_time_af_enable;

    /** Interval in milliseconds between ISP run time calculations. Only relevant when the ISP is enabled. **/
    uint16_t isp_run_time_calculations_interval_ms;

    /** Selection of the light frequency. This parameter varies depending on the power grid of the country 
     *  where the product is running. Only relevant when the ISP is enabled. **/
    anet_accel_mipi_isp_light_frequency_t isp_light_frequency;
} anet_accel_isp_params_t;

/** MIPI input stream (host to device) parameters */
typedef struct {
    anet_accel_mipi_common_params_t mipi_common_params;

    /** Selection of which MIPI Rx device to use. **/
    uint8_t mipi_rx_id;

    /** The data type which will be passed over the MIPI. **/
    anet_accel_mipi_data_type_rx_t data_type;

    /** Enable the ISP block in the MIPI dataflow. The ISP is not supported yet. **/
    bool isp_enable;

    anet_accel_isp_params_t isp_params;
} anet_accel_mipi_input_stream_params_t;

/** Core input stream (host to device) parameters */
typedef struct {
    EMPTY_STRUCT_PLACEHOLDER
} anet_accel_integrated_input_stream_params_t;

/** Core output stream (device to host) parameters */
typedef struct {
    EMPTY_STRUCT_PLACEHOLDER
} anet_accel_integrated_output_stream_params_t;

typedef enum {
    ANET_ACCEL_STREAM_INTERFACE_PCIE = 0,
    ANET_ACCEL_STREAM_INTERFACE_ETH,
    ANET_ACCEL_STREAM_INTERFACE_MIPI,
    ANET_ACCEL_STREAM_INTERFACE_INTEGRATED,

    /** Max enum value to maintain ABI Integrity */
   ANET_ACCEL_STREAM_INTERFACE_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_stream_interface_t;

/** AnetAccel stream parameters */
typedef struct {
    anet_accel_stream_interface_t stream_interface;
    anet_accel_stream_direction_t direction;
    anet_accel_stream_flags_t flags;
    union {
        anet_accel_pcie_input_stream_params_t pcie_input_params;
        anet_accel_integrated_input_stream_params_t integrated_input_params;
        anet_accel_eth_input_stream_params_t eth_input_params;
        anet_accel_mipi_input_stream_params_t mipi_input_params;
        anet_accel_pcie_output_stream_params_t pcie_output_params;
        anet_accel_integrated_output_stream_params_t integrated_output_params;
        anet_accel_eth_output_stream_params_t eth_output_params;
    };
} anet_accel_stream_parameters_t;

/** AnetAccel stream parameters per stream_name */
typedef struct {
    char name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
    anet_accel_stream_parameters_t stream_params;
} anet_accel_stream_parameters_by_name_t;

/** Virtual stream statistics flags */
typedef enum {
    ANET_ACCEL_VSTREAM_STATS_NONE            = 0,        /*!< No stats */
    ANET_ACCEL_VSTREAM_STATS_MEASURE_FPS     = 1 << 0,   /*!< Measure vstream FPS */
    ANET_ACCEL_VSTREAM_STATS_MEASURE_LATENCY = 1 << 1,   /*!< Measure vstream latency */

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_VSTREAM_STATS_MAX_ENUM        = ANET_ACCEL_MAX_ENUM
} anet_accel_vstream_stats_flags_t;

/** Pipeline element statistics flags */
typedef enum {
    ANET_ACCEL_PIPELINE_ELEM_STATS_NONE                  = 0,        /*!< No stats */
    ANET_ACCEL_PIPELINE_ELEM_STATS_MEASURE_FPS           = 1 << 0,   /*!< Measure element FPS */
    ANET_ACCEL_PIPELINE_ELEM_STATS_MEASURE_LATENCY       = 1 << 1,   /*!< Measure element latency */
    ANET_ACCEL_PIPELINE_ELEM_STATS_MEASURE_QUEUE_SIZE    = 1 << 2,   /*!< Measure element queue size */

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_PIPELINE_ELEM_STATS_MAX_ENUM              = ANET_ACCEL_MAX_ENUM
} anet_accel_pipeline_elem_stats_flags_t;

/** Virtual stream params */
typedef struct {
    anet_accel_format_t user_buffer_format;
    uint32_t timeout_ms;
    uint32_t queue_size;
    anet_accel_vstream_stats_flags_t vstream_stats_flags;
    anet_accel_pipeline_elem_stats_flags_t pipeline_elements_stats_flags;
} anet_accel_vstream_params_t;

/** Input virtual stream parameters */
typedef struct {
    char name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
    anet_accel_vstream_params_t params;
} anet_accel_input_vstream_params_by_name_t;

/** Output virtual stream parameters */
typedef struct {
    char name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
    anet_accel_vstream_params_t params;
} anet_accel_output_vstream_params_by_name_t;

/** Output virtual stream name by group */
typedef struct {
    char name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
    uint8_t pipeline_group_index;
} anet_accel_output_vstream_name_by_group_t;

/** Image shape */
typedef struct {
    uint32_t height;
    uint32_t width;
    uint32_t features;
} anet_accel_3d_image_shape_t;

typedef enum
{
  ANET_ACCEL_PIX_BUFFER_MEMORY_TYPE_USERPTR,
  ANET_ACCEL_PIX_BUFFER_MEMORY_TYPE_DMABUF,
} anet_accel_pix_buffer_memory_type_t;

/** image buffer plane */
typedef struct {
    /** actual data */
    uint32_t bytes_used;
    uint32_t plane_size;
    /* Union in case the buffer is a user buffer or DMA buffer */
    union
    {
        void *user_ptr;
        int fd;
    };
} anet_accel_pix_buffer_plane_t;

/** image buffer */
typedef struct {
    uint32_t index;
    anet_accel_pix_buffer_plane_t planes[MAX_NUMBER_OF_PLANES];
    uint32_t number_of_planes;
    anet_accel_pix_buffer_memory_type_t memory_type;
} anet_accel_pix_buffer_t;

/** dma buffer - intended for use with Linux's dma-buf sub system */
typedef struct {
    int fd;
    size_t size;
} anet_accel_dma_buffer_t;

typedef struct {
    uint32_t class_group_index;
    char original_name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
} anet_accel_nms_defuse_info_t;

typedef enum {
    ANET_ACCEL_BURST_TYPE_H8_BBOX = 0,
    ANET_ACCEL_BURST_TYPE_H15_BBOX,
    ANET_ACCEL_BURST_TYPE_H8_PER_CLASS,
    ANET_ACCEL_BURST_TYPE_H15_PER_CLASS,
    ANET_ACCEL_BURST_TYPE_H15_PER_FRAME,

    ANET_ACCEL_BURST_TYPE_COUNT
} anet_accel_nms_burst_type_t;

/** NMS Internal HW Info */
typedef struct {
    /** Amount of NMS classes */
    uint32_t number_of_classes;
    /** Maximum amount of bboxes per nms class */
    uint32_t max_bboxes_per_class;
    /** Maximum amount of total bboxes */
    uint32_t max_bboxes_total;
    /** Internal usage */
    uint32_t bbox_size;
    /** Internal usage */
    uint32_t chunks_per_frame;
    bool is_defused;
    anet_accel_nms_defuse_info_t defuse_info;
    /** Size of NMS burst in bytes */
    uint32_t burst_size;
    /** NMS burst type */
    anet_accel_nms_burst_type_t burst_type;
} anet_accel_nms_info_t;

/** NMS Fuse Input */
typedef struct {
    void *buffer;
    size_t size;
    anet_accel_nms_info_t nms_info;
} anet_accel_nms_fuse_input_t;

/** Shape of nms result */
typedef struct {
    /** Amount of NMS classes */
    uint32_t number_of_classes;
    /** Maximum amount of bboxes per nms class */
    uint32_t max_bboxes_per_class;
    /** Maximum amount of total bboxes */
    uint32_t max_bboxes_total;
    /** Maximum accumulated mask size for all of the detections in a frame.
     *  Used only with 'ANET_ACCEL_FORMAT_ORDER_ANET_ACCEL_NMS_WITH_BYTE_MASK' format order.
     *  The default value is (`input_image_size` * 2)
     */
    uint32_t max_accumulated_mask_size;
} anet_accel_nms_shape_t;

#pragma pack(push, 1)
typedef struct {
    uint16_t y_min;
    uint16_t x_min;
    uint16_t y_max;
    uint16_t x_max;
    uint16_t score;
} anet_accel_bbox_t;

typedef struct {
    float32_t y_min;
    float32_t x_min;
    float32_t y_max;
    float32_t x_max;
    float32_t score;
} anet_accel_bbox_float32_t;

typedef struct {
    float32_t y_min;
    float32_t x_min;
    float32_t y_max;
    float32_t x_max;
} anet_accel_rectangle_t;

typedef struct {
    float32_t y_min;
    float32_t x_min;
    float32_t y_max;
    float32_t x_max;
    float32_t score;
    uint16_t class_id;
} anet_accel_detection_t;

#if defined(_MSC_VER)
// TODO: warning C4200
#pragma warning(push)
#pragma warning(disable: 4200)
#endif
typedef struct {
    /** Number of detections */
    uint16_t count;

    /** Array of detections (it's size is determined by count field) */
    anet_accel_detection_t detections[0];
} anet_accel_detections_t;
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

typedef struct {
    /** Detection's box coordinates */
    anet_accel_rectangle_t box;

    /** Detection's score */
    float32_t score;

    /** Detection's class id */
    uint16_t class_id;

    /** Mask size in bytes */
    size_t mask_size;

    /**
     * Byte Mask:
     * The mask is a binary mask that defines a region of interest (ROI) of the image.
     * Mask pixel values of 1 indicate image pixels that belong to the ROI.
     * Mask pixel values of 0 indicate image pixels that are part of the background.
     *
     * The size of the mask is the size of the box, in the original input image's dimensions.
     * Mask width = ceil((box.x_max - box.x_min) * image_width)
     * Mask height = ceil((box.y_max - box.y_min) * image_height)
     * First pixel represents the pixel (x_min * image_width, y_min * image_height) in the original input image.
    */
    uint8_t *mask;
} anet_accel_detection_with_byte_mask_t;
#pragma pack(pop)

/**
 * Completion info struct passed to the ::anet_accel_stream_write_async_callback_t after the async operation is
 * done or has failed.
 */
typedef struct {
    /**
     * Status of the async transfer:
     *  - ::ANET_ACCEL_SUCCESS - The transfer is complete.
     *  - ::ANET_ACCEL_STREAM_ABORT - The transfer was canceled (can happen after network deactivation).
     *  - Any other ::anet_accel_status on unexpected errors.
     */
    anet_accel_status status;

    /** Address of the buffer passed to the async operation */
    const void *buffer_addr;

    /** Size of the buffer passed to the async operation. */
    size_t buffer_size;

    /** User specific data. Can be used as a context for the callback. */
    void *opaque;
} anet_accel_stream_write_async_completion_info_t;

/**
 * Async stream write complete callback prototype.
 */
typedef void (*anet_accel_stream_write_async_callback_t)(const anet_accel_stream_write_async_completion_info_t *info);

/**
 * Completion info struct passed to the ::anet_accel_stream_read_async_callback_t after the async operation is
 * done or has failed.
 */
typedef struct {
    /**
     * Status of the async transfer:
     *  - ::ANET_ACCEL_SUCCESS - The transfer is complete.
     *  - ::ANET_ACCEL_STREAM_ABORT - The transfer was canceled (can happen after network deactivation).
     *  - Any other ::anet_accel_status on unexpected errors.
     */
    anet_accel_status status;

    /** Address of the buffer passed to the async operation */
    void *buffer_addr;

    /** Size of the buffer passed to the async operation. */
    size_t buffer_size;

    /** User specific data. Can be used as a context for the callback. */
    void *opaque;
} anet_accel_stream_read_async_completion_info_t;
/**

 * Async stream read complete callback prototype.
 */
typedef void (*anet_accel_stream_read_async_callback_t)(const anet_accel_stream_read_async_completion_info_t *info);

/**
 * Input or output stream information. In case of multiple inputs or outputs, each one has
 * its own stream.
 */
typedef struct {
    /* Union to contain shapes and nms parameters - they cannot exist at the same time */
    union
    {
        struct
        {
            anet_accel_3d_image_shape_t shape;
            anet_accel_3d_image_shape_t hw_shape;
        };

        anet_accel_nms_info_t nms_info;
    };

    uint32_t hw_data_bytes;
    uint32_t hw_frame_size;
    anet_accel_format_t format;
    anet_accel_stream_direction_t direction;
    uint8_t index;
    char name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
    anet_accel_quant_info_t quant_info;
    bool is_mux;
} anet_accel_stream_info_t;

/**
 * Input or output vstream information.
 */
typedef struct {
    char name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
    char network_name[ANET_ACCEL_MAX_NETWORK_NAME_SIZE];
    anet_accel_stream_direction_t direction;
    /* Buffer format sent/received from the vstream. The user normally override this format 
       by passing its own user_buffer_format inside ::anet_accel_vstream_params_t structure.*/
    anet_accel_format_t format;

    union
    {
        /* Frame shape */
        anet_accel_3d_image_shape_t shape;
        /* NMS shape, only valid if format.order is one of the NMS orders */
        anet_accel_nms_shape_t nms_shape;
    };

    anet_accel_quant_info_t quant_info;
} anet_accel_vstream_info_t;

/** Power modes */
typedef enum {
    ANET_ACCEL_POWER_MODE_PERFORMANCE       = 0,
    ANET_ACCEL_POWER_MODE_ULTRA_PERFORMANCE = 1,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_POWER_MODE_MAX_ENUM          = ANET_ACCEL_MAX_ENUM
} anet_accel_power_mode_t;

/** Latency measurement flags */
typedef enum {
    ANET_ACCEL_LATENCY_NONE              = 0,
    ANET_ACCEL_LATENCY_MEASURE           = 1 << 0,
    ANET_ACCEL_LATENCY_CLEAR_AFTER_GET   = 1 << 1,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_LATENCY_MAX_ENUM          = ANET_ACCEL_MAX_ENUM
} anet_accel_latency_measurement_flags_t;

typedef struct {
    /**
     * This parameter determines the number of frames that will be sent for inference in a single batch.
     * If a scheduler is enabled, this parameter determines the 'burst size' - the max number of frames after which the scheduler will attempt
     *  to switch to another model.
     * If scheduler is disabled, the number of frames for inference should be a multiplication of batch_size (unless model is in single context).
     *
     * User is advised to modify this (single network parameter) or @a anet_accel_configure_network_group_params_t batch size parameter. Not both.
     * In case user wishes to work with the same batch size for all networks inside a network group, user is advised to set batch_size in @a anet_accel_configure_network_group_params_t.
     * In case user wished to work with batch size per network, user is advised to use this parameter.

     * @note The default value is @a ANET_ACCEL_DEFAULT_BATCH_SIZE - which means the batch is determined by AnetAccelRT automatically.
     */
    uint16_t batch_size;
} anet_accel_network_parameters_t;

typedef struct {
    char name[ANET_ACCEL_MAX_NETWORK_NAME_SIZE];
    anet_accel_network_parameters_t network_params;
} anet_accel_network_parameters_by_name_t;

/** AnetAccel configure parameters per network_group */
typedef struct {
    char name[ANET_ACCEL_MAX_NETWORK_GROUP_NAME_SIZE];
    /** This parameter is only used in multi-context network_groups. In case of name missmatch, default value @a ANET_ACCEL_DEFAULT_BATCH_SIZE is used */
    uint16_t batch_size;
    anet_accel_power_mode_t power_mode;
    anet_accel_latency_measurement_flags_t latency;
    size_t stream_params_by_name_count;
    anet_accel_stream_parameters_by_name_t stream_params_by_name[ANET_ACCEL_MAX_STREAMS_COUNT];
    size_t network_params_by_name_count;
    anet_accel_network_parameters_by_name_t network_params_by_name[ANET_ACCEL_MAX_NETWORKS_IN_NETWORK_GROUP];
} anet_accel_configure_network_group_params_t;

/** AnetAccel configure parameters */
typedef struct {
    size_t network_group_params_count;
    anet_accel_configure_network_group_params_t network_group_params[ANET_ACCEL_MAX_NETWORK_GROUPS];
} anet_accel_configure_params_t;

/** AnetAccel network_group parameters */
typedef struct {
    EMPTY_STRUCT_PLACEHOLDER
} anet_accel_activate_network_group_params_t;

/** AnetAccel network group info */
typedef struct {
    char name[ANET_ACCEL_MAX_NETWORK_GROUP_NAME_SIZE];
    bool is_multi_context;
} anet_accel_network_group_info_t;

/** AnetAccel layer name */
typedef struct {
    char name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
} anet_accel_layer_name_t;

typedef struct {
    char name[ANET_ACCEL_MAX_NETWORK_NAME_SIZE];
} anet_accel_network_info_t;

/** Notification IDs and structures section start */
#pragma pack(push, 1)

/** Notification IDs, for each notification, one of the ::anet_accel_notification_message_parameters_t union will be set. */
typedef enum {
    /** Matches anet_accel_notification_message_parameters_t::rx_error_notification. */
    ANET_ACCEL_NOTIFICATION_ID_ETHERNET_RX_ERROR = 0,
    /** Matches anet_accel_notification_message_parameters_t::health_monitor_temperature_alarm_notification */
    ANET_ACCEL_NOTIFICATION_ID_HEALTH_MONITOR_TEMPERATURE_ALARM,
    /** Matches anet_accel_notification_message_parameters_t::health_monitor_dataflow_shutdown_notification */
    ANET_ACCEL_NOTIFICATION_ID_HEALTH_MONITOR_DATAFLOW_SHUTDOWN,
    /** Matches anet_accel_notification_message_parameters_t::health_monitor_overcurrent_alert_notification */
    ANET_ACCEL_NOTIFICATION_ID_HEALTH_MONITOR_OVERCURRENT_ALARM,
    /** Matches anet_accel_notification_message_parameters_t::health_monitor_lcu_ecc_error_notification */
    ANET_ACCEL_NOTIFICATION_ID_LCU_ECC_CORRECTABLE_ERROR,
    /** Matches anet_accel_notification_message_parameters_t::health_monitor_lcu_ecc_error_notification */
    ANET_ACCEL_NOTIFICATION_ID_LCU_ECC_UNCORRECTABLE_ERROR,
    /** Matches anet_accel_notification_message_parameters_t::health_monitor_cpu_ecc_notification */
    ANET_ACCEL_NOTIFICATION_ID_CPU_ECC_ERROR,
    /** Matches anet_accel_notification_message_parameters_t::health_monitor_cpu_ecc_notification */
    ANET_ACCEL_NOTIFICATION_ID_CPU_ECC_FATAL,
    /** Matches anet_accel_notification_message_parameters_t::debug_notification */
    ANET_ACCEL_NOTIFICATION_ID_DEBUG,
    /** Matches anet_accel_notification_message_parameters_t::context_switch_breakpoint_reached_notification */
    ANET_ACCEL_NOTIFICATION_ID_CONTEXT_SWITCH_BREAKPOINT_REACHED,
    /** Matches anet_accel_notification_message_parameters_t::health_monitor_clock_changed_notification */
    ANET_ACCEL_NOTIFICATION_ID_HEALTH_MONITOR_CLOCK_CHANGED_EVENT,
    /** Matches anet_accel_notification_message_parameters_t::anet_accel_hw_infer_manager_infer_done_notification */
    ANET_ACCEL_NOTIFICATION_ID_HW_INFER_MANAGER_INFER_DONE,
    /** Matches anet_accel_notification_message_parameters_t::context_switch_run_time_error */
    ANET_ACCEL_NOTIFICATION_ID_CONTEXT_SWITCH_RUN_TIME_ERROR_EVENT,
    /** Matched anet_accel_notification_message_parameters_t::start_update_cache_offset_notification */
    ANET_ACCEL_NOTIFICATION_ID_START_UPDATE_CACHE_OFFSET,

    /** Must be last! */
    ANET_ACCEL_NOTIFICATION_ID_COUNT,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_NOTIFICATION_ID_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_notification_id_t;

/** Rx error notification message */
typedef struct {
    uint32_t error;
    uint32_t queue_number;
    uint32_t rx_errors_count;
} anet_accel_rx_error_notification_message_t;

/** Debug notification message */
typedef struct {
    uint32_t connection_status;
    uint32_t connection_type;
    uint32_t vdma_is_active;
    uint32_t host_port;
    uint32_t host_ip_addr;
} anet_accel_debug_notification_message_t;

/** Health monitor - Dataflow shutdown notification message */
typedef struct {
    float32_t ts0_temperature;
    float32_t ts1_temperature;
} anet_accel_health_monitor_dataflow_shutdown_notification_message_t;

typedef enum {
    ANET_ACCEL_TEMPERATURE_PROTECTION_TEMPERATURE_ZONE__GREEN = 0,
    ANET_ACCEL_TEMPERATURE_PROTECTION_TEMPERATURE_ZONE__ORANGE = 1,
    ANET_ACCEL_TEMPERATURE_PROTECTION_TEMPERATURE_ZONE__RED = 2
} anet_accel_temperature_protection_temperature_zone_t;

/** Health monitor - Temperature alarm notification message */
typedef struct {
    anet_accel_temperature_protection_temperature_zone_t temperature_zone;
    uint32_t alarm_ts_id;
    float32_t ts0_temperature;
    float32_t ts1_temperature;
} anet_accel_health_monitor_temperature_alarm_notification_message_t;

typedef enum {
    ANET_ACCEL_OVERCURRENT_PROTECTION_OVERCURRENT_ZONE__GREEN = 0,
    ANET_ACCEL_OVERCURRENT_PROTECTION_OVERCURRENT_ZONE__RED = 1
} anet_accel_overcurrent_protection_overcurrent_zone_t;

/** Health monitor - Overcurrent alert notification message */
typedef struct {
    anet_accel_overcurrent_protection_overcurrent_zone_t overcurrent_zone;
    float32_t exceeded_alert_threshold;
    bool is_last_overcurrent_violation_reached;
} anet_accel_health_monitor_overcurrent_alert_notification_message_t;

/** Health monitor - LCU ECC error notification message */
typedef struct {
    /* bitmap - bit per cluster */
    uint16_t cluster_error;
} anet_accel_health_monitor_lcu_ecc_error_notification_message_t;

/** Health monitor - CPU ECC error notification message */
typedef struct {
    uint32_t memory_bitmap;
} anet_accel_health_monitor_cpu_ecc_notification_message_t;

typedef struct {
    // In percentage
    float32_t cpu_utilization;
    // In bytes
    int64_t ram_size_total;
    // In bytes
    int64_t ram_size_used;
    // In percentage
    float32_t nnc_utilization;
    // Per second
    int32_t ddr_noc_total_transactions;
    // In percentage
    int32_t dsp_utilization;
} anet_accel_performance_stats_t;

typedef struct {
    float32_t on_die_temperature;
    float32_t on_die_voltage;
    int32_t startup_bist_mask;
} anet_accel_health_stats_t;

/** Context switch - breakpoint reached notification message */
typedef struct {
    uint8_t network_group_index;
    uint16_t batch_index;
    uint16_t context_index;
    uint16_t action_index;
} anet_accel_context_switch_breakpoint_reached_message_t;

/** Health monitor - System's clock has been changed notification message */
typedef struct {
    uint32_t previous_clock;
    uint32_t current_clock;
} anet_accel_health_monitor_clock_changed_notification_message_t;

typedef struct {
    uint32_t infer_cycles;
} anet_accel_hw_infer_manager_infer_done_notification_message_t;

typedef struct {
    uint64_t cache_id_bitmask;
} anet_accel_start_update_cache_offset_notification_message_t;

typedef struct {
    uint32_t exit_status;
    uint8_t network_group_index;
    uint16_t batch_index;
    uint16_t context_index;
    uint16_t action_index;
} anet_accel_context_switch_run_time_error_message_t;

/** Union of all notification messages parameters. See ::anet_accel_notification_t */
typedef union {
    /** Ethernet rx error */
    anet_accel_rx_error_notification_message_t rx_error_notification;
    /** Internal usage */
    anet_accel_debug_notification_message_t debug_notification;
    /** Dataflow shutdown due to health monitor event */
    anet_accel_health_monitor_dataflow_shutdown_notification_message_t health_monitor_dataflow_shutdown_notification;
    /** Chip temperature alarm */
    anet_accel_health_monitor_temperature_alarm_notification_message_t health_monitor_temperature_alarm_notification;
    /** Chip overcurrent alert */
    anet_accel_health_monitor_overcurrent_alert_notification_message_t health_monitor_overcurrent_alert_notification;
    /** Core ecc error notification */
    anet_accel_health_monitor_lcu_ecc_error_notification_message_t health_monitor_lcu_ecc_error_notification;
    /** Chip ecc error notification */
    anet_accel_health_monitor_cpu_ecc_notification_message_t health_monitor_cpu_ecc_notification;
    /** Internal usage */
    anet_accel_context_switch_breakpoint_reached_message_t context_switch_breakpoint_reached_notification;
    /** Neural network core clock changed due to health monitor event */
    anet_accel_health_monitor_clock_changed_notification_message_t health_monitor_clock_changed_notification;
    /* HW infer manager finished infer notification */
    anet_accel_hw_infer_manager_infer_done_notification_message_t hw_infer_manager_infer_done_notification;
    /** context switch run time error event */
    anet_accel_context_switch_run_time_error_message_t context_switch_run_time_error;
    /** Start cache offset update notification */
    anet_accel_start_update_cache_offset_notification_message_t start_update_cache_offset_notification;
} anet_accel_notification_message_parameters_t;

/** Notification data that will be passed to the callback passed in ::anet_accel_notification_callback */
typedef struct {
    anet_accel_notification_id_t id;
    uint32_t sequence;
    anet_accel_notification_message_parameters_t body;
} anet_accel_notification_t;

#pragma pack(pop)
/** Notification IDs and structures section end */

/**
 * A notification callback. See ::anet_accel_set_notification_callback
 *
 * @param[in] device                The ::anet_accel_device that got the notification.
 * @param[in] notification          The notification data.
 * @param[in] opaque                User specific data.
 * @warning Throwing exceptions in the callback is not supported!
 */
typedef void (*anet_accel_notification_callback)(anet_accel_device device, const anet_accel_notification_t *notification, void *opaque);
/** AnetAccel device reset modes */
typedef enum {
    ANET_ACCEL_RESET_DEVICE_MODE_CHIP        = 0,
    ANET_ACCEL_RESET_DEVICE_MODE_NN_CORE     = 1,
    ANET_ACCEL_RESET_DEVICE_MODE_SOFT        = 2,
    ANET_ACCEL_RESET_DEVICE_MODE_FORCED_SOFT = 3,

    ANET_ACCEL_RESET_DEVICE_MODE_MAX_ENUM    = ANET_ACCEL_MAX_ENUM
} anet_accel_reset_device_mode_t;

typedef enum {
    ANET_ACCEL_WATCHDOG_MODE_HW_SW           = 0,
    ANET_ACCEL_WATCHDOG_MODE_HW_ONLY         = 1,

    ANET_ACCEL_WATCHDOG_MODE_MAX_ENUM        = ANET_ACCEL_MAX_ENUM
} anet_accel_watchdog_mode_t;

/**
 * AnetAccel chip temperature info. The temperature is in Celsius.
 */
typedef struct {
    float32_t ts0_temperature;
    float32_t ts1_temperature;
    uint16_t sample_count;
} anet_accel_chip_temperature_info_t;

typedef struct {
    float32_t temperature_threshold;
    float32_t hysteresis_temperature_threshold;
    uint32_t throttling_nn_clock_freq;
} anet_accel_throttling_level_t;

typedef struct {
    bool overcurrent_protection_active;
    uint8_t current_overcurrent_zone;
    float32_t red_overcurrent_threshold;
    bool overcurrent_throttling_active;
    bool temperature_throttling_active;
    uint8_t current_temperature_zone;
    int8_t current_temperature_throttling_level;
    anet_accel_throttling_level_t temperature_throttling_levels[ANET_ACCEL_MAX_TEMPERATURE_THROTTLING_LEVELS_NUMBER];
    int32_t orange_temperature_threshold;
    int32_t orange_hysteresis_temperature_threshold;
    int32_t red_temperature_threshold;
    int32_t red_hysteresis_temperature_threshold;
    uint32_t requested_overcurrent_clock_freq;
    uint32_t requested_temperature_clock_freq;
} anet_accel_health_info_t;

typedef struct {
    void* buffer;
    size_t size;
} anet_accel_stream_raw_buffer_t;

typedef struct {
    char name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
    anet_accel_stream_raw_buffer_t raw_buffer;
} anet_accel_stream_raw_buffer_by_name_t;

typedef struct {
    float64_t avg_hw_latency_ms;
} anet_accel_latency_measurement_result_t;

typedef struct {
    char stream_name[ANET_ACCEL_MAX_STREAM_NAME_SIZE];
    uint32_t rate;
} anet_accel_rate_limit_t;

typedef enum {
    ANET_ACCEL_SENSOR_TYPES_GENERIC = 0,
    ANET_ACCEL_SENSOR_TYPES_ONSEMI_AR0220AT,
    ANET_ACCEL_SENSOR_TYPES_RASPICAM,
    ANET_ACCEL_SENSOR_TYPES_ONSEMI_AS0149AT,
    ANET_ACCEL_SENSOR_TYPES_ANET_ACCEL8_ISP = 0x80000000,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_SENSOR_TYPES_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_sensor_types_t;

typedef enum {
    ANET_ACCEL_FW_LOGGER_INTERFACE_PCIE     = 1 << 0,
    ANET_ACCEL_FW_LOGGER_INTERFACE_UART     = 1 << 1,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_FW_LOGGER_INTERFACE_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_fw_logger_interface_t;

typedef enum {
    ANET_ACCEL_FW_LOGGER_LEVEL_TRACE = 0,
    ANET_ACCEL_FW_LOGGER_LEVEL_DEBUG = 1,
    ANET_ACCEL_FW_LOGGER_LEVEL_INFO  = 2,
    ANET_ACCEL_FW_LOGGER_LEVEL_WARN  = 3,
    ANET_ACCEL_FW_LOGGER_LEVEL_ERROR = 4,
    ANET_ACCEL_FW_LOGGER_LEVEL_FATAL = 5,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_FW_LOGGER_LEVEL_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_fw_logger_level_t;

#define ANET_ACCEL_DEFAULT_TRANSFORM_PARAMS                                       \
    {                                                                        \
        .transform_mode = ANET_ACCEL_STREAM_TRANSFORM_COPY,                       \
        .user_buffer_format = {                                              \
            .type =  ANET_ACCEL_FORMAT_TYPE_AUTO,                                 \
            .order = ANET_ACCEL_FORMAT_ORDER_AUTO,                                \
            .flags = ANET_ACCEL_FORMAT_FLAGS_QUANTIZED,                           \
        },                                                                   \
    }                                                                        \

#define ANET_ACCEL_DEFAULT_SOCKADDR                                               \
    {                                                                        \
        .sin_family = AF_INET,                                               \
        .sin_port = 0,                                                       \
        .sin_addr = {                                                        \
            .s_addr = INADDR_ANY                                             \
        },                                                                   \
        .sin_zero = {0}                                                      \
    }

#define ANET_ACCEL_ETH_INPUT_STREAM_PARAMS_DEFAULT                                \
    {                                                                        \
        .host_address = ANET_ACCEL_DEFAULT_SOCKADDR,                              \
        .device_port = ANET_ACCEL_DEFAULT_ETH_DEVICE_PORT,                        \
        .is_sync_enabled = false,                                            \
        .frames_per_sync = 0,                                                \
        .max_payload_size = ANET_ACCEL_DEFAULT_ETH_MAX_PAYLOAD_SIZE,              \
        .rate_limit_bytes_per_sec = 0,                                       \
        .buffers_threshold = ANET_ACCEL_DEFAULT_BUFFERS_THRESHOLD                 \
    }

#define ANET_ACCEL_ETH_OUTPUT_STREAM_PARAMS_DEFAULT                               \
    {                                                                        \
        .host_address = ANET_ACCEL_DEFAULT_SOCKADDR,                              \
        .device_port = ANET_ACCEL_DEFAULT_ETH_DEVICE_PORT,                        \
        .is_sync_enabled = false,                                            \
        .max_payload_size = ANET_ACCEL_DEFAULT_ETH_MAX_PAYLOAD_SIZE,              \
        .buffers_threshold = ANET_ACCEL_DEFAULT_BUFFERS_THRESHOLD                 \
    }

#define ANET_ACCEL_PCIE_STREAM_PARAMS_DEFAULT                                     \
    {                                                                        \
    }

#define ANET_ACCEL_MIPI_INPUT_STREAM_PARAMS_DEFAULT                               \
    {                                                                        \
        .mipi_common_params = {                                              \
            .img_width_pixels = 1920,                                        \
            .img_height_pixels = 1080,                                       \
            .pixels_per_clock = ANET_ACCEL_MIPI_PIXELS_PER_CLOCK_4,               \
            .number_of_lanes = 2,                                            \
            .clock_selection = ANET_ACCEL_MIPI_CLOCK_SELECTION_AUTOMATIC,         \
            .virtual_channel_index = 0,                                      \
            .data_rate = 260                                                 \
        },                                                                   \
        .mipi_rx_id = 0,                                                     \
        .data_type = ANET_ACCEL_MIPI_RX_TYPE_RAW_8,                               \
        .isp_enable = false,                                                 \
        .isp_params = {                                                      \
            .isp_img_in_order = ANET_ACCEL_MIPI_ISP_IMG_IN_ORDER_GR_FIRST,        \
            .isp_img_out_data_type = ANET_ACCEL_MIPI_IMG_OUT_DATA_TYPE_RGB_888,   \
            .isp_crop_enable = false,                                        \
            .isp_crop_output_width_pixels = 1920,                            \
            .isp_crop_output_height_pixels = 1080,                           \
            .isp_crop_output_width_start_offset_pixels = 0,                  \
            .isp_crop_output_height_start_offset_pixels = 0,                 \
            .isp_test_pattern_enable = true,                                 \
            .isp_configuration_bypass = false,                               \
            .isp_run_time_ae_enable = true,                                  \
            .isp_run_time_awb_enable = true,                                 \
            .isp_run_time_adt_enable = true,                                 \
            .isp_run_time_af_enable = false,                                 \
            .isp_run_time_calculations_interval_ms = 0,                      \
            .isp_light_frequency = ANET_ACCEL_MIPI_ISP_LIGHT_FREQUENCY_50HZ       \
        }                                                                    \
    }

#define ANET_ACCEL_ACTIVATE_NETWORK_GROUP_PARAMS_DEFAULT                          \
    {                                                                        \
    }

/**
 * Retrieves anet_accel_rt library version.
 * 
 * @param[out] version         Will be filled with anet_accel_rt library version.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_library_version(anet_accel_version_t *version);

/**
 * Returns a string format of @ status.
 * 
 * @param[in] status         A ::anet_accel_status to be converted to string format.
 * @return Upon success, returns @ status as a string format. Otherwise, returns @a nullptr.
 */
ANET_ACCEL_RTAPI const char* anet_accel_get_status_message(anet_accel_status status);

/** @} */ // end of group_defines

/** @defgroup group_device_functions Device functions
 *  @{
 */

/**
 * Returns information on all available devices in the system.
 *
 * @param[in] params                    Scan params, used for future compatibility, only NULL is allowed.
 * @param[out] device_ids               Array of ::anet_accel_device_id_t to be fetched from vdevice.
 * @param[inout] device_ids_length      As input - the size of @a device_ids array. As output - the number of
 *                                      device scanned.
 * @note ethernet devices are not considered "devices in the system", so they are not scanned in this function.
 *       use :anet_accel_scan_ethernet_devices for ethernet devices.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_scan_devices(anet_accel_scan_devices_params_t *params, anet_accel_device_id_t *device_ids,
    size_t *device_ids_length);

/**
 * Creates a device by the given device id.
 *
 * @param[in] device_id      Device id, can represent several device types:
 *                              [-] for pcie devices - pcie bdf (XXXX:XX:XX.X)
 *                              [-] for ethernet devices - ip address (xxx.xxx.xxx.xxx)
 *                           If NULL is given, uses an arbitrary device found on the system.
 * @param[out] device        A pointer to a ::anet_accel_device that receives the allocated PCIe device.
 * @return Upon success, returns Expected of a unique_ptr to Device object.
 *         Otherwise, returns Unexpected of ::anet_accel_status error.
 *
 * @note To release a device, call the ::anet_accel_release_device function with the returned ::anet_accel_device.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_device_by_id(const anet_accel_device_id_t *device_id, anet_accel_device *device);

/**
 * Returns information on all available pcie devices in the system.
 *
 * @param[out] pcie_device_infos         A pointer to a buffer of ::anet_accel_pcie_device_info_t that receives the
 *                                       information.
 * @param[in]  pcie_device_infos_length  The number of ::anet_accel_pcie_device_info_t elements in the buffer pointed to by
 *                                       @a pcie_device_infos.
 * @param[out] number_of_devices         This variable will be filled with the number of devices. If the buffer is
 *                                       insufficient to hold the information a ::ANET_ACCEL_INSUFFICIENT_BUFFER error is
 *                                       returned.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_scan_pcie_devices(
   anet_accel_pcie_device_info_t *pcie_device_infos, size_t pcie_device_infos_length, size_t *number_of_devices);

/**
 * Parse PCIe device BDF string into anet_accel device info structure.
 *
 * @param[in] device_info_str   BDF device info, format \<domain\>.\<bus\>.\<device\>.\<func\>.
 * @param[out] device_info      A pointer to a ::anet_accel_pcie_device_info_t that receives the parsed device info.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 * @note Call ::anet_accel_scan_pcie_devices to get all available anet_accel pcie devices.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_parse_pcie_device_info(const char *device_info_str,
    anet_accel_pcie_device_info_t *device_info);

/**
 * Creates a PCIe device.
 *
 * @param[in] device_info    Information about the device to open. If NULL is given, uses an arbitrary device found on
 *                           the system.
 * @param[out] device        A pointer to a ::anet_accel_device that receives the allocated PCIe device.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 * @note To release a device, call the ::anet_accel_release_device function with the returned ::anet_accel_device.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_pcie_device(anet_accel_pcie_device_info_t *device_info, anet_accel_device *device);

/**
 * Returns information on all available ethernet devices in the system.
 *
 * @param[in]  interface_name            The name of the network interface to scan.
 * @param[out] eth_device_infos          A pointer to a buffer of ::anet_accel_eth_device_info_t that receives the
 *                                       information.
 * @param[in]  eth_device_infos_length   The number of ::anet_accel_eth_device_info_t elements in the buffer pointed to by
 *                                       @a eth_device_infos.
 * @param[out] number_of_devices         This variable will be filled with the number of devices. If the buffer is
 *                                       insufficient to hold the information a ::ANET_ACCEL_INSUFFICIENT_BUFFER error is
 *                                       returned.
 * @param[in]  timeout_ms                The time in milliseconds to scan devices.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_scan_ethernet_devices(const char *interface_name, anet_accel_eth_device_info_t *eth_device_infos,
    size_t eth_device_infos_length, size_t *number_of_devices, uint32_t timeout_ms);

/**
 * Creates an ethernet device.
 *
 * @param[in]  device_info   Information about the device to open.
 * @param[out] device        A pointer to a ::anet_accel_device that receives the allocated ethernet device corresponding to
 *                           the given information.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note To release a device, call the ::anet_accel_release_device function with the returned ::anet_accel_device.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_ethernet_device(anet_accel_eth_device_info_t *device_info, anet_accel_device *device);

/**
 * Release an open device.
 *
 * @param[in] device   A ::anet_accel_device object to be released.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_release_device(anet_accel_device device);

/**
 * Returns the device type of the given device id string.
 *
 * @param[in] device_id       A :anet_accel_device_id_t device id to check.
 * @param[out] device_type    A :anet_accel_device_type_t returned device type.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_device_get_type_by_device_id(const anet_accel_device_id_t *device_id,
    anet_accel_device_type_t *device_type);

/**
 * Sends identify control to a AnetAccel device.
 *
 * @param[in] device              A ::anet_accel_device to be identified.
 * @param[out] device_identity    Information about the device.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_identify(anet_accel_device device, anet_accel_device_identity_t *device_identity);

/**
 * Receive information about the core cpu.
 *
 * @param[in] device              A ::anet_accel_device object.
 * @param[out] core_information   Information about the device.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_core_identify(anet_accel_device device, anet_accel_core_information_t *core_information);

/**
 * Get extended device information from a AnetAccel device.
 *
 * @param[in] device                            A ::anet_accel_device to get extended device info from.
 * @param[out] extended_device_information      Extended information about the device.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_extended_device_information(anet_accel_device device, anet_accel_extended_device_information_t *extended_device_information);

/**
 * Configure fw logger level and interface of sending.
 *
 * @param[in] device          A ::anet_accel_device object.
 * @param[in] level           The minimum logger level.
 * @param[in] interface_mask  Output interfaces (mix of ::anet_accel_fw_logger_interface_t).
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_fw_logger(anet_accel_device device, anet_accel_fw_logger_level_t level,
    uint32_t interface_mask);

/**
 * Change throttling state of temperature protection and overcurrent protection components.
 * In case that change throttling state of temperature protection didn't succeed,
 * the change throttling state of overcurrent protection is executed.
 *
 * @param[in] device            A ::anet_accel_device object.
 * @param[in] should_activate   Should be true to enable or false to disable.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_throttling_state(anet_accel_device device, bool should_activate);

/**
 * Get current throttling state of temperature protection and overcurrent protection components.
 * If any throttling is enabled, the function return true.
 *
 * @param[in] device            A ::anet_accel_device object.
 * @param[out] is_active        A pointer to the temperature protection or overcurrent protection components throttling state: true if active, false otherwise.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_throttling_state(anet_accel_device device, bool *is_active);

/**
 * Enable firmware watchdog.
 *
 * @param[in] device            A ::anet_accel_device object.
 * @param[in] cpu_id            A @a anet_accel_cpu_id_t indicating which CPU WD to enable.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 * @note Advanced API. Please use with care.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_wd_enable(anet_accel_device device, anet_accel_cpu_id_t cpu_id);

/**
 * Disable firmware watchdog.
 *
 * @param[in] device            A ::anet_accel_device object.
 * @param[in] cpu_id            A @a anet_accel_cpu_id_t indicating which CPU WD to disable.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 * @note Advanced API. Please use with care.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_wd_disable(anet_accel_device device, anet_accel_cpu_id_t cpu_id);

/**
 * Configure firmware watchdog.
 *
 * @param[in] device            A ::anet_accel_device object.
 * @param[in] cpu_id            A @a anet_accel_cpu_id_t indicating which CPU WD to configure.
 * @param[in] wd_cycles         Number of cycles until watchdog is triggered.
 * @param[in] wd_mode           A @a anet_accel_watchdog_mode_t indicating which WD mode to configure.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 * @note Advanced API. Please use with care.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_wd_config(anet_accel_device device, anet_accel_cpu_id_t cpu_id, uint32_t wd_cycles, anet_accel_watchdog_mode_t wd_mode);

/**
 * Read the FW previous system state.
 *
 * @param[in] device                  A ::anet_accel_device object.
 * @param[in] cpu_id                  A @a anet_accel_cpu_id_t indicating which CPU to state to read.
 * @param[out] previous_system_state  A @a uint32_t to be filled with the previous system state.
 *                                    0 indicating external reset, 1 indicating WD HW reset,
 *                                    2 indicating WD SW reset, 3 indicating SW control reset.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 * @note Advanced API. Please use with care.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_previous_system_state(anet_accel_device device, anet_accel_cpu_id_t cpu_id, uint32_t *previous_system_state);

/**
 * Enable/Disable Pause frames.
 *
 * @param[in] device                  A ::anet_accel_device object.
 * @param[in] rx_pause_frames_enable  Indicating whether to enable or disable pause frames.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_pause_frames(anet_accel_device device, bool rx_pause_frames_enable);

/**
 * Get device id which is the identification string of the device. BDF for PCIe devices, 
 * IP address for Ethernet devices, "Core" for core devices.
 *
 * @param[in]  device           A ::anet_accel_device object.
 * @param[out] id               The returned device id.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_device_id(anet_accel_device device, anet_accel_device_id_t *id);

/**
 * Get temperature information on the device
 *
 * @param[in] device          A ::anet_accel_device object.
 * @param[out] temp_info      A @a anet_accel_chip_temperature_info_t to be filled.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note Temperature in Celsius of the 2 internal temperature sensors (TS).
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_chip_temperature(anet_accel_device device, anet_accel_chip_temperature_info_t *temp_info);

/**
 * Reset device
 * 
 * @param[in] device    A ::anet_accel_device object.
 * @param[in] mode      The mode of the reset.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_reset_device(anet_accel_device device, anet_accel_reset_device_mode_t mode);

/**
 * Updates firmware to device flash.
 * 
 * @param[in]  device                 A ::anet_accel_device object.
 * @param[in]  firmware_buffer        A pointer to a buffer that contains the firmware to be updated on the @a device.
 * @param[in]  firmware_buffer_size   The size in bytes of the buffer pointed by @a firmware_buffer.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note Check ::anet_accel_extended_device_information_t.boot_source returned from ::anet_accel_get_extended_device_information
 *       to verify if the fw is booted from flash.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_update_firmware(anet_accel_device device, void *firmware_buffer, uint32_t firmware_buffer_size);

/**
 * Updates second stage to device flash.
 * 
 * @param[in]  device                 A ::anet_accel_device object.
 * @param[in]  second_stage_buffer        A pointer to a buffer that contains the second_stage to be updated on the @a device.
 * @param[in]  second_stage_buffer_size   The size in bytes of the buffer pointed by @a second_stage_buffer.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note Check ::anet_accel_extended_device_information_t.boot_source returned from ::anet_accel_get_extended_device_information
 *       to verify if the fw is booted from flash.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_update_second_stage(anet_accel_device device, void *second_stage_buffer, uint32_t second_stage_buffer_size);

/**
 * Sets a callback to be called when a notification with ID @a notification_id will be received
 *
 * @param[in] device                A ::anet_accel_device to register the callback to.
 * @param[in] callback              The callback function to be called.
 * @param[in] notification_id       The ID of the notification.
 * @param[in] opaque                User specific data.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_notification_callback(anet_accel_device device,
    anet_accel_notification_callback callback,
    anet_accel_notification_id_t notification_id, void *opaque);

/**
 * Removes a previously set callback with ID @a notification_id
 *
 * @param[in] device                A ::anet_accel_device to register the callback to.
 * @param[in] notification_id       The ID of the notification to remove.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_remove_notification_callback(anet_accel_device device,
    anet_accel_notification_id_t notification_id);

/**
 * Reset the sensor that is related to the section index config.
 *
 * @param[in] device                A ::anet_accel_device object.
 * @param[in] section_index         Flash section index to load config from. [0-6]
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_reset_sensor(anet_accel_device device, uint8_t section_index);

/**
 * Set the I2C bus to which the sensor of the specified type is connected.
 *
 * @param[in] device                A ::anet_accel_device object.
 * @param[in] sensor_type           The sensor type.
 * @param[in] bus_index             The I2C bus index of the sensor.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_sensor_i2c_bus_index(anet_accel_device device, anet_accel_sensor_types_t sensor_type, uint8_t bus_index);

/**
 * Load the configuration with I2C in the section index.
 *
 * @param[in] device                A ::anet_accel_device object.
 * @param[in] section_index         Flash section index to load config from. [0-6]
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_load_and_start_sensor(anet_accel_device device, uint8_t section_index);

/**
 *  Read data from an I2C slave over a anet_accel device.
 *
 * @param[in] device                A ::anet_accel_device object.
 * @param[in] slave_config          The ::anet_accel_i2c_slave_config_t configuration of the slave.
 * @param[in] register_address      The address of the register from which the data will be read.
 * @param[in] data                  Pointer to a buffer that would store the read data.
 * @param[in] length                The number of bytes to read into the buffer pointed by @a data.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_i2c_read(anet_accel_device device, const anet_accel_i2c_slave_config_t *slave_config, uint32_t register_address, uint8_t *data, uint32_t length);

/**
 *  Write data to an I2C slave over a anet_accel device.
 *
 * @param[in] device                A ::anet_accel_device object.
 * @param[in] slave_config          The ::anet_accel_i2c_slave_config_t configuration of the slave.
 * @param[in] register_address      The address of the register to which the data will be written.
 * @param[in] data                  A pointer to a buffer that contains the data to be written to the slave.
 * @param[in] length                The size of @a data in bytes.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_i2c_write(anet_accel_device device, const anet_accel_i2c_slave_config_t *slave_config, uint32_t register_address, const uint8_t *data, uint32_t length);

/**
 * Dump config of given section index into a csv file.
 *
 * @param[in] device                A ::anet_accel_device object.
 * @param[in] section_index         Flash section index to load config from. [0-7]
 * @param[in] config_file_path      File path to dump section configuration into.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_dump_sensor_config(anet_accel_device device, uint8_t section_index, const char *config_file_path);

/**
 * Store sensor configuration to AnetAccel chip flash memory.
 *
 * @param[in] device                A ::anet_accel_device object.
 * @param[in] section_index         Flash section index to write to. [0-6]
 * @param[in] sensor_type           Sensor type.
 * @param[in] reset_config_size     Size of reset configuration.
 * @param[in] config_height         Configuration resolution height.
 * @param[in] config_width          Configuration resolution width.
 * @param[in] config_fps            Configuration FPS.
 * @param[in] config_file_path      Sensor configuration file path.
 * @param[in] config_name           Sensor configuration name.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_store_sensor_config(anet_accel_device device, uint32_t section_index,
    anet_accel_sensor_types_t sensor_type, uint32_t reset_config_size, uint16_t config_height, uint16_t config_width,
    uint16_t config_fps, const char *config_file_path, const char *config_name);

/**
 * Store sensor ISP configuration to AnetAccel chip flash memory.
 *
 * @param[in] device                            A ::anet_accel_device object.
 * @param[in] reset_config_size                 Size of reset configuration.
 * @param[in] config_height                     Configuration resolution height.
 * @param[in] config_width                      Configuration resolution width.
 * @param[in] config_fps                        Configuration FPS.
 * @param[in] isp_static_config_file_path       ISP static configuration file path.
 * @param[in] isp_runtime_config_file_path      ISP runtime configuration file path.
 * @param[in] config_name                       Sensor configuration name.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_store_isp_config(anet_accel_device device, uint32_t reset_config_size, uint16_t config_height, uint16_t config_width,
    uint16_t config_fps, const char *isp_static_config_file_path, const char *isp_runtime_config_file_path, const char *config_name);

/**
 *  Test chip memories using smart BIST mechanism.
 * 
 * @param[in]     device - A ::anet_accel_device object.
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_test_chip_memories(anet_accel_device device);

/** @} */ // end of group_device_functions

/** @defgroup group_vdevice_functions VDevice functions
 *  @{
 */

/**
 * Init vdevice params with default values.
 *
 * @param[out] params                   A @a anet_accel_vdevice_params_t to be filled.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_init_vdevice_params(anet_accel_vdevice_params_t *params);

/**
 * Creates a vdevice.
 * 
 * @param[in]  params        A @a anet_accel_vdevice_params_t (may be NULL). Can be initialized to default values using ::anet_accel_init_vdevice_params.
 * @param[out] vdevice       A pointer to a ::anet_accel_vdevice that receives the allocated vdevice.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns an ::anet_accel_status error.
 * @note To release a vdevice, call the ::anet_accel_release_vdevice function with the returned ::anet_accel_vdevice.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_vdevice(anet_accel_vdevice_params_t *params, anet_accel_vdevice *vdevice);

/**
 * Configure the vdevice from an hef.
 *
 * @param[in]  vdevice                     A ::anet_accel_vdevice object to be configured.
 * @param[in]  hef                         A ::anet_accel_hef object to configure the @a vdevice by.
 * @param[in]  params                      A @a anet_accel_configure_params_t (may be NULL). Can be initialized to default values using ::anet_accel_init_configure_params_by_vdevice.
 * @param[out] network_groups              Array of network_groups that were loaded from the HEF file.
 * @param[inout] number_of_network_groups  As input - the size of network_groups array. As output - the number of network_groups loaded.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_configure_vdevice(anet_accel_vdevice vdevice, anet_accel_hef hef,
    anet_accel_configure_params_t *params, anet_accel_configured_network_group *network_groups, size_t *number_of_network_groups);

/**
 * Gets the underlying physical devices from a vdevice.
 *
 * @param[in]  vdevice                     A @a anet_accel_vdevice object to fetch physical devices from.
 * @param[out] devices                     Array of ::anet_accel_device to be fetched from vdevice.
 * @param[inout] number_of_devices         As input - the size of @a devices array. As output - the number of physical devices under vdevice.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note The returned physical devices are held in the scope of @a vdevice.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_physical_devices(anet_accel_vdevice vdevice, anet_accel_device *devices,
    size_t *number_of_devices);

/**
 * Gets the physical devices' ids from a vdevice.
 *
 * @param[in]  vdevice                     A @a anet_accel_vdevice object to fetch physical devices from.
 * @param[out] devices_ids                 Array of ::anet_accel_device_id_t to be fetched from vdevice.
 * @param[inout] number_of_devices         As input - the size of @a devices_ids array. As output - the number of
 *                                         physical devices under vdevice.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note The returned physical devices are held in the scope of @a vdevice.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vdevice_get_physical_devices_ids(anet_accel_vdevice vdevice, anet_accel_device_id_t *devices_ids,
    size_t *number_of_devices);

/**
 * Release an open vdevice.
 * 
 * @param[in] vdevice   A :: anet_accel_vdevice object to be released.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_release_vdevice(anet_accel_vdevice vdevice);

/** @} */ // end of group_vdevice_functions

/** @defgroup group_power_measurement_functions Power measurement functions
 *  @{
 */

/**
 * Perform a single power measurement.
 * 
 * @param[in]   device             A ::anet_accel_device object.
 * @param[in]   dvm                Which DVM will be measured. Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) will be different according to the board: <br>
 *                                 - Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) for EVB is an approximation to the total power consumption of the chip in PCIe setups.
 *                                 It sums ::ANET_ACCEL_DVM_OPTIONS_VDD_CORE, ::ANET_ACCEL_DVM_OPTIONS_MIPI_AVDD and ::ANET_ACCEL_DVM_OPTIONS_AVDD_H.
 *                                 Only ::ANET_ACCEL_POWER_MEASUREMENT_TYPES__POWER can be measured with this option.
 *                                 - Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) for platforms supporting current monitoring (such as M.2 and mPCIe): OVERCURRENT_PROTECTION.
 * @param[in]   measurement_type   The type of the measurement. Choosing ::ANET_ACCEL_POWER_MEASUREMENT_TYPES__AUTO
 *                                 will select the default value according to the supported features.
 * @param[out]  measurement        The measured value. Measured units are determined due to
 *                                 ::anet_accel_power_measurement_types_t.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_power_measurement(anet_accel_device device, anet_accel_dvm_options_t dvm,
    anet_accel_power_measurement_types_t measurement_type, float32_t *measurement);

/**
 * Start performing a long power measurement.
 * 
 * @param[in]   device               A ::anet_accel_device object.
 * @param[in]   averaging_factor     Number of samples per time period, sensor configuration value.
 * @param[in]   sampling_period      Related conversion time, sensor configuration value.
 *                                   The sensor samples the power every sampling_period {us} and averages every
 *                                   averaging_factor samples. The sensor provides a new value every: (2 * sampling_period * averaging_factor) {ms}.
 *                                   The firmware wakes up every interval_milliseconds {ms} and checks the sensor.
 *                                   If there is a new value to read from the sensor, the firmware reads it.
 *                                   Note that the average calculated by the firmware is 'average of averages',
 *                                   because it averages values that have already been averaged by the sensor.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_start_power_measurement(anet_accel_device device,
    anet_accel_averaging_factor_t averaging_factor, anet_accel_sampling_period_t sampling_period);

/**
 * Set parameters for long power measurement.
 * 
 * @param[in]   device             A ::anet_accel_device object.
 * @param[in]   buffer_index       A ::anet_accel_measurement_buffer_index_t represents the buffer on the firmware the data would be saved at.
 *                                 Should match the one passed to ::anet_accel_get_power_measurement.
 * @param[in]   dvm                Which DVM will be measured. Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) will be different according to the board: <br>
 *                                 - Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) for EVB is an approximation to the total power consumption of the chip in PCIe setups.
 *                                 It sums ::ANET_ACCEL_DVM_OPTIONS_VDD_CORE, ::ANET_ACCEL_DVM_OPTIONS_MIPI_AVDD and ::ANET_ACCEL_DVM_OPTIONS_AVDD_H.
 *                                 Only ::ANET_ACCEL_POWER_MEASUREMENT_TYPES__POWER can be measured with this option.
 *                                 - Default (::ANET_ACCEL_DVM_OPTIONS_AUTO) for platforms supporting current monitoring (such as M.2 and mPCIe): OVERCURRENT_PROTECTION.
 * @param[in]   measurement_type   The type of the measurement. Choosing ::ANET_ACCEL_POWER_MEASUREMENT_TYPES__AUTO
 *                                 will select the default value according to the supported features.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_power_measurement(anet_accel_device device, anet_accel_measurement_buffer_index_t buffer_index,
    anet_accel_dvm_options_t dvm, anet_accel_power_measurement_types_t measurement_type);

/**
 * Read measured power from a long power measurement
 * 
 * @param[in]   device                A ::anet_accel_device object.
 * @param[in]   buffer_index          A ::anet_accel_measurement_buffer_index_t represents the buffer on the firmware the data would be saved at.
 *                                    Should match the one passed to ::anet_accel_set_power_measurement.
 * @param[in]   should_clear          Flag indicating if the results saved at the firmware will be deleted after reading.
 * @param[out]  measurement_data      The measurement data, ::anet_accel_power_measurement_data_t. Measured units are
 *                                    determined due to ::anet_accel_power_measurement_types_t passed to ::anet_accel_set_power_measurement
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_power_measurement(anet_accel_device device, anet_accel_measurement_buffer_index_t buffer_index, bool should_clear,
     anet_accel_power_measurement_data_t *measurement_data);

/**
 * Stop performing a long power measurement.
 * 
 * @param[in]   device             A ::anet_accel_device object.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_stop_power_measurement(anet_accel_device device);

/** @} */ // end of group_power_measurement_functions

/** @defgroup group_hef_functions HEF parsing functions
 *  @{
 */

/**
 * Creates an HEF from file.
 *
 * @param[out] hef             A pointer to a @a anet_accel_hef that receives the allocated HEF.
 * @param[in]  file_name       The name of the hef file.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note To release an HEF, call the ::anet_accel_release_hef function with the returned @a hef.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_hef_file(anet_accel_hef *hef, const char *file_name);

/**
 * Creates an HEF from buffer.
 *
 * @param[out] hef             A pointer to a @a anet_accel_hef that receives the allocated HEF.
 * @param[in]  buffer          A pointer to a buffer that contains the HEF content.
 * @param[in]  size            The size in bytes of the HEF content pointed by @a buffer.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note To release an HEF, call the ::anet_accel_release_hef function with the returned @a hef.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_hef_buffer(anet_accel_hef *hef, const void *buffer, size_t size);

/**
 * Release an open HEF.
 *
 * @param[in] hef   A ::anet_accel_hef object to be released.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_release_hef(anet_accel_hef hef);

/**
 * Gets all stream infos.
 *
 * @param[in] hef                     A ::anet_accel_hef object that contains the information.
 * @param[in] name                    The name of the network or network_group which contains the stream_infos.
 *                                    In case network group name is given, the function returns all stream infos 
 *                                    of all the networks of the given network group.
 *                                    In case network name is given (provided by @a anet_accel_hef_get_network_infos), 
 *                                    the function returns all stream infos of the given network.
 *                                    If NULL is passed, the function returns all the stream infos of 
 *                                    all the networks of the first network group.
 * @param[out] stream_infos           A pointer to a buffer of ::anet_accel_stream_info_t that receives the informations.
 * @param[in] stream_infos_length     The number of ::anet_accel_stream_info_t elements in the buffer pointed by
 *                                    @a stream_infos
 * @param[out] number_of_streams      This variable will be filled with the number of stream_infos if the function returns with
 *                                    ANET_ACCEL_SUCCESS or ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, if the buffer is
 *                                    insufficient to hold the information a ::ANET_ACCEL_INSUFFICIENT_BUFFER would be
 *                                    returned. In any other case, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_get_all_stream_infos(anet_accel_hef hef, const char *name,
    anet_accel_stream_info_t *stream_infos, size_t stream_infos_length, size_t *number_of_streams);

/**
 * Gets stream info by name.
 *
 * @param[in]  hef                 A ::anet_accel_hef object that contains the information.
 * @param[in]  network_group_name  The name of the network_group which contains the stream_infos. If NULL is passed,
 *                                 the first network_group in the HEF will be addressed.
 * @param[in]  stream_name         The name of the stream as presented in the hef.
 * @param[in]  stream_direction    Indicates the stream direction.
 * @param[out] stream_info         A pointer to a ::anet_accel_stream_info_t that receives the stream information.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_get_stream_info_by_name(anet_accel_hef hef, const char *network_group_name,
    const char *stream_name, anet_accel_stream_direction_t stream_direction, anet_accel_stream_info_t *stream_info);

/**
 * Gets all virtual stream infos.
 *
 * @param[in] hef                        A ::anet_accel_hef object that contains the information.
 * @param[in] name                       The name of the network or network_group which contains the virtual stream infos.
 *                                       In case network group name is given, the function returns all virtual stream infos 
 *                                       of all the networks of the given network group.
 *                                       In case network name is given (provided by @a anet_accel_hef_get_network_infos), 
 *                                       the function returns all stream infos of the given network.
 *                                       If NULL is passed, the function returns all the stream infos of 
 *                                       all the networks of the first network group.
 * @param[out] vstream_infos             A pointer to a buffer of ::anet_accel_stream_info_t that receives the informations.
 * @param[inout] vstream_infos_count     As input - the maximum amount of entries in @a vstream_infos array.
 *                                       As output - the actual amount of entries written if the function returns with ::ANET_ACCEL_SUCCESS
 *                                       or the amount of entries needed if the function returns ::ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_get_all_vstream_infos(anet_accel_hef hef, const char *name,
    anet_accel_vstream_info_t *vstream_infos, size_t *vstream_infos_count);

/**
 * Gets vstream name from original layer name.
 *
 * @param[in]  hef                 A @a anet_accel_hef object that contains the information.
 * @param[in]  network_group_name  The name of the network_group which contains the stream_infos. If NULL is passed,
 *                                 the first network_group in the HEF will be addressed.
 * @param[in]  original_name       The original layer name as presented in the hef.
 * @param[out] vstream_name        The name of the vstream for the provided original name, ends with NULL terminator.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_get_vstream_name_from_original_name(anet_accel_hef hef, const char *network_group_name,
    const char *original_name, anet_accel_layer_name_t *vstream_name);

/**
 * Gets all original layer names from vstream name.
 *
 * @param[in]  hef                      A @a anet_accel_hef object that contains the information.
 * @param[in]  network_group_name       The name of the network_group which contains the stream_infos. If NULL is passed,
 *                                      the first network_group in the HEF will be addressed.
 * @param[in]  vstream_name             The name of the stream as presented in the hef.
 * @param[out] original_names           Array of ::anet_accel_layer_name_t, all original names linked to the provided stream
 *                                      (each name ends with NULL terminator).
 * @param[inout] original_names_length  As input - the size of original_names array. As output - the number of original_layers names.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_get_original_names_from_vstream_name(anet_accel_hef hef, const char *network_group_name,
    const char *vstream_name, anet_accel_layer_name_t *original_names, size_t *original_names_length);

/**
 * Gets all vstream names from stream name.
 *
 * @param[in]  hef                      A @a anet_accel_hef object that contains the information.
 * @param[in]  network_group_name       The name of the network_group which contains the stream_infos. If NULL is passed,
 *                                      the first network_group in the HEF will be addressed.
 * @param[in]  stream_name              The name of the stream as presented in the hef.
 * @param[out] vstream_names            Array of ::anet_accel_layer_name_t, all vstream names linked to the provided stream
 *                                      (each name ends with NULL terminator).
 * @param[inout] vstream_names_length   As input - the size of vstream_names array. As output - the number of vstream names.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_get_vstream_names_from_stream_name(anet_accel_hef hef, const char *network_group_name,
    const char *stream_name, anet_accel_layer_name_t *vstream_names, size_t *vstream_names_length);

/**
 * Gets all stream names from vstream name.
 *
 * @param[in]  hef                      A @a anet_accel_hef object that contains the information.
 * @param[in]  network_group_name       The name of the network_group which contains the stream_infos. If NULL is passed,
 *                                      the first network_group in the HEF will be addressed.
 * @param[in]  vstream_name             The name of the vstream as presented in the hef.
 * @param[out] stream_names             Array of ::anet_accel_layer_name_t, all stream names linked to the provided vstream
 *                                      (each name ends with NULL terminator).
 * @param[inout] stream_names_length    As input - the size of stream_names array. As output - the number of stream names.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_get_stream_names_from_vstream_name(anet_accel_hef hef, const char *network_group_name,
    const char *vstream_name, anet_accel_layer_name_t *stream_names, size_t *stream_names_length);

 /**
 * Gets sorted output names from network group name.
 *
 * @param[in]  hef                          A @a anet_accel_hef object that contains the information.
 * @param[in]  network_group_name           The name of the network_group. If NULL is passed, the first network_group
 *                                          in the HEF will be addressed.
 * @param[out] sorted_output_names          List of sorted outputs names.
 * @param[inout] sorted_output_names_count  As input - the expected size of sorted_output_names list. As output - the number of sorted_output_names.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_get_sorted_output_names(anet_accel_hef hef, const char *network_group_name,
    anet_accel_layer_name_t *sorted_output_names, size_t *sorted_output_names_count);

 /**
 * Gets bottleneck fps from network group name.
 *
 * @param[in]  hef                  A @a anet_accel_hef object that contains the information.
 * @param[in]  network_group_name   The name of the network_group. If NULL is passed, the first network_group
 *                                  in the HEF will be addressed.
 * @param[out] bottleneck_fps       Bottleneck FPS. Note: This is not relevant in the case of multi context. 
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_get_bottleneck_fps(anet_accel_hef hef, const char *network_group_name,
    float64_t *bottleneck_fps);

/**
 * Calculate the inputs bandwidths supported by the network described by @a hef. Rate limiting
 * of this manner is to be used for ethernet ::anet_accel_input_stream.
 *
 * @param[in]     hef                  A ::anet_accel_hef object that contains the stream's information.
 * @param[in]     network_group_name   The name of the network_group which contains the stream_infos. If NULL is passed,
 *                                     the first network_group in the HEF will be addressed.
 * @param[in]     fps                  The desired fps.
 * @param[out]    rates                A pointer to an array of ::anet_accel_rate_limit_t that receives the rates.
 * @param[inout]  rates_length         As input - the length of @a rates array. As output - the number of H2D streams.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note There are two options to limit the rate of an ethernet input stream to the desired bandwidth:
 *       - Set ::anet_accel_eth_input_stream_params_t.rate_limit_bytes_per_sec inside ::anet_accel_configure_params_t
 *         before passing it to ::anet_accel_configure_device.
 *       - On Unix platforms:
 *         - You may use the command line tool `anet_accel_rtcli udp-rate-limiter` instead of using this API
 * @note The resulting rates calculated assures that @a ANET_ACCEL_DEFAULT_MAX_ETHERNET_BANDWIDTH_BYTES_PER_SEC
 * will not be exceeded. The actual fps must be lower than given, and appropriate log will be printed.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_calculate_eth_input_rate_limits(anet_accel_hef hef, const char *network_group_name,
    uint32_t fps, anet_accel_rate_limit_t *rates, size_t *rates_length);

/** @} */ // end of group_hef_functions

/** @defgroup group_network_group_functions Network group configuration/activation functions
 *  @{
 */

/**
 * Init configure params with default values for a given hef.
 *
 * @param[in]  hef                      A  ::anet_accel_hef object to configure the @a device by.
 * @param[in]  stream_interface         A @a anet_accel_stream_interface_t indicating which @a anet_accel_stream_parameters_t to create.
 * @param[out] params                   A @a anet_accel_configure_params_t to be filled.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_init_configure_params(anet_accel_hef hef, anet_accel_stream_interface_t stream_interface,
    anet_accel_configure_params_t *params);

/**
 * Init configure params with default values for a given hef by virtual device.
 *
 * @param[in]  hef                      A  ::anet_accel_hef object to configure the @a device by.
 * @param[in]  vdevice                  A @a anet_accel_vdevice for which we init the params for.
 * @param[out] params                   A @a anet_accel_configure_params_t to be filled.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_init_configure_params_by_vdevice(anet_accel_hef hef, anet_accel_vdevice vdevice,
    anet_accel_configure_params_t *params);

/**
 * Init configure params with default values for a given hef by device.
 *
 * @param[in]  hef                      A  ::anet_accel_hef object to configure the @a device by.
 * @param[in]  device                   A @a anet_accel_device for which we init the params for.
 * @param[out] params                   A @a anet_accel_configure_params_t to be filled.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_init_configure_params_by_device(anet_accel_hef hef, anet_accel_device device,
    anet_accel_configure_params_t *params);

/**
 * Init configure params with default values for a given hef, where all input_streams_params are init to be MIPI type.
 *
 * @param[in]  hef                      A  ::anet_accel_hef object to configure the @a device by.
 * @param[in]  output_interface         A @a anet_accel_stream_interface_t indicating which @a anet_accel_stream_parameters_t to
 *                                      create for the output streams.
 * @param[in]  mipi_params              A ::anet_accel_mipi_input_stream_params_t object which contains the MIPI params for
 *                                      the input streams.
 * @param[out] params                   A @a anet_accel_configure_params_t to be filled.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_init_configure_params_mipi_input(anet_accel_hef hef, anet_accel_stream_interface_t output_interface,
    anet_accel_mipi_input_stream_params_t *mipi_params, anet_accel_configure_params_t *params);

/**
 * Init configure params with default values for a given hef.
 *
 * @param[in]  hef                      A  ::anet_accel_hef object to configure the @a device by.
 * @param[in]  stream_interface         A @a anet_accel_stream_interface_t indicating which @a anet_accel_stream_parameters_t to create.
 * @param[in]  network_group_name       The name of the network_group to make configure params for. If NULL is passed,
 *                                      the first network_group in the HEF will be addressed.
 * @param[out] params                   A @a anet_accel_configure_params_t to be filled.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_init_configure_network_group_params(anet_accel_hef hef, anet_accel_stream_interface_t stream_interface,
    const char *network_group_name, anet_accel_configure_network_group_params_t *params);

/**
 * Init configure params with default values for a given hef, where all input_streams_params are init to be MIPI type.
 *
 * @param[in]  hef                      A  ::anet_accel_hef object to configure the @a device by.
 * @param[in]  output_interface         A @a anet_accel_stream_interface_t indicating which @a anet_accel_stream_parameters_t to
 *                                      create for the output streams.
 * @param[in]  mipi_params              A ::anet_accel_mipi_input_stream_params_t object which contains the MIPI params for
 *                                      the input streams.
 * @param[in]  network_group_name       The name of the network_group to make configure params for. If NULL is passed,
 *                                      the first network_group in the HEF will be addressed.
 * @param[out] params                   A @a anet_accel_configure_params_t to be filled.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_init_configure_network_group_params_mipi_input(anet_accel_hef hef, anet_accel_stream_interface_t output_interface,
    anet_accel_mipi_input_stream_params_t *mipi_params, const char *network_group_name, anet_accel_configure_network_group_params_t *params);

/**
 * Configure the device from an hef.
 *
 * @param[in]  device                      A ::anet_accel_device object to be configured.
 * @param[in]  hef                         A ::anet_accel_hef object to configure the @a device by.
 * @param[in]  params                      A @a anet_accel_configure_params_t (may be NULL). Can be initialized to default values using ::anet_accel_init_configure_params_by_device.
 * @param[out] network_groups              Array of network_groups that were loaded from the HEF file.
 * @param[inout] number_of_network_groups  As input - the size of network_groups array. As output - the number of network_groups loaded.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_configure_device(anet_accel_device device, anet_accel_hef hef,
    anet_accel_configure_params_t *params, anet_accel_configured_network_group *network_groups, size_t *number_of_network_groups);

/**
 * Block until network_group is activated, or until timeout_ms is passed.
 *
 * @param[in] network_group              A ::anet_accel_configured_network_group to wait for activation.
 * @param[in] timeout_ms                 The timeout in milliseconds. If @a timeout_ms is zero, the function returns immediately.
 *                                       If @a timeout_ms is @a ANET_ACCEL_INFINITE, the function returns only when the event is
 *                                       signaled.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_wait_for_network_group_activation(anet_accel_configured_network_group network_group,
    uint32_t timeout_ms);


/**
 * Get network group infos from an hef.
 *
 * @param[in]    hef                       A ::anet_accel_hef object.
 * @param[out]   infos                     Array of @a anet_accel_network_group_info_t to be filled.
 * @param[inout] number_of_infos           As input - the size of infos array. As output - the number of infos loaded.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_network_groups_infos(anet_accel_hef hef, anet_accel_network_group_info_t *infos,
    size_t *number_of_infos);

/**
 * Gets all stream infos from a configured network group
 *
 * @param[in]  network_group          A ::anet_accel_configured_network_group object.
 * @param[out] stream_infos           A pointer to a buffer of ::anet_accel_stream_info_t that receives the informations.
 * @param[in]  stream_infos_length    The number of ::anet_accel_stream_info_t elements in the buffer pointed by
 *                                    @a stream_infos
 * @param[out] number_of_streams      This variable will be filled with the number of stream_infos if the function returns with
 *                                    ANET_ACCEL_SUCCESS or ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, if the buffer is
 *                                    insufficient to hold the information a ::ANET_ACCEL_INSUFFICIENT_BUFFER would be
 *                                    returned. In any other case, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_network_group_get_all_stream_infos(anet_accel_configured_network_group network_group,
    anet_accel_stream_info_t *stream_infos, size_t stream_infos_length, size_t *number_of_streams);

/**
 * Gets all input stream infos from a configured network group
 *
 * @param[in]  network_group          A ::anet_accel_configured_network_group object.
 * @param[out] stream_infos           A pointer to a buffer of ::anet_accel_stream_info_t that receives the informations.
 * @param[in]  stream_infos_length    The number of ::anet_accel_stream_info_t elements in the buffer pointed by
 *                                    @a stream_infos
 * @param[out] number_of_streams      This variable will be filled with the number of stream_infos if the function returns with
 *                                    ANET_ACCEL_SUCCESS or ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, if the buffer is
 *                                    insufficient to hold the information a ::ANET_ACCEL_INSUFFICIENT_BUFFER would be
 *                                    returned. In any other case, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_network_group_get_input_stream_infos(anet_accel_configured_network_group network_group,
    anet_accel_stream_info_t *stream_infos, size_t stream_infos_length, size_t *number_of_streams);

/**
 * Gets all output stream infos from a configured network group
 *
 * @param[in]  network_group          A ::anet_accel_configured_network_group object.
 * @param[out] stream_infos           A pointer to a buffer of ::anet_accel_stream_info_t that receives the informations.
 * @param[in]  stream_infos_length    The number of ::anet_accel_stream_info_t elements in the buffer pointed by
 *                                    @a stream_infos
 * @param[out] number_of_streams      This variable will be filled with the number of stream_infos if the function returns with
 *                                    ANET_ACCEL_SUCCESS or ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, if the buffer is
 *                                    insufficient to hold the information a ::ANET_ACCEL_INSUFFICIENT_BUFFER would be
 *                                    returned. In any other case, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_network_group_get_output_stream_infos(anet_accel_configured_network_group network_group,
    anet_accel_stream_info_t *stream_infos, size_t stream_infos_length, size_t *number_of_streams);

/**
 * Shutdown a given network group. Makes sure all ongoing async operations are canceled. All async callbacks
 * of transfers that have not been completed will be called with status ::ANET_ACCEL_STREAM_ABORT.
 * Any resources attached to the network group may be released after function returns.
 *
 * @param[in]  network_group                NetworkGroup to be shutdown.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 *
 * @note Calling this function is optional, and it is used to shutdown network group while there is still ongoing
 *       inference.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_shutdown_network_group(anet_accel_configured_network_group network_group);

/**
 * Activates anet_accel_device inner-resources for inference.
 *
 * @param[in]  network_group                NetworkGroup to be activated.
 * @param[in]  activation_params            Optional parameters for the activation (may be NULL).
 * @param[out] activated_network_group_out  Handle for the activated network_group.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_activate_network_group(anet_accel_configured_network_group network_group,
    anet_accel_activate_network_group_params_t *activation_params,
    anet_accel_activated_network_group *activated_network_group_out);

/**
 * De-activates anet_accel_device inner-resources for inference.
 *
 * @param[in]  activated_network_group        NetworkGroup to deactivate.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_deactivate_network_group(anet_accel_activated_network_group activated_network_group);

/**
 * Return input stream from configured network_group by stream name.
 *
 * @param[in]  configured_network_group      NetworkGroup to get stream from.
 * @param[in]  stream_name                  The name of the input stream to retrieve.
 * @param[out] stream                       The returned input stream.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_input_stream(
    anet_accel_configured_network_group configured_network_group, const char *stream_name, anet_accel_input_stream *stream);

/**
 * Return output stream from configured network_group by stream name.
 *
 * @param[in]  configured_network_group      NetworkGroup to get stream from.
 * @param[in]  stream_name                  The name of the output stream to retrieve.
 * @param[out] stream                       The returned output stream.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_output_stream(
    anet_accel_configured_network_group configured_network_group, const char *stream_name, anet_accel_output_stream *stream);

/**
 * Returns the network latency (only available if latency measurement was enabled).
 *
 * @param[in]  configured_network_group     NetworkGroup to get the latency measurement from.
 * @param[in]  network_name                 Network name of the requested latency measurement.
 *                                          If NULL is passed, all the networks in the network group will be addressed,
 *                                          and the resulted measurement is avarage latency of all networks.
 * @param[out] result                       Output latency result.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_latency_measurement(anet_accel_configured_network_group configured_network_group,
    const char *network_name, anet_accel_latency_measurement_result_t *result);

/**
 * Sets the maximum time period that may pass before receiving run time from the scheduler.
 * This will occur providing at least one send request has been sent, there is no minimum requirement for send
 *  requests, (e.g. threshold - see set_scheduler_threshold()).
 *
 * @param[in]  configured_network_group     NetworkGroup for which to set the scheduler timeout.
 * @param[in]  timeout_ms                   Timeout in milliseconds.
 * @param[in]  network_name                 Network name for which to set the timeout.
 *                                          If NULL is passed, the timeout will be set for all the networks in the network group.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note The new time period will be measured after the previous time the scheduler allocated run time to this network group.
 * @note Using this function is only allowed when scheduling_algorithm is not ::ANET_ACCEL_SCHEDULING_ALGORITHM_NONE.
 * @note The default timeout is 0ms.
 * @note Currently, setting the timeout for a specific network is not supported.
 * @note The timeout may be ignored to prevent the device from becoming idle.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_scheduler_timeout(anet_accel_configured_network_group configured_network_group,
    uint32_t timeout_ms, const char *network_name);

/**
 * Sets the minimum number of send requests required before the network is considered ready to get run time from the scheduler.
 * If at least one send request has been sent, but the threshold is not reached within a set time period (e.g. timeout - see anet_accel_set_scheduler_timeout()),
 *  the scheduler will consider the network ready regardless.
 *
 * @param[in]  configured_network_group     NetworkGroup for which to set the scheduler threshold.
 * @param[in]  threshold                    Threshold in number of frames.
 * @param[in]  network_name                 Network name for which to set the threshold.
 *                                          If NULL is passed, the threshold will be set for all the networks in the network group.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note Using this function is only allowed when scheduling_algorithm is not ::ANET_ACCEL_SCHEDULING_ALGORITHM_NONE.
 * @note The default threshold is 0, which means AnetAccelRT will apply an automatic heuristic to choose the threshold.
 * @note Currently, setting the threshold for a specific network is not supported.
 * @note The threshold may be ignored to prevent the device from becoming idle.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_scheduler_threshold(anet_accel_configured_network_group configured_network_group,
    uint32_t threshold, const char *network_name);

/**
 * Sets the priority of the network.
 * When the network group scheduler will choose the next network, networks with higher priority will be prioritized in the selection.
 * bigger number represent higher priority.
 *
 * @param[in]  configured_network_group     NetworkGroup for which to set the scheduler priority.
 * @param[in]  priority                     Priority as a number between ANET_ACCEL_SCHEDULER_PRIORITY_MIN - ANET_ACCEL_SCHEDULER_PRIORITY_MAX.
 * @param[in]  network_name                 Network name for which to set the priority.
 *                                          If NULL is passed, the priority will be set for all the networks in the network group.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note Using this function is only allowed when scheduling_algorithm is not ::ANET_ACCEL_SCHEDULING_ALGORITHM_NONE.
 * @note The default priority is ANET_ACCEL_SCHEDULER_PRIORITY_NORMAL.
 * @note Currently, setting the priority for a specific network is not supported.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_scheduler_priority(anet_accel_configured_network_group configured_network_group,
    uint8_t priority, const char *network_name);

/** @} */ // end of group_network_group_functions

/** @defgroup group_buffer_functions Buffer functions
 *  @{
 */
// ************************************* NOTE - START ************************************* //
// Dma buffer allocation isn't currently supported and is for internal use only             //
// **************************************************************************************** //
// Free returned buffer via anet_accel_free_buffer
ANET_ACCEL_RTAPI anet_accel_status anet_accel_allocate_buffer(size_t size, const anet_accel_buffer_parameters_t *allocation_params, void **buffer_out);
ANET_ACCEL_RTAPI anet_accel_status anet_accel_free_buffer(void *buffer);
// ************************************** NOTE - END ************************************** //
// Dma buffer allocation isn't currently supported and is for internal use only             //
// **************************************************************************************** //

/**
 * Maps the buffer pointed to by @a address for DMA transfers to/from the given @a device, in the specified
 * @a data_direction.
 * DMA mapping of buffers in advance may improve the performance of async API. This improvement will become
 * apparent when the buffer is reused multiple times across different async operations.
 * For low level API (aka ::anet_accel_input_stream or ::anet_accel_output_stream), buffers passed to
 * ::anet_accel_stream_write_raw_buffer_async and ::anet_accel_stream_read_raw_buffer_async can be mapped.
 *
 * @param[in] device        A ::anet_accel_device object.
 * @param[in] address       The address of the buffer to be mapped
 * @param[in] size          The buffer's size in bytes
 * @param[in] direction     The direction of the mapping. For input streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_H2D`
 *                          and for output streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_D2H`.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 *
 * @note The DMA mapping will be released upon calling ::anet_accel_device_dma_unmap_buffer with @a address, @a size and
 *       @a data_direction, or when the @a device object is destroyed.
 * @note The buffer pointed to by @a address cannot be released until it is unmapped (via
 *       ::anet_accel_device_dma_unmap_buffer or ::anet_accel_release_device).
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_device_dma_map_buffer(anet_accel_device device, void *address, size_t size,
    anet_accel_dma_buffer_direction_t direction);

/**
 * Un-maps a buffer buffer pointed to by @a address for DMA transfers to/from the given @a device, in the direction
 * @a direction.
 *
 * @param[in] device        A ::anet_accel_device object.
 * @param[in] address       The address of the buffer to be un-mapped.
 * @param[in] size          The buffer's size in bytes.
 * @param[in] direction     The direction of the mapping.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_device_dma_unmap_buffer(anet_accel_device device, void *address, size_t size,
    anet_accel_dma_buffer_direction_t direction);

/**
 * Maps the buffer pointed to by @a address for DMA transfers to/from the given @a vdevice, in the specified
 * @a data_direction.
 * DMA mapping of buffers in advance may improve the performance of async API. This improvement will become
 * apparent when the buffer is reused multiple times across different async operations.
 * For low level API (aka ::anet_accel_input_stream or ::anet_accel_output_stream), buffers passed to
 * ::anet_accel_stream_write_raw_buffer_async and ::anet_accel_stream_read_raw_buffer_async can be mapped.
 *
 * @param[in] vdevice       A ::anet_accel_vdevice object.
 * @param[in] address       The address of the buffer to be mapped
 * @param[in] size          The buffer's size in bytes
 * @param[in] direction     The direction of the mapping. For input streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_H2D`
 *                          and for output streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_D2H`.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 *
 * @note The DMA mapping will be released upon calling ::anet_accel_vdevice_dma_unmap_buffer with @a address, @a size and
 *       @a data_direction, or when the @a vdevice object is destroyed.
 * @note The buffer pointed to by @a address cannot be released until it is unmapped (via
 *       ::anet_accel_vdevice_dma_unmap_buffer or ::anet_accel_release_vdevice).
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vdevice_dma_map_buffer(anet_accel_vdevice vdevice, void *address, size_t size,
    anet_accel_dma_buffer_direction_t direction);

/**
 * Un-maps a buffer buffer pointed to by @a address for DMA transfers to/from the given @a vdevice, in the direction
 * @a direction.
 *
 * @param[in] vdevice       A ::anet_accel_vdevice object.
 * @param[in] address       The address of the buffer to be un-mapped.
 * @param[in] size          The buffer's size in bytes.
 * @param[in] direction     The direction of the mapping.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vdevice_dma_unmap_buffer(anet_accel_vdevice vdevice, void *address, size_t size,
    anet_accel_dma_buffer_direction_t direction);

/**
 * Maps the dmabuf represented by file descriptor @a dmabuf_fd for DMA transfers to/from the given @a device, in the specified
 * @a data_direction.
 * DMA mapping of buffers in advance may improve the performance of async API. This improvement will become
 * apparent when the buffer is reused multiple times across different async operations.
 * For low level API (aka ::anet_accel_input_stream or ::anet_accel_output_stream), buffers passed to
 * ::anet_accel_stream_write_raw_buffer_async and ::anet_accel_stream_read_raw_buffer_async can be mapped.
 *
 * @param[in] device        A ::anet_accel_device object.
 * @param[in] dmabuf_fd     The file decsriptor of the dmabuf to be mapped
 * @param[in] size          The buffer's size in bytes
 * @param[in] direction     The direction of the mapping. For input streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_H2D`
 *                          and for output streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_D2H`.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 *
 * @note The DMA mapping will be released upon calling ::anet_accel_device_dma_unmap_dmabuf with @a dmabuf_fd, @a size and
 *       @a data_direction, or when the @a device object is destroyed.
 * @note The dmabuf pointed to by @a dmabuf_fd cannot be released until it is unmapped (via
 *       ::anet_accel_device_dma_map_dmabuf or ::anet_accel_release_device).
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_device_dma_map_dmabuf(anet_accel_device device, int dmabuf_fd, size_t size,
    anet_accel_dma_buffer_direction_t direction);

/**
 * Un-maps a dmabuf represented by file descriptor @a dmabuf_fd for DMA transfers to/from the given @a device, in the direction
 * @a direction.
 *
 * @param[in] device        A ::anet_accel_device object.
 * @param[in] dmabuf_fd     The file descriptor of the dmabuf to be un-mapped.
 * @param[in] size          The buffer's size in bytes.
 * @param[in] direction     The direction of the mapping.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_device_dma_unmap_dmabuf(anet_accel_device device, int dmabuf_fd, size_t size,
    anet_accel_dma_buffer_direction_t direction);

/**
 * Maps the dmabuf represented by the file descriptor @a dmabuf_fd for DMA transfers to/from the given @a vdevice, in the specified
 * @a data_direction.
 * DMA mapping of buffers in advance may improve the performance of async API. This improvement will become
 * apparent when the buffer is reused multiple times across different async operations.
 * For low level API (aka ::anet_accel_input_stream or ::anet_accel_output_stream), buffers passed to
 * ::anet_accel_stream_write_raw_buffer_async and ::anet_accel_stream_read_raw_buffer_async can be mapped.
 *
 * @param[in] vdevice       A ::anet_accel_vdevice object.
 * @param[in] dmabuf_fd     The file descriptor of the dmabuf to be mapped
 * @param[in] size          The buffer's size in bytes
 * @param[in] direction     The direction of the mapping. For input streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_H2D`
 *                          and for output streams, use `ANET_ACCEL_DMA_BUFFER_DIRECTION_D2H`.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 *
 * @note The DMA mapping will be released upon calling ::anet_accel_vdevice_dma_unmap_dmabuf with @a dmabuf_fd, @a size and
 *       @a data_direction, or when the @a vdevice object is destroyed.
 * @note The dmabuf pointed to by @a dmabuf_fd cannot be released until it is unmapped (via
 *       ::anet_accel_vdevice_dma_unmap_dmabuf or ::anet_accel_release_vdevice).
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vdevice_dma_map_dmabuf(anet_accel_vdevice vdevice, int dmabuf_fd, size_t size,
    anet_accel_dma_buffer_direction_t direction);

/**
 * Un-maps a dmabuf pointed to by @a dmabuf_fd for DMA transfers to/from the given @a vdevice, in the direction
 * @a direction.
 *
 * @param[in] vdevice       A ::anet_accel_vdevice object.
 * @param[in] dmabuf_fd     The file descriptor of the dmabuf to be un-mapped.
 * @param[in] size          The buffer's size in bytes.
 * @param[in] direction     The direction of the mapping.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vdevice_dma_unmap_dmabuf(anet_accel_vdevice vdevice, int dmabuf_fd, size_t size,
    anet_accel_dma_buffer_direction_t direction);

/** @} */ // end of group_buffer_functions

/** @defgroup group_stream_functions Stream functions
 *  @{
 */

/**
 * Set new timeout value to an input stream
 *
 * @param[in] stream          A ::anet_accel_input_stream object to get the new timeout value.
 * @param[in] timeout_ms      the new timeout value to be set.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_input_stream_timeout(anet_accel_input_stream stream, uint32_t timeout_ms);

/**
 * Set new timeout value to an output stream
 *
 * @param[in] stream          A ::anet_accel_output_stream object to get the new timeout value.
 * @param[in] timeout_ms      the new timeout value to be set.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_output_stream_timeout(anet_accel_output_stream stream, uint32_t timeout_ms);

/**
 * Gets the size of a stream's frame on the host side in bytes
 *
 * @param[in] stream   A ::anet_accel_input_stream object.
 * @return The size of the frame on the host side in bytes
 */
ANET_ACCEL_RTAPI size_t anet_accel_get_input_stream_frame_size(anet_accel_input_stream stream);

/**
 * Gets the size of a stream's frame on the host side in bytes
 *
 * @param[in] stream   A ::anet_accel_output_stream object.
 * @return The size of the frame on the host side in bytes
 */
ANET_ACCEL_RTAPI size_t anet_accel_get_output_stream_frame_size(anet_accel_output_stream stream);

/**
 * Gets stream info from the given input stream
 *
 * @param[in] stream        A ::anet_accel_input_stream object.
 * @param[out] stream_info  An output ::anet_accel_stream_info_t.
 * @return The size of the frame on the host side in bytes
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_input_stream_info(anet_accel_input_stream stream, anet_accel_stream_info_t *stream_info);

/**
 * Gets stream info from the given output stream
 *
 * @param[in] stream        A ::anet_accel_input_stream object.
 * @param[out] stream_info  An output ::anet_accel_stream_info_t.
 * @return The size of the frame on the host side in bytes
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_output_stream_info(anet_accel_output_stream stream, anet_accel_stream_info_t *stream_info);

/**
 * Gets quant infos for a given input stream.
 * 
 * @param[in]     stream        A ::anet_accel_input_stream object.
 * @param[out]    quant_infos   A pointer to a buffer of @a anet_accel_quant_info_t that will be filled with quant infos.
 * @param[inout]  quant_infos_count   As input - the maximum amount of entries in @a quant_infos array.
 *                                    As output - the actual amount of entries written if the function returns with ::ANET_ACCEL_SUCCESS
 *                                    or the amount of entries needed if the function returns ::ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note In case a single qp is present - the returned list will be of size 1.
 *       Otherwise - the returned list will be of the same length as the number of the frame's features.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_input_stream_quant_infos(anet_accel_input_stream stream, anet_accel_quant_info_t *quant_infos, size_t *quant_infos_count);

/**
 * Gets quant infos for a given output stream.
 * 
 * @param[in]     stream       A ::anet_accel_output_stream object.
 * @param[out]    quant_infos  A pointer to a buffer of @a anet_accel_quant_info_t that will be filled with quant infos.
 * @param[inout]  quant_infos_count   As input - the maximum amount of entries in @a quant_infos array.
 *                                    As output - the actual amount of entries written if the function returns with ::ANET_ACCEL_SUCCESS
 *                                    or the amount of entries needed if the function returns ::ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note In case a single qp is present - the returned list will be of size 1.
 *       Otherwise - the returned list will be of the same length as the number of the frame's features.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_output_stream_quant_infos(anet_accel_output_stream stream, anet_accel_quant_info_t *quant_infos, size_t *quant_infos_count);

/**
 * Synchronously reads data from a stream.
 *
 * @param[in] stream            A ::anet_accel_output_stream object.
 * @param[in] buffer            A pointer to a buffer that receives the data read from @a stream.
 * @param[in] size              The amount of bytes to read, should be the frame size.
 *
 * @note The output buffer format comes from the \e format field inside ::anet_accel_stream_info_t and the shape comes from
 *            the \e hw_shape field inside ::anet_accel_stream_info_t.
 * @note @a size is expected to be stream_info.hw_frame_size.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_stream_read_raw_buffer(anet_accel_output_stream stream, void *buffer, size_t size);

/**
 * Synchronously writes all data to a stream.
 *
 * @param[in] stream   A ::anet_accel_input_stream object.
 * @param[in] buffer   A pointer to a buffer that contains the data to be written to @a stream.
 * @param[in] size     The amount of bytes to write.
 *
 * @note The input buffer format comes from the \e format field inside ::anet_accel_stream_info_t and the shape comes from
 *            the \e hw_shape field inside ::anet_accel_stream_info_t.
 * @note @a size is expected to be stream_info.hw_frame_size.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_stream_write_raw_buffer(anet_accel_input_stream stream, const void *buffer, size_t size);

/**
 * Waits until the stream is ready to launch a new ::anet_accel_stream_read_raw_buffer_async operation. Each stream has a
 * limited-size queue for ongoing transfers. You can retrieve the queue size for the given stream by calling
 * ::anet_accel_output_stream_get_async_max_queue_size.
 *
 * @param[in] stream            A ::anet_accel_output_stream object.
 * @param[in] transfer_size     Must be the result of ::anet_accel_get_output_stream_frame_size for the given stream.
 * @param[in] timeout_ms        Amount of time to wait until the stream is ready in milliseconds.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise:
 *           - If @a timeout_ms has passed and the stream is not ready, returns ::ANET_ACCEL_TIMEOUT.
 *           - In any other error case, returns ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_stream_wait_for_async_output_ready(anet_accel_output_stream stream, size_t transfer_size,
    uint32_t timeout_ms);

/**
 * Waits until the stream is ready to launch a new ::anet_accel_stream_write_raw_buffer_async operation. Each stream has a
 * limited-size queue for ongoing transfers. You can retrieve the queue size for the given stream by calling
 * ::anet_accel_input_stream_get_async_max_queue_size.
 *
 * @param[in] stream            A ::anet_accel_input_stream object.
 * @param[in] transfer_size     Must be the result of ::anet_accel_get_input_stream_frame_size for the given stream.
 * @param[in] timeout_ms        Amount of time to wait until the stream is ready in milliseconds.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise:
 *           - If @a timeout_ms has passed and the stream is not ready, returns ::ANET_ACCEL_TIMEOUT.
 *           - In any other error case, returns ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_stream_wait_for_async_input_ready(anet_accel_input_stream stream, size_t transfer_size,
    uint32_t timeout_ms);

/**
 * Returns the maximum amount of frames that can be simultaneously read from the stream (by
 * ::anet_accel_stream_read_raw_buffer_async calls) before any one of the read operations is complete, as signified by
 * @a user_callback being called.
 *
 * @param[in] stream        A ::anet_accel_output_stream object.
 * @param[out] queue_size   Returns value of the queue
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_output_stream_get_async_max_queue_size(anet_accel_output_stream stream, size_t *queue_size);

/**
 * Returns the maximum amount of frames that can be simultaneously written to the stream (by
 * ::anet_accel_stream_write_raw_buffer_async calls) before any one of the write operations is complete, as signified by
 *  @a user_callback being called.
 *
 * @param[in] stream        A ::anet_accel_input_stream object.
 * @param[out] queue_size   Returns value of the queue
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_input_stream_get_async_max_queue_size(anet_accel_input_stream stream, size_t *queue_size);

/**
 * Reads into @a buffer from the stream asynchronously, initiating a deferred operation that will be completed
 * later.
 * - If the function call succeeds (i.e., ::anet_accel_stream_read_raw_buffer_async returns ::ANET_ACCEL_SUCCESS), the deferred
 *   operation has been initiated. Until @a user_callback is called, the user cannot change or delete @a buffer.
 * - If the function call fails (i.e., ::anet_accel_stream_read_raw_buffer_async returns a status other than
 *   ::ANET_ACCEL_SUCCESS), the deferred operation will not be initiated and @a user_callback will not be invoked. The user
 *   is free to change or delete @a buffer.
 * - @a user_callback is triggered upon successful completion or failure of the deferred operation.
 *   The callback receives a ::anet_accel_stream_read_async_completion_info_t object containing a pointer to the transferred
 *   buffer (@a buffer_addr) and the transfer status (@a status). If the operation has completed successfully, the
 *   contents of @a buffer will have been updated by the read operation.
 *
 * @param[in] stream        A ::anet_accel_output_stream object.
 * @param[in] buffer        The buffer to be read into.
 *                          The buffer must be aligned to the system page size.
 * @param[in] size          The size of the given buffer, expected to be the result of
 *                          ::anet_accel_get_output_stream_frame_size.
 * @param[in] user_callback The callback that will be called when the transfer is complete or has failed.
 * @param[in] opaque        Optional pointer to user-defined context (may be NULL if not desired).
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise:
 *         - If the stream queue is full, returns ::ANET_ACCEL_QUEUE_IS_FULL.
 *           In this case, please wait until @a user_callback is called on previous
 *           reads, or call ::anet_accel_stream_wait_for_async_output_ready. The size of the queue can be
 *           determined by calling ::anet_accel_output_stream_get_async_max_queue_size.
 *         - In any other error case, returns a ::anet_accel_status error.
 *
 * @note @a user_callback should execute as quickly as possible.
 * @note The output buffer format comes from the \e format field inside ::anet_accel_stream_info_t and the shape comes from
 *       the \e hw_shape field inside ::anet_accel_stream_info_t.
 * @note The address provided must be aligned to the system's page size, and the rest of the page should not be in
 *       use by any other part of the program to ensure proper functioning of the DMA operation. Memory for the
 *       provided address can be allocated using `mmap` on Unix-like systems or `VirtualAlloc` on Windows.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_stream_read_raw_buffer_async(anet_accel_output_stream stream, void *buffer, size_t size,
    anet_accel_stream_read_async_callback_t user_callback, void *opaque);

/**
 * Writes the contents of @a buffer to the stream asynchronously, initiating a deferred operation that will be
 * completed later.
 * - If the function call succeeds (i.e., ::anet_accel_stream_write_raw_buffer_async returns ::ANET_ACCEL_SUCCESS), the deferred
 *   operation has been initiated. Until @a user_callback is called, the user cannot change or delete @a buffer.
 * - If the function call fails (i.e., ::anet_accel_stream_write_raw_buffer_async returns a status other than
 *   ::ANET_ACCEL_SUCCESS), the deferred operation will not be initiated and @a user_callback will not be invoked. The user
 *   is free to change or delete @a buffer.
 * - @a user_callback is triggered upon successful completion or failure of the deferred operation. The callback
 *   receives a ::anet_accel_stream_write_async_completion_info_t object containing a pointer to the transferred buffer
 *   (@a buffer_addr) and the transfer status (@a status).
 *
 * @param[in] stream         A ::anet_accel_input_stream object.
 * @param[in] buffer            The buffer to be written.
 *                              The buffer must be aligned to the system page size.
 * @param[in] size              The size of the given buffer, expected to be the result of
 *                              ::anet_accel_get_input_stream_frame_size.
 * @param[in] user_callback     The callback that will be called when the transfer is complete
 *                              or has failed.
 * @param[in] opaque         Optional pointer to user-defined context (may be NULL if not desired).
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise:
 *           - If the stream queue is full, returns ::ANET_ACCEL_QUEUE_IS_FULL. In this case please wait
 *             until @a user_callback is called on previous writes, or call ::anet_accel_stream_wait_for_async_input_ready.
 *             The size of the queue can be determined by calling ::anet_accel_input_stream_get_async_max_queue_size.
 *           - In any other error case, returns a ::anet_accel_status error.
 *
 * @note @a user_callback should run as quickly as possible.
 * @note The input buffer format comes from the \e format field inside ::anet_accel_stream_info_t and the shape comes from
 *       the \e hw_shape field inside ::anet_accel_stream_info_t.
 * @note The address provided must be aligned to the system's page size, and the rest of the page should not be in
 *       use by any other part of the program to ensure proper functioning of the DMA operation. Memory for the
 *       provided address can be allocated using `mmap` on Unix-like systems or `VirtualAlloc` on Windows.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_stream_write_raw_buffer_async(anet_accel_input_stream stream, const void *buffer, size_t size,
    anet_accel_stream_write_async_callback_t user_callback, void *opaque);

/**
 * Gets the size of a stream's frame on the host side in bytes
 * (the size could be affected by the format type - for example using UINT16, or by the data not being quantized yet)
 *
 * @param[in] stream_info             The stream's info represented by ::anet_accel_stream_info_t
 * @param[in] transform_params        Host side transform parameters
 * @return The size of the frame on the host side in bytes
 */
ANET_ACCEL_RTAPI size_t anet_accel_get_host_frame_size(const anet_accel_stream_info_t *stream_info, const anet_accel_transform_params_t *transform_params);

/** @} */ // end of group_stream_functions

/** @defgroup group_transform_functions Data transformation functions
 *  @{
 */

/**
 * Creates an input transform_context object. Allocates all necessary buffers used for the transformation (pre-process).
 * 
 * @param[in]     stream_info - A ::anet_accel_stream_info_t object
 * @param[in]     transform_params - A ::anet_accel_transform_params_t user transformation parameters.
 * @param[out]    transform_context - A ::anet_accel_input_transform_context
 * 
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note To release the transform_context, call the ::anet_accel_release_input_transform_context function
 *      with the returned ::anet_accel_input_transform_context.
 * 
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_input_transform_context(const anet_accel_stream_info_t *stream_info,
    const anet_accel_transform_params_t *transform_params, anet_accel_input_transform_context *transform_context);

/**
 * Creates an input transform_context object. Allocates all necessary buffers used for the transformation (pre-process).
 *
 * @param[in]     stream              A ::anet_accel_input_stream object
 * @param[in]     transform_params    A ::anet_accel_transform_params_t user transformation parameters.
 * @param[out]    transform_context   A ::anet_accel_input_transform_context
 *
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note To release the transform_context, call the ::anet_accel_release_input_transform_context function
 *      with the returned ::anet_accel_input_transform_context.
 *
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_input_transform_context_by_stream(anet_accel_input_stream stream,
    const anet_accel_transform_params_t *transform_params, anet_accel_input_transform_context *transform_context);

/**
 * Releases a transform_context object including all allocated buffers.
 * 
 * @param[in]    transform_context - A ::anet_accel_input_transform_context object.
 * 
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_release_input_transform_context(anet_accel_input_transform_context transform_context);

/**
 * Check whether or not a transformation is needed - for quant_info per feature case.
 *
 * @param[in]  src_image_shape         The shape of the src buffer (host shape).
 * @param[in]  src_format              The format of the src buffer (host format).
 * @param[in]  dst_image_shape         The shape of the dst buffer (hw shape).
 * @param[in]  dst_format              The format of the dst buffer (hw format).
 * @param[in]  quant_infos             A pointer to an array of ::anet_accel_quant_info_t object containing quantization information.
 * @param[in]  quant_infos_count       The number of ::anet_accel_quant_info_t elements pointed by quant_infos.
 *                                     quant_infos_count should be equals to either 1, or src_image_shape.features
 * @param[out] transformation_required Indicates whether or not a transformation is needed.
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note In case @a transformation_required is false, the src frame is ready to be sent to HW without any transformation.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_is_input_transformation_required2(
    const anet_accel_3d_image_shape_t *src_image_shape, const anet_accel_format_t *src_format,
    const anet_accel_3d_image_shape_t *dst_image_shape, const anet_accel_format_t *dst_format,
    const anet_accel_quant_info_t *quant_infos, size_t quant_infos_count, bool *transformation_required);

/**
 * Transforms an input frame pointed to by @a src directly to the buffer pointed to by @a dst.
 * 
 * @param[in]  transform_context    A ::anet_accel_input_transform_context.
 * @param[in]  src                  A pointer to a buffer to be transformed.
 * @param[in]  src_size             The number of bytes to transform. This number must be equal to the input host_frame_size,
 *                                  and less than or equal to the size of @a src buffer.
 * @param[out] dst                  A pointer to a buffer that receives the transformed data.
 * @param[in]  dst_size             The number of bytes in @a dst buffer. This number must be equal to the input hw_frame_size,
 *                                  and less than or equal to the size of @a dst buffer.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @warning The buffers must not overlap.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_transform_frame_by_input_transform_context(anet_accel_input_transform_context transform_context,
    const void *src, size_t src_size, void *dst, size_t dst_size);

/**
 * Check whether or not a transformation is needed - for quant_info per feature case.
 *
 * @param[in]  src_image_shape         The shape of the src buffer (hw shape).
 * @param[in]  src_format              The format of the src buffer (hw format).
 * @param[in]  dst_image_shape         The shape of the dst buffer (host shape).
 * @param[in]  dst_format              The format of the dst buffer (host format).
 * @param[in]  quant_infos             A pointer to an array of ::anet_accel_quant_info_t object containing quantization information.
 * @param[in]  quant_infos_count       The number of ::anet_accel_quant_info_t elements pointed by quant_infos.
 *                                     quant_infos_count should be equals to either 1, or dst_image_shape.features.
 * @param[out] transformation_required Indicates whether or not a transformation is needed.
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note In case @a transformation_required is false, the src frame is already in the required format without any transformation.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_is_output_transformation_required2(
    const anet_accel_3d_image_shape_t *src_image_shape, const anet_accel_format_t *src_format,
    const anet_accel_3d_image_shape_t *dst_image_shape, const anet_accel_format_t *dst_format,
    const anet_accel_quant_info_t *quant_infos, size_t quant_infos_count, bool *transformation_required);

/**
 * Creates an output transform_context object. Allocates all necessary buffers used for the transformation (post-process).
 * 
 * @param[in]     stream_info - A ::anet_accel_stream_info_t object
 * @param[in]     transform_params - A ::anet_accel_transform_params_t user transformation parameters.
 * @param[out]    transform_context - A ::anet_accel_output_transform_context
 * 
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note To release the transform_context, call the ::anet_accel_release_output_transform_context function
 *      with the returned ::anet_accel_output_transform_context.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_output_transform_context(const anet_accel_stream_info_t *stream_info,
    const anet_accel_transform_params_t *transform_params, anet_accel_output_transform_context *transform_context);

/**
 * Creates an output transform_context object. Allocates all necessary buffers used for the transformation (post-process).
 * 
 * @param[in]     stream              A ::anet_accel_output_stream object
 * @param[in]     transform_params    A ::anet_accel_transform_params_t user transformation parameters.
 * @param[out]    transform_context   A ::anet_accel_output_transform_context
 * 
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note To release the transform_context, call the ::anet_accel_release_output_transform_context function
 *      with the returned ::anet_accel_output_transform_context.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_output_transform_context_by_stream(anet_accel_output_stream stream,
     const anet_accel_transform_params_t *transform_params, anet_accel_output_transform_context *transform_context);

/**
 * Releases a transform_context object including all allocated buffers.
 * 
 * @param[in]    transform_context - A ::anet_accel_output_transform_context object.
 * 
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_release_output_transform_context(anet_accel_output_transform_context transform_context);

/**
 * Transforms an output frame pointed to by @a src directly to the buffer pointed to by @a dst.
 * 
 * @param[in]  transform_context    A ::anet_accel_output_transform_context.
 * @param[in]  src                  A pointer to a buffer to be transformed.
 * @param[in]  src_size             The number of bytes to transform. This number must be equal to the output hw_frame_size,
 *                                  and less than or equal to the size of @a src buffer.
 * @param[out] dst                  A pointer to a buffer that receives the transformed data.
 * @param[in]  dst_size             The number of bytes in @a dst buffer. This number must be equal to the output host_frame_size,
 *                                  and less than or equal to the size of @a dst buffer.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @warning The buffers must not overlap.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_transform_frame_by_output_transform_context(anet_accel_output_transform_context transform_context,
    const void *src, size_t src_size, void *dst, size_t dst_size);

/**
 * Returns whether or not qp is valid
 *
 * @param[in]     quant_info      A ::anet_accel_quant_info_t object.
 * @param[out]    is_qp_valid     Indicates whether or not qp is valid.
 *
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note QP will be invalid in case HEF file was compiled with multiple QPs, and then the user will try working with API for single QP.
 *       For example - if HEF was compiled with multiple QPs and then the user calls anet_accel_get_input_stream_info,
 *       The ::anet_accel_quant_info_t object of the ::anet_accel_stream_info_t object will be invalid.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_is_qp_valid(const anet_accel_quant_info_t quant_info, bool *is_qp_valid);

/**
 * Creates an demuxer for the given mux stream. Allocates all necessary buffers
 * used for the demux process.
 * 
 * @param[in]     stream - A ::anet_accel_output_stream object
 * @param[in]     demux_params - A ::anet_accel_demux_params_t user demux parameters.
 * @param[out]    demuxer - A ::anet_accel_output_demuxer, used to transform output frames
 * 
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * 
 * @note To release the demuxer, call the ::anet_accel_release_output_demuxer function
 *      with the returned ::anet_accel_output_demuxer.
 * 
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_demuxer_by_stream(anet_accel_output_stream stream,
    const anet_accel_demux_params_t *demux_params, anet_accel_output_demuxer *demuxer);

/**
 * Releases a demuxer object.
 * 
 * @param[in]    demuxer - A ::anet_accel_output_demuxer object.
 * 
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_release_output_demuxer(anet_accel_output_demuxer demuxer);

/**
 * Demultiplexing an output frame pointed to by @a src directly to the buffers pointed to by @a raw_buffers.
 * 
 * @param[in]     demuxer            A ::anet_accel_output_demuxer object used for the demuxing.
 * @param[in]     src                A pointer to a buffer to be demultiplexed.
 * @param[in]     src_size           The number of bytes to demultiplex. This number must be equal to the
 *                                   hw_frame_size, and less than or equal to the size of @a src buffer.
 * @param[in,out] raw_buffers        A pointer to an array of ::anet_accel_stream_raw_buffer_t that receives the
 *                                   demultiplexed data read from the @a stream.
 * @param[in]     raw_buffers_count  The number of ::anet_accel_stream_raw_buffer_t elements in the array pointed to by
 *                                   @a raw_buffers.
 * @note The order of @a raw_buffers should be the same as returned from the function 'anet_accel_get_mux_infos_by_output_demuxer()'.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_demux_raw_frame_by_output_demuxer(anet_accel_output_demuxer demuxer, const void *src,
    size_t src_size, anet_accel_stream_raw_buffer_t *raw_buffers, size_t raw_buffers_count);

/**
 * Demultiplexing an output frame pointed to by @a src directly to the buffers pointed to by @a raw_buffers_by_name.
 *
 * @param[in]     demuxer              A ::anet_accel_output_demuxer object used for the demuxing.
 * @param[in]     src                  A pointer to a buffer to be demultiplexed.
 * @param[in]     src_size             The number of bytes to demultiplex. This number must be equal to the
 *                                     hw_frame_size, and less than or equal to the size of @a src buffer.
 * @param[in,out] raw_buffers_by_name  A pointer to an array of ::anet_accel_stream_raw_buffer_by_name_t that receives the
 *                                     demultiplexed data read from the @a stream. anet_accel_stream_raw_buffer_by_name_t::name should
 *                                     be filled with the demuxes names.
 * @param[in]     raw_buffers_count    The number of ::anet_accel_stream_raw_buffer_by_name_t elements in the array pointed to by
 *                                     @a raw_buffers_by_name.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_demux_by_name_raw_frame_by_output_demuxer(anet_accel_output_demuxer demuxer, const void *src,
    size_t src_size, anet_accel_stream_raw_buffer_by_name_t *raw_buffers_by_name, size_t raw_buffers_count);

/**
 * Gets all multiplexed stream infos.
 * 
 * @param[in]  demuxer                A ::anet_accel_output_demuxer object.
 * @param[out] stream_infos           A pointer to a buffer of ::anet_accel_stream_info_t that receives the information.
 * @param[inout] number_of_streams    The maximum amount of streams_info to fill. This variable will be filled with
 *                                    the actual number of multiplexed stream_infos. If the buffer is insufficient
 *                                    to hold the information this variable will be set to the requested value,
 *                                    ::ANET_ACCEL_INSUFFICIENT_BUFFER would be returned.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_mux_infos_by_output_demuxer(anet_accel_output_demuxer demuxer, anet_accel_stream_info_t *stream_infos,
    size_t *number_of_streams);

/**
 * Fuse multiple defused NMS buffers pointed by @a nms_fuse_inputs to the buffer pointed to by @a fused_buffer.
 * This function should be called on @a nms_fuse_inputs after receiving them from HW, and before transformation.
 * This function expects @a nms_fuse_inputs to be ordered by their @a class_group_index (lowest to highest).
 * 
 * @param[in]     nms_fuse_inputs    Array of @a anet_accel_nms_fuse_input_t structs which contain the buffers to be fused.
 * @param[in]     inputs_count       How many members in @a nms_fuse_inputs.
 * @param[out]    fused_buffer       A pointer to a buffer which will contain the fused buffer.
 * @param[in]     fused_buffer_size  The fused buffer size.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_fuse_nms_frames(const anet_accel_nms_fuse_input_t *nms_fuse_inputs,
    uint32_t inputs_count, uint8_t *fused_buffer, size_t fused_buffer_size);

/** @} */ // end of group_transform_functions

/** @defgroup group_vstream_functions Virtual Stream functions
 *  @{
 */

/**
 * Creates input virtual stream params linked to a network or a network group.
 *
 * @param[in] hef                       A @a anet_accel_hef object that contains the information.
 * @param[in] name                      The name of the network group or network which contains the input virtual streams. 
 *                                      In case network group name is given, the function returns input virtual stream params 
 *                                      of all the networks of the given network group.
 *                                      In case network name is given (provided by @a anet_accel_hef_get_network_infos), 
 *                                      the function returns input virtual stream params of the given network.
 *                                      If NULL is passed, the function returns the input virtual stream params of 
 *                                      all the networks of the first network group.
 * @param[in] unused                    Unused.
 * @param[in] format_type               The default format type for all input virtual streams.
 * @param[out] input_params             List of params for input virtual streams.
 * @param[inout] input_params_count     On input: Amount of @a input_params array.
 *                                      On output: Will be filled with the detected amount of input vstreams on the @a network or @a network_group.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_make_input_vstream_params(anet_accel_hef hef, const char *name, 
    bool unused, anet_accel_format_type_t format_type, 
    anet_accel_input_vstream_params_by_name_t *input_params, size_t *input_params_count);

/**
 * Creates output virtual stream params linked to a network or a network group.
 *
 * @param[in] hef                       A @a anet_accel_hef object that contains the information.
 * @param[in] name                      The name of the network group or network which contains the output virtual streams. 
 *                                      In case network group name is given, the function returns output virtual stream params 
 *                                      of all the networks of the given network group.
 *                                      In case network name is given (provided by @a anet_accel_hef_get_network_infos), 
 *                                      the function returns output virtual stream params of the given network.
 *                                      If NULL is passed, the function returns the output virtual stream params of 
 *                                      all the networks of the first network group.
 * @param[in] unused                    Unused.
 * @param[in] format_type               The default format type for all output virtual streams.
 * @param[out] output_params            List of params for output virtual streams.
 * @param[inout] output_params_count    On input: Amount of @a output_params array.
 *                                      On output: Will be filled with the detected amount of output vstreams on the @a network or @a network_group.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_make_output_vstream_params(anet_accel_hef hef, const char *name, 
    bool unused, anet_accel_format_type_t format_type, 
    anet_accel_output_vstream_params_by_name_t *output_params, size_t *output_params_count);

/**
 * Creates input virtual stream params for a given network_group.
 *
 * @param[in]  network_group            Network group that owns the streams.
 * @param[in]  unused                   Unused.
 * @param[in]  format_type              The default format type for all input virtual streams.
 * @param[out] input_params             List of params for input virtual streams.
 * @param[inout] input_params_count     On input: Amount of @a input_params array.
 *                                      On output: Will be filled with the detected amount of input vstreams on the @a network_group.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_make_input_vstream_params(anet_accel_configured_network_group network_group, bool unused,
    anet_accel_format_type_t format_type, anet_accel_input_vstream_params_by_name_t *input_params, size_t *input_params_count);

/**
 * Creates output virtual stream params for given network_group.
 *
 * @param[in]  network_group            Network group that owns the streams.
 * @param[in]  unused                   Unused.
 * @param[in]  format_type              The default format type for all output virtual streams.
 * @param[out] output_params            List of params for output virtual streams.
 * @param[inout] output_params_count    On input: Amount of @a output_params array.
 *                                      On output: Will be filled with the detected amount of output vstreams on the @a network_group.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_make_output_vstream_params(anet_accel_configured_network_group network_group, bool unused,
    anet_accel_format_type_t format_type, anet_accel_output_vstream_params_by_name_t *output_params,
    size_t *output_params_count);

/**
 * Gets output virtual stream groups for given network_group. The groups are split with respect to their low-level streams.
 *
 * @param[in]  network_group                   Network group that owns the streams.
 * @param[out] output_name_by_group            List of params for output virtual streams.
 * @param[inout] output_name_by_group_count    On input: Amount of @a output_name_by_group array.
 *                                             On output: Will be filled with the detected amount of output vstreams on the @a network_group.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_output_vstream_groups(anet_accel_configured_network_group network_group,
    anet_accel_output_vstream_name_by_group_t *output_name_by_group, size_t *output_name_by_group_count);

/**
 * Creates input virtual streams.
 *
 * @param[in]  configured_network_group  Network group that owns the streams.
 * @param[in]  inputs_params             List of input virtual stream params to create input virtual streams from.
 * @param[in]  inputs_count              How many members in @a input_params.
 * @param[out] input_vstreams            List of input virtual streams. 
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note To release input virtual streams, call the ::anet_accel_release_input_vstreams function with the returned @a input_vstreams and @a inputs_count.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_input_vstreams(anet_accel_configured_network_group configured_network_group,
    const anet_accel_input_vstream_params_by_name_t *inputs_params, size_t inputs_count, anet_accel_input_vstream *input_vstreams);

/**
 * Creates output virtual streams.
 *
 * @param[in]  configured_network_group   Network group that owns the streams.
 * @param[in]  outputs_params             List of output virtual stream params to create output virtual streams from.
 * @param[in]  outputs_count              How many members in @a outputs_params.
 * @param[out] output_vstreams            List of output virtual streams. 
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note If not creating all output vstreams together, one should make sure all vstreams from the same group are created together. See ::anet_accel_get_output_vstream_groups
 * @note To release output virtual streams, call the ::anet_accel_release_output_vstreams function with the returned @a output_vstreams and @a outputs_count.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_create_output_vstreams(anet_accel_configured_network_group configured_network_group,
    const anet_accel_output_vstream_params_by_name_t *outputs_params, size_t outputs_count, anet_accel_output_vstream *output_vstreams);

/**
 * Gets the size of a virtual stream's frame on the host side in bytes
 * (the size could be affected by the format type - for example using UINT16, or by the data not being quantized yet)
 *
 * @param[in]  input_vstream    A ::anet_accel_input_vstream object.
 * @param[out] frame_size       The size of the frame on the host side in bytes.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_input_vstream_frame_size(anet_accel_input_vstream input_vstream, size_t *frame_size);

/**
 * Gets the ::anet_accel_vstream_info_t struct for the given vstream.
 *
 * @param[in]  input_vstream    A ::anet_accel_input_vstream object.
 * @param[out] vstream_info     Will be filled with ::anet_accel_vstream_info_t.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_input_vstream_info(anet_accel_input_vstream input_vstream, anet_accel_vstream_info_t *vstream_info);

/**
 * Gets the user buffer format struct for the given vstream.
 *
 * @param[in]  input_vstream        A ::anet_accel_input_vstream object.
 * @param[out] user_buffer_format   Will be filled with ::anet_accel_format_t.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_input_vstream_user_format(anet_accel_input_vstream input_vstream, anet_accel_format_t *user_buffer_format);

/**
 * Gets quant infos for a given input vstream.
 *
 * @param[in]     vstream      A ::anet_accel_input_vstream object.
 * @param[out]    quant_infos  A pointer to a buffer of @a anet_accel_quant_info_t that will be filled with quant infos.
 * @param[inout]  quant_infos_count   As input - the maximum amount of entries in @a quant_infos array.
 *                                    As output - the actual amount of entries written if the function returns with ::ANET_ACCEL_SUCCESS
 *                                    or the amount of entries needed if the function returns ::ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note In case a single qp is present - the returned list will be of size 1.
 *       Otherwise - the returned list will be of the same length as the number of the frame's features.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_input_vstream_quant_infos(anet_accel_input_vstream vstream, anet_accel_quant_info_t *quant_infos, size_t *quant_infos_count);

/**
 * Gets quant infos for a given output vstream.
 *
 * @param[in]     vstream      A ::anet_accel_output_vstream object.
 * @param[out]    quant_infos  A pointer to a buffer of @a anet_accel_quant_info_t that will be filled with quant infos.
 * @param[inout]  quant_infos_count   As input - the maximum amount of entries in @a quant_infos array.
 *                                    As output - the actual amount of entries written if the function returns with ::ANET_ACCEL_SUCCESS
 *                                    or the amount of entries needed if the function returns ::ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note In case a single qp is present - the returned list will be of size 1.
 *       Otherwise - the returned list will be of the same length as the number of the frame's features.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_output_vstream_quant_infos(anet_accel_output_vstream vstream, anet_accel_quant_info_t *quant_infos, size_t *quant_infos_count);

/**
 * Gets the size of a virtual stream's frame on the host side in bytes
 * (the size could be affected by the format type - for example using UINT16, or by the data not being quantized yet)
 *
 * @param[in]  output_vstream   A ::anet_accel_output_vstream object.
 * @param[out] frame_size       The size of the frame on the host side in bytes.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_output_vstream_frame_size(anet_accel_output_vstream output_vstream, size_t *frame_size);

/**
 * Gets the ::anet_accel_vstream_info_t struct for the given vstream.
 *
 * @param[in]  output_vstream    A ::anet_accel_output_vstream object.
 * @param[out] vstream_info     Will be filled with ::anet_accel_vstream_info_t.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_output_vstream_info(anet_accel_output_vstream output_vstream, anet_accel_vstream_info_t *vstream_info);

/**
 * Gets the user buffer format struct for the given vstream.
 *
 * @param[in]  output_vstream       A ::anet_accel_output_vstream object.
 * @param[out] user_buffer_format   Will be filled with ::anet_accel_format_t.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_output_vstream_user_format(anet_accel_output_vstream output_vstream, anet_accel_format_t *user_buffer_format);

/**
 * Gets the size of a virtual stream's frame in bytes
 * (the size could be affected by the format type - for example using UINT16, or by the data not being quantized yet)
 *
 * @param[in]  vstream_info          A ::anet_accel_vstream_info_t object.
 * @param[in]  user_buffer_format    A ::anet_accel_format_t object.
 * @param[out] frame_size            The size of the frame on the host side in bytes.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_vstream_frame_size(anet_accel_vstream_info_t *vstream_info, anet_accel_format_t *user_buffer_format, size_t *frame_size);

/**
 * Writes buffer to anet_accel device via input virtual stream @a input_vstream.
 *
 * @param[in] input_vstream    A ::anet_accel_input_vstream object.
 * @param[in] buffer           A pointer to a buffer to be sent. The buffer format comes from the vstream's \e format
 *                             (Can be obtained using ::anet_accel_get_input_vstream_user_format) and the shape comes from
 *                             \e shape inside ::anet_accel_vstream_info_t (Can be obtained using ::anet_accel_get_input_vstream_info).
 * @param[in] buffer_size      @a buffer buffer size in bytes. The size is expected to be the size returned from
 *                             ::anet_accel_get_input_vstream_frame_size.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vstream_write_raw_buffer(anet_accel_input_vstream input_vstream, const void *buffer, size_t buffer_size);

/**
 * Writes the buffer to anet_accel device via input virtual stream @a input_vstream.
 *
 * @param[in] input_vstream    A ::anet_accel_input_vstream object.
 * @param[in] buffer           A pointer to the buffer containing
 *                             pointers to the planes to where the data to
 *                             be sent to the device is stored.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note Currently only support memory_type field of buffer to be ANET_ACCEL_PIX_BUFFER_MEMORY_TYPE_USERPTR.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vstream_write_pix_buffer(anet_accel_input_vstream input_vstream, const anet_accel_pix_buffer_t *buffer);

/**
 * Blocks until the pipeline buffers of @a input_vstream are flushed.
 * 
 * @param[in] input_vstream                 The input vstream to flush.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_flush_input_vstream(anet_accel_input_vstream input_vstream);

/**
 * Reads data from anet_accel device via @a output_vstream into @a dst.
 *
 * @param[in] output_vstream   A ::anet_accel_output_vstream object.
 * @param[in] buffer           A pointer to the received buffer. The buffer format comes from the vstream's \e format
 *                             (Can be obtained using ::anet_accel_get_output_vstream_user_format) and the shape comes from
 *                             \e shape or \e nms_shape inside ::anet_accel_vstream_info_t (Can be obtained
 *                             using ::anet_accel_get_output_vstream_info).
 * @param[in] buffer_size      @a dst buffer size in bytes.The size is expected to be the size returned from
 *                             ::anet_accel_get_output_vstream_frame_size.
 * 
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vstream_read_raw_buffer(anet_accel_output_vstream output_vstream, void *buffer, size_t buffer_size);

/**
 * Set NMS score threshold, used for filtering out candidates. Any box with score<TH is suppressed.
 *
 * @param[in] output_vstream   A ::anet_accel_output_vstream object.
 * @param[in] threshold        NMS score threshold to set.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note This function will fail in cases where the output vstream has no NMS operations on the CPU.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vstream_set_nms_score_threshold(anet_accel_output_vstream output_vstream, float32_t threshold);

/**
 * Set NMS intersection over union overlap Threshold,
 * used in the NMS iterative elimination process where potential duplicates of detected items are suppressed.
 *
 * @param[in] output_vstream   A ::anet_accel_output_vstream object.
 * @param[in] threshold        NMS IoU threshold to set.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note This function will fail in cases where the output vstream has no NMS operations on the CPU.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vstream_set_nms_iou_threshold(anet_accel_output_vstream output_vstream, float32_t threshold);

/**
 * Set a limit for the maximum number of boxes per class.
 *
 * @param[in] output_vstream             A ::anet_accel_output_vstream object.
 * @param[in] max_proposals_per_class    NMS max proposals per class to set.
 *
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note This function will fail in cases where the output vstream has no NMS operations on the CPU.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_vstream_set_nms_max_proposals_per_class(anet_accel_output_vstream output_vstream, uint32_t max_proposals_per_class);

/**
 * Release input virtual streams.
 * 
 * @param[in] input_vstreams   List of input virtual streams to be released.
 * @param[in] inputs_count     The amount of elements in @a input_params.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_release_input_vstreams(const anet_accel_input_vstream *input_vstreams, size_t inputs_count);

/**
 * Release output virtual streams.
 * 
 * @param[in] output_vstreams  List of output virtual streams to be released.
 * @param[in] outputs_count    The amount of elements in @a output_vstreams.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_release_output_vstreams(const anet_accel_output_vstream *output_vstreams, size_t outputs_count);

/**
 * Clears the pipeline buffers of each vstream in @a input_vstreams.
 * 
 * @param[in] input_vstreams                List of input virtual streams to be cleared.
 * @param[in] inputs_count                  The amount of elements in @a input_params.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_clear_input_vstreams(const anet_accel_input_vstream *input_vstreams, size_t inputs_count);

/**
 * Clears the pipeline buffers of each vstream in @a output_vstreams.
 * 
 * @param[in] output_vstreams               List of output virtual streams to be cleared.
 * @param[in] outputs_count                 The amount of elements in @a output_vstreams.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note If not all output vstreams from the same group are passed together, it will cause an <b> undefined behavior </b>.
 *       See ::anet_accel_get_output_vstream_groups, to get the output vstreams' groups.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_clear_output_vstreams(const anet_accel_output_vstream *output_vstreams, size_t outputs_count);

/**
 * Run simple inference using vstreams pipelines.
 *
 * @param[in] configured_network_group      A ::anet_accel_configured_network_group to run the inference on.
 * @param[in] inputs_params                 Array of input virtual stream params, indicates @a input_buffers format.
 * @param[in] input_buffers                 Array of ::anet_accel_stream_raw_buffer_by_name_t. Ths input dataset of the inference.
 * @param[in] inputs_count                  The amount of elements in @a inputs_params and @a input_buffers.
 * @param[in] outputs_params                Array of output virtual stream params, indicates @a output_buffers format.
 * @param[out] output_buffers               Array of ::anet_accel_stream_raw_buffer_by_name_t. Ths results of the inference.
 * @param[in] outputs_count                 The amount of elements in @a outputs_params and @a output_buffers.
 * @param[in] frames_count                  The amount of inferred frames.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, returns a ::anet_accel_status error.
 * @note @a configured_network_group should be activated before calling this function.
 * @note the size of each element in @a input_buffers and @a output_buffers should match the product of @a frames_count
 *       and the frame size of the matching ::anet_accel_input_vstream / ::anet_accel_output_vstream.     
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_infer(anet_accel_configured_network_group configured_network_group,
    anet_accel_input_vstream_params_by_name_t *inputs_params, anet_accel_stream_raw_buffer_by_name_t *input_buffers, size_t inputs_count,
    anet_accel_output_vstream_params_by_name_t *outputs_params, anet_accel_stream_raw_buffer_by_name_t *output_buffers, size_t outputs_count,
    size_t frames_count);


/** @} */ // end of group_vstream_functions

/** @defgroup multi_network_functions multi network functions
 *  @{
 */

/**
 * Gets all network infos under a given network group
 *
 * @param[in]  hef                    A ::anet_accel_hef object that contains the information.
 * @param[in]  network_group_name     Name of the network_group to get the network infos by. If NULL is passed,
 *                                    the first network_group in the HEF will be addressed.
 * @param[out] networks_infos         A pointer to a buffer of ::anet_accel_network_info_t that receives the informations.
 * @param[inout] number_of_networks   As input - the maximum amount of entries in @a anet_accel_network_info_t array.
 *                                    As output - the actual amount of entries written if the function returns with ::ANET_ACCEL_SUCCESS
 *                                    or the amount of entries needed if the function returns ::ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, if the buffer is
 *                                    insufficient to hold the information a ::ANET_ACCEL_INSUFFICIENT_BUFFER would be
 *                                    returned. In any other case, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_hef_get_network_infos(anet_accel_hef hef, const char *network_group_name,
    anet_accel_network_info_t *networks_infos, size_t *number_of_networks);

/**
 * Gets all network infos under a given network group
 *
 * @param[in]  network_group          A ::anet_accel_configured_network_group object to get the network infos from.
 * @param[out] networks_infos         A pointer to a buffer of ::anet_accel_network_info_t that receives the informations.
 * @param[inout] number_of_networks   As input - the maximum amount of entries in @a anet_accel_network_info_t array.
 *                                    As output - the actual amount of entries written if the function returns with ::ANET_ACCEL_SUCCESS
 *                                    or the amount of entries needed if the function returns ::ANET_ACCEL_INSUFFICIENT_BUFFER.
 * @return Upon success, returns ::ANET_ACCEL_SUCCESS. Otherwise, if the buffer is
 *                                    insufficient to hold the information a ::ANET_ACCEL_INSUFFICIENT_BUFFER would be
 *                                    returned. In any other case, returns a ::anet_accel_status error.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_get_network_infos(anet_accel_configured_network_group network_group,
    anet_accel_network_info_t *networks_infos, size_t *number_of_networks);

/** @} */ // end of multi_network_functions

/** @defgroup group_advanced_API_functions anet_accel advence API functions
 *  @{
 */

typedef enum anet_accel_sleep_state_e {
    ANET_ACCEL_SLEEP_STATE_SLEEPING   = 0,
    ANET_ACCEL_SLEEP_STATE_AWAKE = 1,

    /** Max enum value to maintain ABI Integrity */
    ANET_ACCEL_SLEEP_STATE_MAX_ENUM = ANET_ACCEL_MAX_ENUM
} anet_accel_sleep_state_t;

/**
 *  Set chip sleep state.
 * @note This is an advanced API. Please be advised not to use this API, unless supported by AnetAccel.
 * 
 * @param[in]     device         A ::anet_accel_device object.
 * @param[in]     sleep_state    The requested sleep state of the chip
 * 
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 */

ANET_ACCEL_RTAPI anet_accel_status anet_accel_set_sleep_state(anet_accel_device device, anet_accel_sleep_state_t sleep_state);

/** @} */ // end of group_advanced_API_functions

/** @defgroup group_deprecated_functions_and_defines Deprecated functions and defines
 *  @{
 */

/**
 * Check whether or not a transformation is needed.
 *
 * @param[in]  src_image_shape         The shape of the src buffer (host shape).
 * @param[in]  src_format              The format of the src buffer (host format).
 * @param[in]  dst_image_shape         The shape of the dst buffer (hw shape).
 * @param[in]  dst_format              The format of the dst buffer (hw format).
 * @param[in]  quant_info              A ::anet_accel_quant_info_t object containing quantization information.
 * @param[out] transformation_required Indicates whether or not a transformation is needed.
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note In case @a transformation_required is false, the src frame is ready to be sent to HW without any transformation.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_is_input_transformation_required(
    const anet_accel_3d_image_shape_t *src_image_shape, const anet_accel_format_t *src_format,
    const anet_accel_3d_image_shape_t *dst_image_shape, const anet_accel_format_t *dst_format,
    const anet_accel_quant_info_t *quant_info, bool *transformation_required)
    DEPRECATED("anet_accel_is_input_transformation_required is deprecated. Please use anet_accel_is_input_transformation_required2 instead.");

/**
 * Check whether or not a transformation is needed.
 *
 * @param[in]  src_image_shape         The shape of the src buffer (hw shape).
 * @param[in]  src_format              The format of the src buffer (hw format).
 * @param[in]  dst_image_shape         The shape of the dst buffer (host shape).
 * @param[in]  dst_format              The format of the dst buffer (host format).
 * @param[in]  quant_info              A ::anet_accel_quant_info_t object containing quantization information.
 * @param[out] transformation_required Indicates whether or not a transformation is needed.
 * @return Upon success, returns @a ANET_ACCEL_SUCCESS. Otherwise, returns an @a anet_accel_status error.
 * @note In case @a transformation_required is false, the src frame is already in the required format without any transformation.
 */
ANET_ACCEL_RTAPI anet_accel_status anet_accel_is_output_transformation_required(
    const anet_accel_3d_image_shape_t *src_image_shape, const anet_accel_format_t *src_format,
    const anet_accel_3d_image_shape_t *dst_image_shape, const anet_accel_format_t *dst_format,
    const anet_accel_quant_info_t *quant_info, bool *transformation_required)
    DEPRECATED("anet_accel_is_output_transformation_required is deprecated. Please use anet_accel_is_output_transformation_required2 instead.");

/** @} */ // end of group_deprecated_functions_and_defines


#ifdef __cplusplus
}
#endif

#endif /* _ANET_ACCEL_RT_H_ */
