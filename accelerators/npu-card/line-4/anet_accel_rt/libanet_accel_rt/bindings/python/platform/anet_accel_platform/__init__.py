#!/usr/bin/env python
import os
import sys
import pathlib
import pprint

class MissingPyHRTLib(Exception):
    pass


# Must appear before other imports:
def join_drivers_path(path):
    _ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
    return os.path.join(_ROOT, 'anet_accel_platform', 'drivers', path)


import anet_accel_platform.pyanet_accel_rt._pyanet_accel_rt as _pyanet_accel_rt
from anet_accel_platform.tools.udp_rate_limiter import UDPRateLimiter
from anet_accel_platform.pyanet_accel_rt.hw_object import PcieDevice, EthernetDevice
from anet_accel_platform.pyanet_accel_rt.pyanet_accel_rt import (HEF, ConfigureParams,
                                                FormatType, FormatOrder,
                                                MipiDataTypeRx, MipiPixelsPerClock,
                                                MipiClockSelection, MipiIspImageInOrder,
                                                MipiIspImageOutDataType, IspLightFrequency, AnetAccelPowerMode,
                                                Endianness, AnetAccelStreamInterface,
                                                InputVStreamParams, OutputVStreamParams,
                                                InputVStreams, OutputVStreams,
                                                InferVStreams, AnetAccelStreamDirection, AnetAccelFormatFlags, AnetAccelCpuId, Device, VDevice,
                                                DvmTypes, PowerMeasurementTypes, SamplingPeriod, AveragingFactor, MeasurementBufferIndex,
                                                AnetAccelRTException, AnetAccelSchedulingAlgorithm, AnetAccelRTStreamAbortedByUser, AsyncInferJob,
                                                AnetAccelCommunicationClosedException)

def _verify_pyanet_accel_rt_lib_exists():
    python_version = "".join(str(i) for i in sys.version_info[:2])
    lib_extension = {
        "posix": "so",
        "nt": "pyd",  # Windows
    }[os.name]

    path = f"{__path__[0]}/pyanet_accel_rt/"
    if next(pathlib.Path(path).glob(f"_pyanet_accel_rt*.{lib_extension}"), None) is None:
        raise MissingPyHRTLib(f"{path} should include a _pyanet_accel_rt library (_pyanet_accel_rt*{python_version}*.{lib_extension}). Includes: {pprint.pformat(list(pathlib.Path(path).iterdir()))}")

_verify_pyanet_accel_rt_lib_exists()

__version__ = "4.24.0"
if _pyanet_accel_rt.__version__ != __version__:
    raise ImportError(
        f"_pyanet_accel_rt version ({_pyanet_accel_rt.__version__}) does not match pyanet_accel_rt version ({__version__})"
    )

__all__ = ['EthernetDevice', 'DvmTypes', 'PowerMeasurementTypes',
           'SamplingPeriod', 'AveragingFactor', 'MeasurementBufferIndex', 'UDPRateLimiter', 'PcieDevice', 'HEF',
           'ConfigureParams', 'FormatType', 'FormatOrder', 'MipiDataTypeRx', 'MipiPixelsPerClock', 'MipiClockSelection',
           'MipiIspImageInOrder', 'MipiIspImageOutDataType', 'join_drivers_path', 'IspLightFrequency', 'AnetAccelPowerMode',
           'Endianness', 'AnetAccelStreamInterface', 'InputVStreamParams', 'OutputVStreamParams',
           'InputVStreams', 'OutputVStreams', 'InferVStreams', 'AnetAccelStreamDirection', 'AnetAccelFormatFlags', 'AnetAccelCpuId',
           'Device', 'VDevice', 'AnetAccelRTException', 'AnetAccelSchedulingAlgorithm', 'AnetAccelRTStreamAbortedByUser', 'AsyncInferJob',
           'AnetAccelCommunicationClosedException']
