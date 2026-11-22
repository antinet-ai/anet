#!/usr/bin/env python
import os

# Must appear before other imports:
def join_drivers_path(path):
    _ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
    return os.path.join(_ROOT, 'anet_accel_platform', 'drivers', path)


def _register_anet_accel_rt_dll_directories() -> None:
    """
    The MSI records the install root in the registry and we register its bin folder so Python finds libanet_accel_rt.dll there
    without relying on PATH, as Python 3.8+ ignores PATH for an extension module's dependency DLLs.
    """
    import winreg
    hrt_key = r"SOFTWARE\AnetAccel\AnetAccelRT"
    access = winreg.KEY_READ | winreg.KEY_WOW64_64KEY
    try:
        with winreg.OpenKey(key=winreg.HKEY_LOCAL_MACHINE, sub_key=hrt_key, reserved=0, access=access) as key:
            install_dir = winreg.QueryValueEx(key, "InstallDir")[0]
        bin_dir = os.path.join(install_dir, "bin")
        if os.path.isdir(bin_dir):
            os.add_dll_directory(bin_dir)
    except OSError:
        pass


if os.name == "nt":
    _register_anet_accel_rt_dll_directories()


import anet_accel_platform.pyanet_accel_rt._pyanet_accel_rt as _pyanet_accel_rt
from anet_accel_platform.pyanet_accel_rt.pyanet_accel_rt import (HEF, ConfigureParams,
                                                FormatType, FormatOrder,
                                                AnetAccelPowerMode,
                                                Endianness, AnetAccelStreamInterface,
                                                InputVStreamParams, OutputVStreamParams,
                                                InputVStreams, OutputVStreams,
                                                InferVStreams, AnetAccelStreamDirection, AnetAccelFormatFlags, AnetAccelCpuId, Device, VDevice,
                                                DvmTypes, PowerMeasurementTypes, SamplingPeriod, AveragingFactor, MeasurementBufferIndex,
                                                AnetAccelRTException, AnetAccelSchedulingAlgorithm, AnetAccelRTStreamAbortedByUser, AsyncInferJob,
                                                AnetAccelCommunicationClosedException, AnetAccelSessionListener, AnetAccelSession)

from importlib.metadata import version as _pkg_version
__version__ = _pkg_version("anet_accel_rt")
def _verify_version():
    if _pyanet_accel_rt.__version__ != __version__:
        raise ImportError(
            f"_pyanet_accel_rt version ({_pyanet_accel_rt.__version__}) does not match pyanet_accel_rt version ({__version__})"
        )
_verify_version()

__all__ = ['DvmTypes', 'PowerMeasurementTypes',
           'SamplingPeriod', 'AveragingFactor', 'MeasurementBufferIndex', 'HEF',
           'ConfigureParams', 'FormatType', 'FormatOrder', 'join_drivers_path', 'AnetAccelPowerMode',
           'Endianness', 'AnetAccelStreamInterface', 'InputVStreamParams', 'OutputVStreamParams',
           'InputVStreams', 'OutputVStreams', 'InferVStreams', 'AnetAccelStreamDirection', 'AnetAccelFormatFlags', 'AnetAccelCpuId',
           'Device', 'VDevice', 'AnetAccelRTException', 'AnetAccelSchedulingAlgorithm', 'AnetAccelRTStreamAbortedByUser', 'AsyncInferJob',
           'AnetAccelCommunicationClosedException', 'AnetAccelSessionListener', 'AnetAccelSession']
