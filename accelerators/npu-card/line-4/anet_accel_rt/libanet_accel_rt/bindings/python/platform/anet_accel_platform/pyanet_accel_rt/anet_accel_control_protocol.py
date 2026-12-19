#!/usr/bin/env python
"""
.. module:: anet_accel_control_protocol
   :synopsis: Implements a AnetAccel Control Protocol message.
"""

from anet_accel_platform.pyanet_accel_rt.pyanet_accel_rt import (SUPPORTED_PROTOCOL_VERSION, SUPPORTED_FW_MAJOR, SUPPORTED_FW_MINOR, # noqa F401
    SUPPORTED_FW_REVISION, DeviceArchitectureTypes, ExtendedDeviceInformation, BoardInformation, # noqa F401
    CoreInformation, TemperatureThrottlingLevel, HealthInformation, AnetAccelFirmwareMode, AnetAccelFirmwareType, # noqa F401
    AnetAccelFirmwareVersion, SupportedFeatures) # noqa F401
import warnings
warnings.warn('Importing anet_accel_control_protocol directly is deprecated. One should use direct anet_accel_platform instead')
