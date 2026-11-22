#!/usr/bin/env python
from enum import Enum

from anet_accel_platform.tools.anet_accelcli.base_utils import CmdUtilsBaseUtil
from anet_accel_platform.pyanet_accel_rt.hw_object import EthernetDevice, PcieDevice
from anet_accel_platform.common.logger.logger import default_logger
from anet_accel_platform.pyanet_accel_rt.pyanet_accel_rt import PcieDeviceInfo, InternalPcieDevice

logger = default_logger()

class AnetAccelCLITargets(Enum):
    udp = 'udp'
    pcie = 'pcie'


class AnetAccelDeviceCmdUtil(CmdUtilsBaseUtil):
    """
    Base class for any cmd utility that use a specific anet_accel device
    """
    def __init__(self, args_parser, set_target_args=True):
        super().__init__(args_parser)
        self._parser = args_parser
        if set_target_args:
            self.add_target_args(args_parser)

    def get_target(self, args):
        self.validate_args(args)
        target_type = self.get_target_type(args)
        if target_type == AnetAccelCLITargets.udp.value:
            return EthernetDevice(args.ip)
        else:
            try:
                return PcieDevice(device_info=args.board_location)
            except Exception as e:
                logger.error('Internal PCIe error (No PCIe device connected?)')
                logger.error('Error code: {}'.format(e))
                raise

    def get_target_type(self, args):
        if args.target is not None:
            return args.target

        if args.ip is not None:
            # If IP is given, we assume that the target is udp
            return AnetAccelCLITargets.udp.value

        # Otherwise the default target is pcie
        return AnetAccelCLITargets.pcie.value


    def validate_args(self, args):
        if args.board_location:
            all_devices = InternalPcieDevice.scan_devices()
            if args.board_location not in all_devices:
                self._parser.error('Device {} does not appear on your host, please run `anet_accel scan -d pcie` to see all available devices'
                    .format(args.board_location))

    def add_target_args(self, args_parser):
        args_parser.add_argument('--ip', type=str, default=None, help='IP address of the target (udp)')
        args_parser.add_argument('-s', '--board-location', help=PcieDeviceInfo.BOARD_LOCATION_HELP_STRING,
                                 type=PcieDeviceInfo.argument_type)
