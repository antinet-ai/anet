#!/usr/bin/env python

import argparse
import sys

import argcomplete

import anet_accel_platform
from anet_accel_platform.tools.anet_accelcli.base_utils import AnetAccelRtCliUtil, AnetAccelRtCliUtilError, Helper
from anet_accel_platform.tools.anet_accelcli.anet_accelcli_commands import (BenchmarkCommandCLI, ControlCommandCLI, FWConfigCommandCLI,
                                                             FWUpdaterCLI, LoggerCommandCLI, MeasurePowerCommandCLI,
                                                             MonitorCommandCLI, ParseHEFCommandCLI, RunCommandCLI,
                                                             SSBUpdaterCLI, ScanCommandCLI, SensorConfigCommandCLI,
                                                             TutorialRunnerCLI, UDPRateLimiterCLI)
from anet_accel_platform.tools.anet_accelcli.version_action import CustomVersionAction


# Note: PlatformCommands are external dependencies in phase2-sdk/demos repo; don't change!
class PlatformCommands:
    INVALID_COMMAND_EXIT_CODE = 1

    PLATFORM_COMMANDS = {
        'fw-update': ('Firmware update tool', FWUpdaterCLI),
        'ssb-update': ('Second stage boot update tool', SSBUpdaterCLI),
        'fw-config': ('Firmware configuration tool', FWConfigCommandCLI),
        'udp-rate-limiter': ('Limit the UDP rate', UDPRateLimiterCLI),
        'fw-control': ('Useful firmware control operations', ControlCommandCLI),
        'fw-logger': ('Download fw logs to a file', LoggerCommandCLI),
        'scan': ('Scans for devices (Ethernet or PCIE)', ScanCommandCLI),
        'sensor-config': ('Sensor configuration tool', SensorConfigCommandCLI),
        'run': ('Run a compiled network', RunCommandCLI),
        'benchmark': ('Measure basic performance on compiled network', BenchmarkCommandCLI),
        'monitor': ("Monitor of networks - Presents information about the running networks. To enable monitor, set in the application process the environment variable 'ANET_ACCEL_MONITOR' to 1.", MonitorCommandCLI),
        'parse-hef': (' Parse HEF to get information about its components', ParseHEFCommandCLI),
        'measure-power': ('Measures power consumption', MeasurePowerCommandCLI),
        'tutorial': ('Runs the tutorials in jupyter notebook', TutorialRunnerCLI),
    }

    def __init__(self):
        self.parser = argparse.ArgumentParser(description=self._get_generic_description())
        self.parser.register('action', 'custom_version', CustomVersionAction)
        self.parser.add_argument('--version', action='custom_version')
        self.subparsers = self.parser.add_subparsers(help='AnetAccel utilities aimed to help with everything you need')
        self.COMMANDS = {}
        self.COMMANDS.update(type(self).PLATFORM_COMMANDS)

        try:
            # If sdk_client is importable - add its commands to this tool
            from anet_accel_sdk_client.tools.cmd_utils.main import ClientCommands
            self.COMMANDS.update(ClientCommands.SDK_COMMANDS)
        except ImportError:
            pass

    @staticmethod
    def _get_description():
        return 'AnetAccel Platform SW v{} command line utilities'.format(anet_accel_platform.__version__)

    @staticmethod
    def _get_generic_description():
        return 'AnetAccel Command Line Utility'

    def run(self):
        argv = sys.argv[1:]
        return self._run(argv)

    # Dependency injection for testing
    def _run(self, argv):
        self.COMMANDS['help'] = ('show the list of commands', Helper(self.COMMANDS))

        # Create the commands and let them set the arguments
        commands = {}
        for command_name, (help_, command_class) in self.COMMANDS.items():
            commands[command_name] = command_class(self.subparsers.add_parser(command_name, help=help_))

        argcomplete.autocomplete(self.parser)
        # AnetAccelRtCliUtil commands are parsed by anet_accel_rtcli:
        # * argv from after the command name are forwarded to anet_accel_rtcli.
        # * E.g. calling `anet_accel udp-limiter arg1 arg2` will result in the call `commands['udp-limiter'].run(['arg1', 'arg2'])`.
        #   Inturn, this will create the process `anet_accel_rtcli udp-rate-limiter arg1 arg2` (via the UDPRateLimiterCLI class).
        # In order to support this, we first check if the first argument in argv is the name of a AnetAccelRtCliUtil class.
        # If so, we'll pass the arguments to the AnetAccelRtCliUtil, otherwise we parse with argparse as usual.
        if len(argv) == 0:
            self.parser.print_help()
            return self.INVALID_COMMAND_EXIT_CODE

        command_name = argv[0]
        if (command_name in commands) and isinstance(commands[command_name], AnetAccelRtCliUtil):
            # AnetAccelRtCliUtil just passes the rest of the argv to anet_accel_rtcli
            try:
                return commands[command_name].run(argv[1:])
            except AnetAccelRtCliUtilError as e:
                print('\n' + str(e))
                return

        # This isn't a AnetAccelRtCliUtil commnad, parse with argparse
        args = self.parser.parse_args(argv)
        # Due to a bug in Python's handling of subparsers, we cannot require a sub-command using argparse. A manual
        # check is performed here so we can print out a proper message. (https://bugs.python.org/issue9253)
        if not vars(args):
            self.parser.print_help()
            return self.INVALID_COMMAND_EXIT_CODE

        # The commands themself, set the default func.
        return args.func(args)


def main():
    a = PlatformCommands()
    return a.run()


if __name__ == '__main__':
    main()
