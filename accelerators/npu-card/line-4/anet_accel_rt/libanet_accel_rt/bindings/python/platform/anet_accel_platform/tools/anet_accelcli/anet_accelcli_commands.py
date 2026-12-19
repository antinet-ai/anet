import os
import pathlib
import subprocess
import sys

import importlib.util

import anet_accel_platform
from anet_accel_platform.tools.anet_accelcli.base_utils import AnetAccelRtCliUtil

"""
    AnetAccelRTCLI matching commands in AnetAccel-CLI tool.
"""


class BenchmarkCommandCLI(AnetAccelRtCliUtil):
    def __init__(self, parser):
        super().__init__(parser, 'benchmark')


class FWConfigCommandCLI(AnetAccelRtCliUtil):
    """CLI tool for changing the FW configuration (User Config)"""

    def __init__(self, parser):
        super().__init__(parser, 'fw-config')


class BoardConfigCommandCLI(AnetAccelRtCliUtil):
    """CLI tool for changing the FW configuration (Board Config)"""

    def __init__(self, parser):
        super().__init__(parser, 'board-config')


class ScanCommandCLI(AnetAccelRtCliUtil):
    def __init__(self, parser):
        super().__init__(parser, 'scan')


class ControlCommandCLI(AnetAccelRtCliUtil):
    def __init__(self, parser):
        super().__init__(parser, 'fw-control')


class LoggerCommandCLI(AnetAccelRtCliUtil):
    def __init__(self, parser):
        super().__init__(parser, 'fw-logger')


class MeasurePowerCommandCLI(AnetAccelRtCliUtil):
    def __init__(self, parser):
        super().__init__(parser, 'measure-power')


class RunCommandCLI(AnetAccelRtCliUtil):
    def __init__(self, parser):
        super().__init__(parser, 'run')


class SensorConfigCommandCLI(AnetAccelRtCliUtil):
    def __init__(self, parser):
        super().__init__(parser, 'sensor-config')


class FWUpdaterCLI(AnetAccelRtCliUtil):
    """Cli tool for firmware updates"""

    def __init__(self, parser):
        super().__init__(parser, 'fw-update')


class SSBUpdaterCLI(AnetAccelRtCliUtil):
    """Cli tool for second stage boot updates"""

    def __init__(self, parser):
        super().__init__(parser, 'ssb-update')


class UDPRateLimiterCLI(AnetAccelRtCliUtil):
    """CLI tool for UDP rate limitation."""

    def __init__(self, parser):
        super().__init__(parser, 'udp-rate-limiter')


class TutorialRequired(Exception):
    pass


class TutorialRunnerCLI():
    TUTORIALS_DIR = os.path.join(pathlib.Path(anet_accel_platform.__file__).parent.parent, 'anet_accel_tutorials/notebooks/')
    TUTORIALS_REQUIREMENTS = ["jupyter"]
    ERROR_MSG = """
    Jupyter or one of its dependencies are not installed in this Python environment. These packages
    are not mandatory for pyAnetAccelRT itself, but they are required in order to run the Python API tutorial
    notebooks. Please run the following command to install the missing Python packages: 
    """

    def __init__(self, parser):
        parser.add_argument('--ip', type=str, default=None, help='the ip parameter passed to jupyter-notebook.')
        parser.add_argument('--port', type=str, default=None, help='the port parameter passed to jupyter-notebook.')
        parser.set_defaults(func=self.run)

    def _check_requirements(self):
        missing_pkgs = []
        for req in self.TUTORIALS_REQUIREMENTS:
            if importlib.util.find_spec(req) is None:
                missing_pkgs.append(req)

        if missing_pkgs:
            sys.tracebacklimit = 0
            raise TutorialRequired(f"\n{self.ERROR_MSG}\n    {'; '.join([f'pip install {pkg}' for pkg in missing_pkgs])}")

    def run(self, args):
        self._check_requirements()
        exec_string = f'jupyter-notebook {self.TUTORIALS_DIR}'
        if args.ip is not None:
            exec_string += f" --ip={args.ip}"

        if args.port is not None:
            exec_string += f" --port={args.port}"

        return subprocess.run(
            exec_string,
            shell=True,
            check=True,
            env=os.environ.copy(),
        )


class ParseHEFCommandCLI(AnetAccelRtCliUtil):
    def __init__(self, parser):
        super().__init__(parser, 'parse-hef')


class MonitorCommandCLI(AnetAccelRtCliUtil):
    def __init__(self, parser):
        super().__init__(parser, 'monitor')
