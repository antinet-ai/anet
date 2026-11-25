# SPDX-License-Identifier: Apache-2.0

import argparse
import typing

from anet_rack_llm.collect_env import main as collect_env_main
from anet_rack_llm.entrypoints.cli.types import CLISubcommand

if typing.TYPE_CHECKING:
    from anet_rack_llm.utils.argparse_utils import FlexibleArgumentParser
else:
    FlexibleArgumentParser = argparse.ArgumentParser


class CollectEnvSubcommand(CLISubcommand):
    """The `collect-env` subcommand for the AnetRackLlm CLI."""

    name = "collect-env"

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        """Collect information about the environment."""
        collect_env_main()

    def subparser_init(
        self, subparsers: argparse._SubParsersAction
    ) -> FlexibleArgumentParser:
        return subparsers.add_parser(
            "collect-env",
            help="Start collecting environment information.",
            description="Start collecting environment information.",
            usage="anet-rack-llm collect-env",
        )


def cmd_init() -> list[CLISubcommand]:
    return [CollectEnvSubcommand()]
