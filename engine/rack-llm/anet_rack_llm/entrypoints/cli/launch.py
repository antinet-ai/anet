# SPDX-License-Identifier: Apache-2.0

import argparse
import inspect

import uvloop

from anet_rack_llm.entrypoints.cli.types import CLISubcommand
from anet_rack_llm.entrypoints.common.cli_args import (
    make_arg_parser,
    validate_parsed_serve_args,
)
from anet_rack_llm.entrypoints.common.startup import ANET_RACK_LLM_SUBCMD_PARSER_EPILOG
from anet_rack_llm.entrypoints.launchers.render.entry import run_launch_fastapi
from anet_rack_llm.logger import init_logger
from anet_rack_llm.utils.argparse_utils import FlexibleArgumentParser
from anet_rack_llm.verified_model import create_verified_model_view_from_environment

logger = init_logger(__name__)

DESCRIPTION = "Launch individual AnetRackLlm components."


class LaunchSubcommandBase(CLISubcommand):
    """The base class of subcommands for `anet-rack-llm launch`."""

    help: str

    @classmethod
    def add_cli_args(cls, parser: FlexibleArgumentParser) -> None:
        """Add the CLI arguments to the parser.

        By default, uses the subcommand's docstring as the description and adds
        the standard AnetRackLlm serving arguments.
        Subclasses can override to add component-specific arguments.
        """
        if cls.__doc__:
            parser.description = inspect.cleandoc(cls.__doc__)
        make_arg_parser(parser)

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        raise NotImplementedError


class RenderSubcommand(LaunchSubcommandBase):
    """`anet-rack-llm launch render` starts a GPU-less rendering server for preprocessing
    and postprocessing only.

    ```bash
    anet-rack-llm launch render --uds /run/anet/render.sock
    ```

    This command reuses the standard serving parser, so model, frontend,
    networking, and related CLI options follow the same conventions as
    [`anet-rack-llm serve`]((link removed)).
    """

    name = "render"
    help = "Launch a GPU-less rendering server (preprocessing and postprocessing only)."

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        uvloop.run(run_launch_fastapi(args))


class LaunchSubcommand(CLISubcommand):
    """The `launch` subcommand for the AnetRackLlm CLI.

    Uses nested sub-subcommands so each component can define its own
    arguments independently (e.g. ``anet-rack-llm launch render``).
    """

    name = "launch"

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        # As for `serve`, the model is the verified view of anet's descriptors.
        args.model = str(create_verified_model_view_from_environment())
        args.launch_command(args)

    def validate(self, args: argparse.Namespace) -> None:
        validate_parsed_serve_args(args)

    def subparser_init(
        self, subparsers: argparse._SubParsersAction
    ) -> FlexibleArgumentParser:
        launch_parser = subparsers.add_parser(
            self.name,
            help=DESCRIPTION,
            description=DESCRIPTION,
            usage=f"anet_rack_llm {self.name} <component> [options]",
        )
        launch_subparsers = launch_parser.add_subparsers(
            required=True, dest="launch_component"
        )

        for cmd_cls in LaunchSubcommandBase.__subclasses__():
            cmd_subparser = launch_subparsers.add_parser(
                cmd_cls.name,
                help=cmd_cls.help,
                usage=f"anet_rack_llm {self.name} {cmd_cls.name} [options]",
            )
            cmd_subparser.set_defaults(launch_command=cmd_cls.cmd)
            cmd_cls.add_cli_args(cmd_subparser)
            cmd_subparser.epilog = ANET_RACK_LLM_SUBCMD_PARSER_EPILOG.format(
                subcmd=f"{self.name} {cmd_cls.name}"
            )

        return launch_parser


def cmd_init() -> list[CLISubcommand]:
    return [LaunchSubcommand()]
