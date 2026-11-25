# SPDX-License-Identifier: Apache-2.0
"""The CLI entrypoints of AnetRackLlm.

Note that all future modules must be lazily loaded within main
to avoid certain eager import breakage."""

import importlib.metadata

from anet_rack_llm.logger import configure_logging_from_args, init_logger

logger = init_logger(__name__)


def main():
    import anet_rack_llm.entrypoints.cli.collect_env
    import anet_rack_llm.entrypoints.cli.launch
    import anet_rack_llm.entrypoints.cli.serve
    from anet_rack_llm.entrypoints.common.startup import ANET_RACK_LLM_SUBCMD_PARSER_EPILOG, cli_env_setup
    from anet_rack_llm.utils.argparse_utils import FlexibleArgumentParser

    CMD_MODULES = [
        anet_rack_llm.entrypoints.cli.serve,
        anet_rack_llm.entrypoints.cli.launch,
        anet_rack_llm.entrypoints.cli.collect_env,
    ]

    cli_env_setup()

    parser = FlexibleArgumentParser(
        description="AnetRackLlm CLI",
        epilog=ANET_RACK_LLM_SUBCMD_PARSER_EPILOG.format(subcmd="[subcommand]"),
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=importlib.metadata.version("anet_rack_llm"),
    )
    subparsers = parser.add_subparsers(required=False, dest="subparser")
    cmds = {}
    for cmd_module in CMD_MODULES:
        for cmd in cmd_module.cmd_init():
            cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)
            cmds[cmd.name] = cmd
    args = parser.parse_args()
    if args.subparser in cmds:
        cmd = cmds[args.subparser]
        configure_logging_from_args(args)
        cmd.validate(args)

    if hasattr(args, "dispatch_function"):
        args.dispatch_function(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
