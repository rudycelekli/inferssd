"""The inferssd command: serve, cli and profile."""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Sequence
from typing import Optional

from inferssd.app import compat
from inferssd.app.command import MIB, MIN_SSD_WEIGHT_BUDGET_MIB, SSD_PLATFORMS, ssd_weight_budget
from inferssd.app.command import add_commands as add_app_commands
from inferssd.app.command import run as run_app
from inferssd.configuration.settings import host_platform
from inferssd.launch import weight_budget
from inferssd.machine.command import add_command as add_profile_command
from inferssd.machine.command import run as run_profile
from inferssd.version import line, report

RAW_UTILITY_COMMANDS = {
    "--credits",
    "--help",
    "--licenses",
    "--version",
    "connect",
    "credits",
    "download",
    "export-lora",
    "fit-params",
    "get",
    "gguf-split",
    "help",
    "licenses",
    "quantize",
    "results",
    "tokenize",
    "update",
    "version",
}
RAW_INFORMATION_FLAGS = {
    "--cache-list",
    "--completion-bash",
    "--help",
    "--list-devices",
    "--usage",
    "--version",
    "-cl",
    "-h",
}


def utf8_output() -> None:
    """Write UTF-8 on Windows too, where the console code page may be a legacy one (GBK)."""
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, io.TextIOWrapper):
                stream.reconfigure(encoding="utf-8")


def run_llama(arguments: Sequence[str]) -> int:
    """Dispatch only known inference commands to the packaged CPU streaming tools."""
    if arguments and host_platform() in SSD_PLATFORMS:
        tool, *options = arguments
        binary = compat.SSD_TOOLS.get(tool)
        if binary is not None:
            # A flag as a value, such as a prompt reading "--help", must not send
            # an inference call to the stock runtime.
            information_only = len(options) == 1 and options[0] in RAW_INFORMATION_FLAGS
            if not information_only:
                root = compat.ssd_directory(tool=tool)
                if root is None:
                    raise ValueError(f"install a package with llama-ssd/llama-{binary} for {tool}")
                memory = weight_budget.physical_memory()
                budget = ssd_weight_budget(memory.available_bytes)
                if budget < MIN_SSD_WEIGHT_BUDGET_MIB * MIB:
                    raise ValueError(
                        "insufficient available RAM for the minimum InferSSD SSD weight buffer"
                    )
                print(
                    "InferSSD SSD streaming (CPU): "
                    f"weight_budget_bytes={budget}, "
                    f"physical_available_bytes={memory.available_bytes}, "
                    f"physical_total_bytes={memory.total_bytes}",
                    file=sys.stderr,
                )
                return compat.run_tool(root, arguments, weight_budget_bytes=budget)
        elif tool not in RAW_UTILITY_COMMANDS:
            # The pinned dispatcher has no implicit inference command. Do not
            # forward unknown names or top-level model flags to a stock runtime.
            raise ValueError(f"unknown or unsupported llama.cpp command {tool!r}; use llama help")
    root = compat.directory()
    if root is None:
        raise ValueError("install a package with llama.cpp or set INFERSSD_LLAMA_DIR")
    return compat.run_tool(root, arguments)


def main(argv: Optional[Sequence[str]] = None) -> int:
    utf8_output()
    arguments = list(sys.argv[1:] if argv is None else argv)
    # The version, before any command: a line for people, or with --json every field for the app.
    if arguments and arguments[0] == "--version" and set(arguments[1:]) <= {"--json"}:
        value = report()
        print(json.dumps(value) if "--json" in arguments else line(value))
        return 0
    parser = argparse.ArgumentParser(description="Run large GGUF models from SSD")
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the version and exit; --json gives every field",
    )
    parser.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    add_app_commands(commands)
    add_profile_command(commands)
    commands.add_parser("llama", help="run llama.cpp with its full upstream arguments")
    if arguments[:1] == ["llama"]:
        try:
            return run_llama(arguments[1:])
        except KeyboardInterrupt:
            return 130
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(2, f"inferssd: {error}\n")
    args = parser.parse_args(arguments)
    if args.command == "profile":
        try:
            return run_profile(args)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
    try:
        return run_app(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"inferssd: {error}\n")
