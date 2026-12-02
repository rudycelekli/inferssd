# SPDX-License-Identifier: Apache-2.0
"""Run the platform's packaged llama.cpp tools with their own model and argument handling."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from inferssd.app import catalog
from inferssd.app.hub import download
from inferssd.configuration.settings import host_platform
from inferssd.launch.resources import data_directory, executable, installed_resources

SSD_WEIGHT_BUDGET_ENV = "INFERSSD_SSD_WEIGHT_BUDGET_BYTES"
SSD_TOOLS = {
    "batched-bench": "batched-bench",
    "bench": "bench",
    "cli": "cli",
    "client": "cli",
    "complete": "completion",
    "completion": "completion",
    "cvector-generator": "cvector-generator",
    "imatrix": "imatrix",
    "mtmd-cli": "mtmd-cli",
    "mtmd-debug": "mtmd-debug",
    "perplexity": "perplexity",
    "serve": "server",
    "server": "server",
    "tts": "tts",
}


def directory(resources: Optional[Path] = None) -> Optional[Path]:
    configured = os.environ.get("INFERSSD_LLAMA_DIR")
    if configured:
        root = Path(configured).expanduser().resolve()
    else:
        root = (resources or installed_resources()).resolve().parent / "llama.cpp"
    if (root / executable(host_platform(), "llama")).is_file():
        return root
    if configured:
        raise ValueError("INFERSSD_LLAMA_DIR must contain the official llama executable")
    return None


def ssd_directory(resources: Optional[Path] = None, tool: Optional[str] = None) -> Optional[Path]:
    root = (resources or installed_resources()).resolve().parent / "llama-ssd"
    names = SSD_TOOLS.values() if tool is None else (SSD_TOOLS.get(tool),)
    if any(
        name and (root / executable(host_platform(), "llama-" + name)).is_file() for name in names
    ):
        return root
    return None


def ssd_settings_requested(args: argparse.Namespace) -> bool:
    return bool(
        args.settings
        or args.overrides
        or args.machine
        or args.reprofile
        or args.prompt_cache_mib is not None
        or args.layer_events
    )


def catalog_checkpoint(args: argparse.Namespace) -> Optional[catalog.Model]:
    repo, _, quant = (args.hf_repo or "").partition(":")
    if args.hf_file or args.no_ssd_experts:
        return None
    if args.command == "serve" and (args.embedding or args.rerank):
        return None
    return next(
        (
            model
            for model in catalog.MODELS
            if model.repo == repo and (not quant or model.quantization.lower() == quant.lower())
        ),
        None,
    )


def select(args: argparse.Namespace, resources: Path) -> Optional[Path]:
    if args.runtime == "ssd":
        return None
    tuned = ssd_settings_requested(args)
    if args.runtime == "llama.cpp" and tuned:
        raise ValueError("SSD settings require --runtime ssd")
    if args.runtime == "auto" and (tuned or catalog_checkpoint(args) is not None):
        return None
    path = directory(resources)
    if path is None and args.runtime == "llama.cpp":
        raise ValueError("install a package with llama.cpp or set INFERSSD_LLAMA_DIR")
    return path


def run_tool(
    root: Path,
    arguments: Sequence[str],
    model_dir: Optional[Path] = None,
    *,
    weight_budget_bytes: Optional[int] = None,
) -> int:
    """Preserve the terminal, argument boundaries, process status and upstream help."""
    platform = host_platform()
    args = list(arguments)
    command = root / executable(platform, "llama")
    if weight_budget_bytes is not None:
        name = SSD_TOOLS.get(args[0]) if args else None
        if name is None:
            raise ValueError("this llama.cpp tool does not support InferSSD streaming")
        command = root / executable(platform, "llama-" + name)
        if not command.is_file():
            raise ValueError(f"missing InferSSD streaming executable: {command}")
        args.pop(0)
    elif args and args[0] == "update" and not os.environ.get("INFERSSD_LLAMA_DIR"):
        raise ValueError("update the InferSSD package to update its bundled llama.cpp")
    elif args and re.fullmatch(r"[a-z][a-z0-9-]*", args[0]):
        tool = root / executable(platform, "llama-" + args[0])
        if tool.is_file():
            command = tool
            args.pop(0)
    argv = [str(command), *args]
    env = dict(os.environ)
    if model_dir is not None:
        env["HF_HUB_CACHE"] = str(model_dir.expanduser().resolve())
    if weight_budget_bytes is not None:
        env[SSD_WEIGHT_BUDGET_ENV] = str(weight_budget_bytes)
    if platform == "windows":
        return subprocess.run(argv, env=env, check=False).returncode
    os.execve(command, argv, env)


def run_app(
    root: Path,
    args: argparse.Namespace,
    host: str,
    projector: Optional[Path],
    *,
    model: Optional[Path] = None,
    weight_budget_bytes: Optional[int] = None,
) -> int:
    command = [args.command]
    if model is not None:
        command.extend(["-m", str(model)])
    elif args.hf_repo and args.revision is not None:
        models = args.model_dir or data_directory() / "models"
        fetched = download(
            args.hf_repo,
            args.revision,
            models.expanduser().resolve(),
            filename=args.hf_file or "",
            auto_projector=projector is None and not args.no_mmproj,
        )
        command.extend(["-m", str(fetched.model)])
        projector = projector or fetched.projector
    elif args.hf_repo:
        command.extend(["-hf", args.hf_repo])
        if args.hf_file:
            command.extend(["-hff", args.hf_file])
    else:
        command.extend(["-m", str(args.model.expanduser().resolve(strict=True))])
    if projector is not None:
        command.extend(["--mmproj", str(projector)])
    elif args.no_mmproj:
        command.append("--no-mmproj")
    for shard in args.shards:
        command.extend(["--shard", shard])
    if weight_budget_bytes is not None:
        command.extend(["--fit", "off", "-ngl", "0", "--no-warmup"])
        if args.context is None:
            command.extend(["-c", "2048"])
    for field, option in (
        ("context", "-c"),
        ("main_gpu", "--main-gpu"),
        ("split_mode", "--split-mode"),
        ("tensor_split", "--tensor-split"),
    ):
        value = getattr(args, field)
        if value is not None:
            command.extend([option, str(value)])
    if args.main_gpu is not None and args.split_mode is None:
        command.extend(["--split-mode", "none"])
    if args.command == "serve":
        command.extend(["--host", host, "--port", str(args.port)])
        if args.embedding:
            command.append("--embedding")
        elif args.rerank:
            command.append("--reranking")
    else:
        command.extend(["-n", str(args.max_tokens)])
        if args.prompt is not None:
            command.extend(["-p", args.prompt, "--single-turn"])
    if weight_budget_bytes is not None:
        return run_tool(root, command, args.model_dir, weight_budget_bytes=weight_budget_bytes)
    return run_tool(root, command, args.model_dir)
