# SPDX-License-Identifier: Apache-2.0
"""Route the raw llama.cpp inference tools through the packaged SSD backend."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inferssd import cli
from inferssd.app import compat
from inferssd.launch import weight_budget

INFERENCE_TOOLS = {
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


@pytest.fixture
def windows_package(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "host_platform", lambda: "windows")
    monkeypatch.setattr(compat, "host_platform", lambda: "windows")
    monkeypatch.setenv("INFERSSD_RESOURCES", str(tmp_path / "engine-resources.json"))
    monkeypatch.delenv("INFERSSD_LLAMA_DIR", raising=False)
    monkeypatch.setattr(
        weight_budget, "physical_memory", lambda: weight_budget.PhysicalMemory(32 << 30, 8 << 30)
    )
    stock = tmp_path / "llama.cpp"
    stock.mkdir()
    (stock / "llama.exe").touch()
    streaming = tmp_path / "llama-ssd"
    streaming.mkdir()
    for tool in set(INFERENCE_TOOLS.values()):
        (streaming / ("llama-" + tool + ".exe")).touch()
    execute = Mock(return_value=SimpleNamespace(returncode=7))
    monkeypatch.setattr(compat.subprocess, "run", execute)
    return SimpleNamespace(stock=stock, streaming=streaming, execute=execute)


@pytest.mark.parametrize("tool,binary", INFERENCE_TOOLS.items())
def test_all_raw_inference_tools_use_ssd(windows_package, tool, binary):
    # The arguments stay in the same order, including their boundaries, for
    # upstream parsing and Hugging Face downloads.
    args = ["-hf", "owner/model", "-hff", "variant/model weights.gguf"]

    assert cli.main(["llama", tool, *args]) == 7

    command = windows_package.execute.call_args.args[0]
    env = windows_package.execute.call_args.kwargs["env"]
    assert command[0] == str(windows_package.streaming / ("llama-" + binary + ".exe"))
    assert command[1:] == args
    assert env[compat.SSD_WEIGHT_BUDGET_ENV] == str(6 << 30)


@pytest.mark.parametrize(
    "context",
    [
        ["-c", "16384"],
        ["--ctx-size", "0"],
        ["--ctx_size", "2048"],
        ["--kv-unified-per-slot", "8192"],
        ["--models-preset", "preset.ini"],
    ],
)
def test_raw_context_options_are_preserved(windows_package, context):
    args = [*context, "-m", "model.gguf"]
    assert cli.main(["llama", "serve", *args]) == 7
    assert windows_package.execute.call_args.args[0][1:] == args


@pytest.mark.parametrize("name", ["LLAMA_ARG_CTX_SIZE", "LLAMA_ARG_KV_UNIFIED_PER_SLOT"])
def test_raw_context_environment_is_preserved(windows_package, monkeypatch, name):
    monkeypatch.setenv(name, "16384")
    assert cli.main(["llama", "server", "-m", "model.gguf"]) == 7
    assert windows_package.execute.call_args.args[0][1:] == ["-m", "model.gguf"]
    assert windows_package.execute.call_args.kwargs["env"][name] == "16384"


@pytest.mark.parametrize(
    "args", [[], ["help", "all"], ["--version"], ["serve", "--help"], ["get", "-hf", "org/model"]]
)
def test_non_inference_commands_keep_stock_runtime(windows_package, args):
    assert cli.main(["llama", *args]) == 7
    assert windows_package.execute.call_args.args[0] == [
        str(windows_package.stock / "llama.exe"),
        *args,
    ]


def test_help_used_as_prompt_cannot_disable_streaming(windows_package):
    args = ["-m", "model.gguf", "-p", "--help"]
    assert cli.main(["llama", "cli", *args]) == 7
    assert windows_package.execute.call_args.args[0] == [
        str(windows_package.streaming / "llama-cli.exe"),
        *args,
    ]


@pytest.mark.parametrize("name", ["Serve", "--serve", "-m", "future-weight-tool"])
def test_unrecognized_tools_cannot_dispatch_stock_inference(windows_package, capsys, name):
    with pytest.raises(SystemExit) as exc:
        cli.main(["llama", name])
    assert exc.value.code == 2
    windows_package.execute.assert_not_called()
    assert "unknown or unsupported llama.cpp command" in capsys.readouterr().err


def test_missing_ssd_tool_fails_closed_even_with_stock_override(
    windows_package, monkeypatch, capsys
):
    (windows_package.streaming / "llama-tts.exe").unlink()
    monkeypatch.setenv("INFERSSD_LLAMA_DIR", str(windows_package.stock))
    (windows_package.stock / "llama-tts.exe").touch()
    with pytest.raises(SystemExit) as exc:
        cli.main(["llama", "tts", "-m", "model.gguf"])
    assert exc.value.code == 2
    windows_package.execute.assert_not_called()
    assert "llama-ssd/llama-tts" in capsys.readouterr().err
