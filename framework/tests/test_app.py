# SPDX-License-Identifier: Apache-2.0
"""Download, CLI-to-owned-runtime and terminal lifecycle contracts without weights."""

from __future__ import annotations

import errno
import io
import json
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inferssd.app import chat, command, compat, hub
from inferssd.cli import main
from inferssd.engine import command as engine_command
from inferssd.launch import weight_budget
from inferssd.platform.policy import Policy


def test_tested_quantizations_and_shards():
    files = [f"UD-Q4_K_XL/Muse-UD-Q4_K_XL-{n:05}-of-00002.gguf" for n in (1, 2)]
    names = files + ["Q8_0/Muse-Q8_0.gguf", "Muse-Q4_K_M.gguf"]
    assert hub.select_files(names, default_quant=hub.MODELS[list(hub.MODELS)[1]]) == files
    assert hub.select_files(names) == ["Muse-Q4_K_M.gguf"]
    assert hub.select_files(names, "ud-q4_k_xl") == files
    assert hub.select_files(names, "q8_0", filename=files[1]) == files
    with pytest.raises(ValueError, match="incomplete"):
        hub.select_files(files[:1], "UD-Q4_K_XL")
    assert hub.selection("other/model:Q4_K_M") == ("other/model", "Q4_K_M")
    assert hub.selection("other/model") == ("other/model", "")
    with pytest.raises(ValueError, match="owner/name"):
        hub.selection("../model")
    with pytest.raises(ValueError, match="unsafe"):
        hub.select_files(["../model-Q8_0.gguf"], "Q8_0")


def test_new_models_use_complete_quant_tokens_and_ignore_projectors():
    flash = "bartowski/Qwen3.8-Flash-Next-GGUF"
    gemma = "google/gemma-4-E4B-it-qat-q4_0-gguf"
    assert hub.MODELS[flash] == "IQ4_XS"
    assert hub.MODELS[gemma] == "Q4_0"
    model = "gemma-4-E4B_q4_0-it.gguf"
    assert hub.select_files([model, "gemma-4-E4B-it-mmproj.gguf"], "Q4_0") == [model]
    with pytest.raises(ValueError, match="no Q4_0"):
        hub.select_files(["Q4_0/gemma-4-E4B-Q4_0_4_8.gguf"], "Q4_0")


@pytest.mark.parametrize("name", ["NUL.gguf", ".. /model.gguf", "shards /model.gguf"])
def test_download_rejects_paths_windows_can_reinterpret(name, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ValueError, match="cannot be stored on Windows"):
        hub.select_files([name], filename=name)


@pytest.fixture
def fake_hub(monkeypatch):
    names = [f"Model-Q8_0-{n:05}-of-00002.gguf" for n in (1, 2)]
    info = SimpleNamespace(
        sha="a" * 40,
        siblings=[SimpleNamespace(rfilename=name, size=4) for name in names],
    )
    api = Mock()
    api.model_info.return_value = info

    def fetch(**kwargs):
        for name in kwargs["allow_patterns"]:
            (kwargs["local_dir"] / name).write_bytes(b"GGUF")

    snapshot = Mock(side_effect=fetch)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            HfApi=lambda: api,
            snapshot_download=snapshot,
        ),
    )
    monkeypatch.setattr(hub.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * 1024**3))
    return api, snapshot


def test_download_pins_revision_and_reuses_local_files(tmp_path, fake_hub, monkeypatch):
    api, snapshot = fake_hub
    repo = next(iter(hub.MODELS))
    first = hub.download(repo, "main", tmp_path).model
    assert first.name.endswith("00001-of-00002.gguf")
    assert first.read_bytes() == b"GGUF"
    assert snapshot.call_args.kwargs["revision"] == "a" * 40
    assert len(snapshot.call_args.kwargs["allow_patterns"]) == 2
    monkeypatch.setattr(hub.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    assert hub.download(repo, "main", tmp_path).model == first  # no extra disk needed
    first.unlink()
    with pytest.raises(ValueError, match="not enough SSD"):
        hub.download(repo, "main", tmp_path)
    assert snapshot.call_count == 2
    api.model_info.assert_called_with(repo, revision="main", files_metadata=True)


def test_a_new_commit_keeps_the_model_directory(tmp_path, fake_hub):
    api, _ = fake_hub
    repo = next(iter(hub.MODELS))
    first = hub.download(repo, "main", tmp_path)
    api.model_info.return_value.sha = "b" * 40
    assert hub.download(repo, "main", tmp_path) == first


@pytest.mark.parametrize("commit", [None, 123, "main", "../invalid"])
def test_download_requires_a_commit_string(tmp_path, fake_hub, commit):
    api, snapshot = fake_hub
    api.model_info.return_value.sha = commit
    with pytest.raises(ValueError, match="pinned commit"):
        hub.download(next(iter(hub.MODELS)), "main", tmp_path)
    snapshot.assert_not_called()


def test_download_never_launches_with_partial_shards(tmp_path, fake_hub):
    _, snapshot = fake_hub
    snapshot.side_effect = lambda **_: None
    with pytest.raises(ValueError, match="download incomplete"):
        hub.download(next(iter(hub.MODELS)), "main", tmp_path)


def test_projector_follows_the_selected_model_and_can_be_disabled(tmp_path, fake_hub):
    api, snapshot = fake_hub
    names = ["variant/Model-Q8_0.gguf", "variant/mmproj-Q8_0.gguf", "mmproj-F16.gguf"]
    api.model_info.return_value.siblings = [SimpleNamespace(rfilename=n, size=4) for n in names]

    def fetch(**kwargs):
        for name in kwargs["allow_patterns"]:
            target = kwargs["local_dir"] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"GGUF")

    snapshot.side_effect = fetch
    downloaded = hub.download("example/model", "refs/pr/2", tmp_path)
    assert downloaded.projector == downloaded.model.with_name("mmproj-Q8_0.gguf")
    assert snapshot.call_args.kwargs["allow_patterns"] == names[:2]
    assert hub.download("example/model", "main", tmp_path, auto_projector=False).projector is None
    assert snapshot.call_args.kwargs["allow_patterns"] == names[:1]


@pytest.fixture
def ready_app(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERSSD_HOME", str(tmp_path))
    resources = tmp_path / "engine.json"
    resources.write_text("{}")
    monkeypatch.setenv("INFERSSD_RESOURCES", str(resources))
    binary = tmp_path / "server"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    monkeypatch.setattr(
        command,
        "read_resources",
        lambda _: SimpleNamespace(
            binary=str(binary),
            templates=(),
            platform="darwin",
        ),
    )
    monkeypatch.setattr(command, "physical_memory", lambda: 48 << 30)
    monkeypatch.setattr(
        weight_budget, "physical_memory", lambda: weight_budget.PhysicalMemory(48 << 30, 24 << 30)
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    return model


def test_serve_reuses_owned_launch_and_policy(ready_app, monkeypatch):
    launch = Mock(return_value=0)
    monkeypatch.setattr(command.typed_command, "run", launch)
    assert (
        main(
            [
                "serve",
                "-m",
                str(ready_app),
                "--port",
                "8181",
                "--split-mode",
                "layer",
                "--tensor-split",
                "1,2",
            ]
        )
        == 0
    )
    args = launch.call_args.args[0]
    assert args.execute and args.model == ready_app
    assert args.port == 8181 and args.host == "127.0.0.1"
    assert args.split_mode == "layer" and args.tensor_split == "1,2"
    policy = json.loads(args.runtime_policy.read_text())
    assert policy["memory_budget_bytes"] == 48 << 30
    assert "host_reserve_bytes" not in policy and "runtime_seconds" not in policy
    assert not args.output_dir.exists()  # owned runtime reserves it


def test_serve_listens_on_the_given_host(ready_app, monkeypatch, capsys):
    launch = Mock(return_value=0)
    monkeypatch.setattr(command.typed_command, "run", launch)
    assert main(["serve", "-m", str(ready_app), "--host", "0.0.0.0"]) == 0
    assert launch.call_args.args[0].host == "0.0.0.0"
    assert "http://127.0.0.1:8080/v1" in capsys.readouterr().err


def test_a_host_that_is_not_an_ipv4_address_fails_before_download(ready_app, monkeypatch):
    download = Mock()
    monkeypatch.setattr(command, "download", download)
    with pytest.raises(SystemExit):
        main(["serve", "-hf", next(iter(hub.MODELS)), "--host", "localhost"])
    download.assert_not_called()


def test_hf_and_chat_share_owned_launch(ready_app, monkeypatch):
    download = Mock(return_value=hub.Download(ready_app))
    monkeypatch.setattr(command, "download", download)
    monkeypatch.setattr(chat, "chat", Mock(return_value=0))

    def launch(args, inputs, *, session):
        assert args.model == ready_app
        assert inputs.mode == "server"
        return session()

    monkeypatch.setattr(engine_command, "run_native", launch)
    repo = "example/model:q5_k_m"
    assert main(["cli", "-hf", repo, "-p", "Hello", "-n", "20"]) == 0
    download.assert_called_once()
    chat.chat.assert_called_once_with(8080, "Hello", 20)


def test_serve_passes_the_hub_file_and_projector_to_the_owned_launch(ready_app, monkeypatch):
    projector = ready_app.with_name("mmproj.gguf")
    projector.write_bytes(b"GGUF")
    download = Mock(return_value=hub.Download(ready_app, projector))
    launch = Mock(return_value=0)
    monkeypatch.setattr(command, "download", download)
    monkeypatch.setattr(command.typed_command, "run", launch)
    assert main(["serve", "-hfr", "other/model", "-hff", "a/model.gguf", "--no-ssd-experts"]) == 0
    assert download.call_args.kwargs == {"filename": "a/model.gguf", "auto_projector": True}
    assert launch.call_args.args[0].mmproj == projector
    assert launch.call_args.args[0].no_ssd_experts


@pytest.mark.parametrize("flag", ["--embedding", "--reranking"])
def test_serve_forwards_the_requested_api_mode(ready_app, monkeypatch, flag):
    launch = Mock(return_value=0)
    monkeypatch.setattr(command.typed_command, "run", launch)
    assert main(["serve", "-m", str(ready_app), flag]) == 0
    assert command.typed_command.inputs(launch.call_args.args[0]).extra == (flag,)


@pytest.fixture
def packaged_llama(ready_app, monkeypatch):
    monkeypatch.delenv("INFERSSD_LLAMA_DIR", raising=False)
    root = ready_app.parent / "llama.cpp"
    root.mkdir()
    (root / "llama").touch()
    return root


def test_generic_hf_model_is_resolved_once_before_resident_serve(packaged_llama, monkeypatch):
    run = Mock(return_value=0)
    model = packaged_llama.parent / "model.gguf"
    download = Mock(return_value=hub.Download(model))
    monkeypatch.setattr(compat, "run_tool", run)
    monkeypatch.setattr(command, "download", download)
    assert (
        main(
            [
                "serve",
                "-hf",
                "owner/model:q8_0",
                "-hff",
                "sub dir/model.gguf",
                "--embedding",
                "--no-mmproj",
                "--context",
                "512",
            ]
        )
        == 0
    )
    download.assert_called_once()
    assert download.call_args.args[:2] == ("owner/model:q8_0", "main")
    assert download.call_args.kwargs == {"filename": "sub dir/model.gguf", "auto_projector": False}
    assert run.call_args.args == (
        packaged_llama,
        [
            "serve",
            "-m",
            str(model),
            "--no-mmproj",
            "-c",
            "512",
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "--embedding",
        ],
        None,
    )


@pytest.mark.parametrize(("source", "runtime"), [("local", "auto"), ("hub", "llama.cpp")])
def test_ergo_gguf_uses_the_backported_engine_below_the_ram_budget(
    packaged_llama, monkeypatch, capsys, source, runtime
):
    root = packaged_llama.parent
    streaming = root / "llama-ssd"
    streaming.mkdir()
    (streaming / "llama-server").touch()
    model = root / "test.gguf"
    key, architecture = b"general.architecture", b"ergo"
    model.write_bytes(
        struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, len(key))
        + key
        + struct.pack("<IQ", 8, len(architecture))
        + architecture
    )
    run = Mock(return_value=0)
    download = Mock(return_value=hub.Download(model))
    monkeypatch.setattr(compat, "run_tool", run)
    monkeypatch.setattr(command, "download", download)
    selector = ["-m", str(model)] if source == "local" else ["-hf", "owner/ergo-gguf"]

    assert main(["serve", *selector, "--runtime", runtime]) == 0

    assert download.call_count == (source == "hub")
    assert run.call_args.args[0] == streaming
    assert run.call_args.args[1][:3] == ["serve", "-m", str(model)]
    assert run.call_args.kwargs["weight_budget_bytes"] > model.stat().st_size
    assert "architecture=ergo" in capsys.readouterr().err


def test_packaged_llama_routes_known_checkpoints_to_ssd_by_default(packaged_llama, monkeypatch):
    run = Mock(return_value=0)
    launch = Mock(return_value=0)
    download = Mock(return_value=hub.Download(packaged_llama.parent / "model.gguf"))
    monkeypatch.setattr(compat, "run_tool", run)
    monkeypatch.setattr(command, "download", download)
    monkeypatch.setattr(command.typed_command, "run", launch)
    repo = next(iter(hub.MODELS))
    assert main(["serve", "-hf", repo]) == 0
    launch.assert_called_once()
    run.assert_not_called()
    assert main(["serve", "-hf", repo, "--runtime", "llama.cpp"]) == 0
    assert run.call_args.args[0] == packaged_llama


@pytest.mark.parametrize(
    ("platform", "runtime"),
    [("darwin", "auto"), ("windows", "ssd"), ("windows", "llama.cpp")],
)
def test_oversized_split_launches_only_the_streaming_server(
    packaged_llama, monkeypatch, capsys, platform, runtime
):
    root = packaged_llama.parent
    suffix = ".exe" if platform == "windows" else ""
    (packaged_llama / ("llama" + suffix)).touch()
    streaming = root / "llama-ssd"
    streaming.mkdir()
    server = streaming / ("llama-server" + suffix)
    server.touch()
    monkeypatch.setattr(command, "host_platform", lambda: platform)
    monkeypatch.setattr(compat, "host_platform", lambda: platform)
    mib = command.MIB
    model = root / "novel-00001-of-00002.gguf"
    second = root / "novel-00002-of-00002.gguf"
    projector = root / "mmproj.gguf"
    for path, size in ((model, 200 * mib), (second, 350 * mib), (projector, 50 * mib)):
        with path.open("wb") as stream:
            stream.truncate(size)
    monkeypatch.setattr(
        weight_budget, "physical_memory", lambda: weight_budget.PhysicalMemory(1 << 30, 512 * mib)
    )
    download = Mock(return_value=hub.Download(model, projector))
    monkeypatch.setattr(command, "download", download)
    launch = Mock()
    monkeypatch.setattr(command.typed_command, "run", launch)
    capture = Mock(return_value=SimpleNamespace(returncode=0))
    arguments = ["serve", "-hf", "example/model", "--runtime", runtime, "--embedding"]
    if platform == "windows":
        monkeypatch.setattr(compat.subprocess, "run", capture)
        assert main(arguments) == 0
    else:
        capture.side_effect = SystemExit(0)
        monkeypatch.setattr(compat.os, "execve", capture)
        with pytest.raises(SystemExit) as exc:
            main(arguments)
        assert exc.value.code == 0

    download.assert_called_once()
    launch.assert_not_called()
    capture.assert_called_once()
    if platform == "windows":
        argv = capture.call_args.args[0]
        env = capture.call_args.kwargs["env"]
    else:
        executable, argv, env = capture.call_args.args
        assert executable == server
    assert argv[:5] == [str(server), "-m", str(model), "--mmproj", str(projector)]
    assert argv[5:14] == [
        "--fit",
        "off",
        "-ngl",
        "0",
        "--no-warmup",
        "-c",
        "2048",
        "--host",
        "127.0.0.1",
    ]
    assert argv[-1] == "--embedding"
    assert env[compat.SSD_WEIGHT_BUDGET_ENV] == str(256 * mib)
    message = capsys.readouterr().err
    assert f"gguf_bytes={600 * mib}" in message
    assert f"physical_available_bytes={512 * mib}" in message


def test_explicit_weight_cap_uses_streaming_for_a_small_local_model(packaged_llama, monkeypatch):
    root = packaged_llama.parent
    streaming = root / "llama-ssd"
    streaming.mkdir()
    (streaming / "llama-cli").touch()
    execute = Mock(side_effect=SystemExit(0))
    monkeypatch.setattr(compat.os, "execve", execute)
    model = root / "model.gguf"

    with pytest.raises(SystemExit) as exc:
        main(["cli", "-m", str(model), "--ssd-weight-budget-mib", "64", "-p", "hello"])
    assert exc.value.code == 0

    _, argv, env = execute.call_args.args
    assert argv[:3] == [str(streaming / "llama-cli"), "-m", str(model)]
    assert argv[-3:] == ["-p", "hello", "--single-turn"]
    assert env[compat.SSD_WEIGHT_BUDGET_ENV] == str(64 * command.MIB)


def test_auto_counts_local_snapshot_symlink_siblings(packaged_llama, monkeypatch, capsys):
    root = packaged_llama.parent
    streaming = root / "llama-ssd"
    streaming.mkdir()
    (streaming / "llama-server").touch()
    snapshot = root / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    blobs = root / "blobs"
    blobs.mkdir()
    for index, size in ((1, 1 * command.MIB), (2, 5 * command.MIB)):
        blob = blobs / str(index)
        with blob.open("wb") as stream:
            stream.truncate(size)
        try:
            (snapshot / f"model-{index:05d}-of-00002.gguf").symlink_to(blob)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                pytest.skip("this Windows user cannot create symbolic links")
            raise
    model = snapshot / "model-00001-of-00002.gguf"
    monkeypatch.setattr(
        weight_budget,
        "physical_memory",
        lambda: weight_budget.PhysicalMemory(1 << 30, 260 * command.MIB),
    )
    run = Mock(return_value=0)
    monkeypatch.setattr(compat, "run_tool", run)

    assert main(["serve", "-m", str(model)]) == 0

    assert run.call_args.args[0] == streaming
    assert run.call_args.args[1][:3] == ["serve", "-m", str(model)]
    assert run.call_args.kwargs["weight_budget_bytes"] == 4 * command.MIB
    assert f"gguf_bytes={6 * command.MIB}" in capsys.readouterr().err


def test_explicit_weight_cap_cannot_exceed_available_ram(packaged_llama, capsys):
    model = packaged_llama.parent / "model.gguf"
    with pytest.raises(SystemExit):
        main(["serve", "-m", str(model), "--ssd-weight-budget-mib", str(20 * 1024)])
    assert "at most 18432" in capsys.readouterr().err


def test_oversized_model_fails_closed_if_streaming_runtime_is_missing(
    packaged_llama, monkeypatch, capsys
):
    model = packaged_llama.parent / "model.gguf"
    with model.open("wb") as stream:
        stream.truncate(512 * command.MIB)
    # The manually configured stock package must not replace the SSD runtime.
    monkeypatch.setenv("INFERSSD_LLAMA_DIR", str(packaged_llama))
    monkeypatch.setattr(
        weight_budget,
        "physical_memory",
        lambda: weight_budget.PhysicalMemory(1 << 30, 512 * command.MIB),
    )
    run = Mock()
    monkeypatch.setattr(compat, "run_tool", run)
    with pytest.raises(SystemExit):
        main(["serve", "-m", str(model), "--runtime", "llama.cpp"])
    run.assert_not_called()
    assert "install a package with llama-ssd" in capsys.readouterr().err


def test_optimized_catalog_keeps_native_experts_when_the_dense_weights_fit(
    packaged_llama, monkeypatch
):
    known = compat.catalog.MODELS[2]
    model = packaged_llama.parent / known.facts.paths[0]
    with model.open("wb") as stream:
        stream.truncate(20 << 30)
    download = Mock(return_value=hub.Download(model))
    launch = Mock(return_value=0)
    monkeypatch.setattr(command, "download", download)
    monkeypatch.setattr(command.typed_command, "run", launch)
    monkeypatch.setattr(
        weight_budget, "physical_memory", lambda: weight_budget.PhysicalMemory(48 << 30, 8 << 30)
    )
    result = main(["serve", "-hf", known.repo, "--revision", known.revision])
    assert result == 0
    args = launch.call_args.args[0]
    assert args.model == model
    assert json.loads(args.runtime_policy.read_text())["memory_budget_bytes"] == 8 << 30


def test_missing_engine_fails_before_download(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERSSD_RESOURCES", str(tmp_path / "missing.json"))
    download = Mock()
    monkeypatch.setattr(command, "download", download)
    with pytest.raises(SystemExit):
        main(["serve", "-hf", next(iter(hub.MODELS))])
    download.assert_not_called()


def test_default_policy_leaves_memory_to_the_engine(tmp_path):
    policy = Policy.read(command.default_policy(tmp_path))
    assert policy.memory_budget_bytes == command.physical_memory()
    assert policy.host_reserve_bytes is None
    assert policy.max_compressor_growth_bytes is None
    assert policy.max_swap_growth_bytes is None
    assert policy.runtime_seconds is None


@pytest.mark.parametrize(
    "booted,cgroup,budget",
    [
        (False, ("1073741824", "0"), 1 << 30),  # a container: its memory limit
        (False, ("max", "0"), 7),  # an unbounded one, which the launch refuses
        (True, ("1073741824", "0"), 7),  # systemd makes a scope of the whole machine
    ],
)
def test_a_container_budget_is_its_memory_limit(tmp_path, monkeypatch, booted, cgroup, budget):
    systemd = tmp_path / "systemd"
    if booted:
        systemd.mkdir()
    monkeypatch.setattr(command, "SYSTEMD", str(systemd))
    monkeypatch.setattr(command.sys, "platform", "linux")
    monkeypatch.setattr(command, "scope_memory", lambda _read: cgroup)
    monkeypatch.setattr(command, "physical_memory", lambda: 7)
    assert command.memory_budget() == budget


def test_native_launch_names_a_refused_io_uring(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(dict(command.default_policy(tmp_path), platform="linux")))
    args = SimpleNamespace(
        result=None,
        host_facts=None,
        runtime_policy=path,
        output_dir=tmp_path / "run",
        port=8080,
        platform="linux",
        machine=None,
        reprofile=False,
    )
    monkeypatch.setattr(engine_command.sys, "platform", "linux")
    monkeypatch.setattr(engine_command, "io_uring_refusal", lambda: errno.EPERM)
    monkeypatch.setattr(engine_command, "Runtime", Mock(side_effect=AssertionError("launched")))
    with pytest.raises(ValueError, match="--security-opt seccomp=unconfined"):
        engine_command.run_native(args, SimpleNamespace(mode="server", extra=()))


@pytest.mark.parametrize("outcome", [0, RuntimeError("request failed"), KeyboardInterrupt()])
def test_session_always_stops_owned_server(tmp_path, monkeypatch, outcome):
    policy = command.default_policy(tmp_path)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    args = SimpleNamespace(
        result=None,
        host_facts=None,
        runtime_policy=path,
        output_dir=tmp_path / "run",
        port=8080,
        platform=policy["platform"],
        machine=None,
        reprofile=False,
    )
    engine = Mock(ok=True)
    runtime = Mock()
    runtime.engine.return_value = engine
    monkeypatch.setattr(engine_command, "Runtime", Mock(return_value=runtime))
    monkeypatch.setattr(engine_command, "specification", lambda *a, **kw: None)
    monkeypatch.setattr(engine_command.signal, "signal", Mock())
    session = (
        Mock(side_effect=outcome) if isinstance(outcome, BaseException) else Mock(return_value=0)
    )
    inputs = SimpleNamespace(mode="server", extra=())
    if isinstance(outcome, RuntimeError):
        with pytest.raises(RuntimeError, match="request failed"):
            engine_command.run_native(args, inputs, session=session)
    else:
        assert engine_command.run_native(args, inputs, session=session) == (
            130 if isinstance(outcome, KeyboardInterrupt) else 0
        )
    engine.stop.assert_called_once()


def _chat_server(monkeypatch, reasoning):
    stream = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n'
    props = json.dumps({"reasoning": reasoning}).encode()
    opener = Mock()
    opener.open.side_effect = lambda target, **kw: io.BytesIO(
        props if isinstance(target, str) else stream
    )
    monkeypatch.setattr(chat.urllib.request, "build_opener", lambda _: opener)
    return opener


def _chat_requests(opener):
    return [
        json.loads(call.args[0].data)
        for call in opener.open.call_args_list
        if not isinstance(call.args[0], str)
    ]


def test_terminal_stream_and_clear(monkeypatch, capsys):
    opener = _chat_server(
        monkeypatch, {"can_turn_off": True, "efforts": ["high"], "default_effort": "high"}
    )
    prompts = iter(["one", "/clear", "two", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))
    assert chat.chat(8080, None, 16) == 0
    requests = _chat_requests(opener)
    assert requests[1]["messages"] == [{"role": "user", "content": "two"}]
    assert requests[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in requests[1]
    assert "hello" in capsys.readouterr().out


def test_terminal_takes_the_least_effort_of_a_template_that_always_thinks(monkeypatch):
    opener = _chat_server(
        monkeypatch,
        {
            "can_turn_off": False,
            "efforts": ["low", "medium", "high", "xhigh"],
            "default_effort": "xhigh",
        },
    )
    assert chat.chat(8080, "hi", 16) == 0
    [request] = _chat_requests(opener)
    assert request["reasoning_effort"] == "low"
    assert "chat_template_kwargs" not in request


def test_truncated_stream_is_an_error(monkeypatch):
    opener = Mock()
    opener.open.return_value = io.BytesIO(b'data: {"choices":[]}\n')
    monkeypatch.setattr(chat.urllib.request, "build_opener", lambda _: opener)
    with pytest.raises(RuntimeError, match="before completing"):
        chat.completion(8080, [], 16)


@pytest.mark.parametrize("mode", ["serve", "cli"])
@pytest.mark.parametrize("option", ["--shard", "--ple"])
def test_extra_shards_reach_owned_launch(ready_app, monkeypatch, mode, option):
    launch = Mock(return_value=0)
    monkeypatch.setattr(command.typed_command, "run", launch)
    monkeypatch.setattr(engine_command, "run_native", launch)
    monkeypatch.chdir(ready_app.parent)
    for name in ("table with spaces.gguf", "a.gguf", "b.gguf"):
        ready_app.with_name(name).write_bytes(b"GGUF")
    table = str(ready_app.with_name("table with spaces.gguf"))
    assert main([mode, "-m", str(ready_app), option, table, option, "a.gguf,b.gguf"]) == 0
    args = launch.call_args.args[0]
    assert args.shards == [table, "a.gguf,b.gguf"]
