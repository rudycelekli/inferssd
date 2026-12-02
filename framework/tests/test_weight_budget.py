# SPDX-License-Identifier: Apache-2.0
"""Recognize physical memory headroom and include all files in a local model."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferssd.launch import weight_budget


@pytest.mark.parametrize(("anonymous", "expected_pages"), [(20, 160), (90, 110)])
def test_darwin_available_uses_physical_pages(monkeypatch, anonymous, expected_pages):
    vm_stat = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 100.\n"
        "Pages inactive: 70.\n"
        "Pages speculative: 10.\n"
        f"Anonymous pages: {anonymous}.\n"
        "Pages occupied by compressor: 125.\n"
        "Pages purgeable: 17.\n"
    )
    total = 32 * 1024**3
    output = {"/usr/bin/vm_stat": vm_stat, "/usr/sbin/sysctl": str(total)}

    def capture(argv, *, timeout):
        return subprocess.CompletedProcess(argv, 0, stdout=output[argv[0]])

    monkeypatch.setattr(weight_budget, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(weight_budget, "run_captured", capture)
    assert weight_budget.physical_memory() == weight_budget.PhysicalMemory(
        total, expected_pages * 16384
    )


def test_darwin_missing_memory_counters_are_not_treated_as_total():
    with pytest.raises(ValueError, match="macOS physical memory counters"):
        weight_budget._darwin_available("Pages free: 5.")


def test_windows_available_is_distinct_from_total_and_pagefile(monkeypatch):
    total = 64 * 1024**3
    available = 20 * 1024**3
    windows = {
        "physical_total_bytes": total,
        "physical_available_bytes": available,
        "commit_available_bytes": 80 * 1024**3,
    }
    monkeypatch.setattr(weight_budget, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(weight_budget.win32, "system_memory", lambda: windows)
    assert weight_budget.physical_memory() == weight_budget.PhysicalMemory(total, available)


def test_linux_available_excludes_swap_and_uses_kib(monkeypatch, tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 5000 kB\nMemAvailable: 1200 kB\nSwapFree: 19000 kB\n")
    monkeypatch.setattr(weight_budget, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(weight_budget, "_MEMINFO", meminfo)
    assert weight_budget.physical_memory() == weight_budget.PhysicalMemory(5120000, 1228800)


def gguf(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as model:
        model.truncate(size)
    return path


def test_size_includes_entire_automatic_split_and_projector(tmp_path):
    model = gguf(tmp_path / "test-00001-of-00003.gguf", 100)
    gguf(tmp_path / "test-00002-of-00003.gguf", 300)
    gguf(tmp_path / "test-00003-of-00003.gguf", 400)
    projector = gguf(tmp_path / "mmproj-test.gguf", 60)
    gguf(tmp_path / "other.gguf", 800)
    assert weight_budget.gguf_weight_bytes(model, projector=projector) == 860


def test_size_uses_relocated_and_csv_shards(tmp_path):
    model = gguf(tmp_path / "test-00001-of-00002.gguf", 100)
    gguf(tmp_path / "test-00002-of-00002.gguf", 700)
    relocated = gguf(tmp_path / "elsewhere" / "test-00002-of-00002.gguf", 500)
    ple = gguf(tmp_path / "ple, Q8.gguf", 50)
    other = gguf(tmp_path / "elsewhere" / ple.name, 60)
    assert weight_budget.gguf_weight_bytes(model, [f'"{relocated}","{ple}"', f'"{other}"']) == 710


def test_size_uses_explicit_shards_with_renamed_model(tmp_path):
    model = gguf(tmp_path / "first.gguf", 100)
    second = gguf(tmp_path / "second.gguf", 200)
    assert weight_budget.gguf_weight_bytes(model, [f"{model},{second}"]) == 300


def test_missing_canonical_shard_without_explicit_replacement_fails(tmp_path):
    model = gguf(tmp_path / "test-00001-of-00002.gguf", 500)
    with pytest.raises(FileNotFoundError):
        weight_budget.gguf_weight_bytes(model)


def test_missing_explicit_shard_fails(tmp_path):
    model = gguf(tmp_path / "test-00001-of-00002.gguf", 500)
    missing = tmp_path / "elsewhere" / "test-00002-of-00002.gguf"
    with pytest.raises(FileNotFoundError):
        weight_budget.gguf_weight_bytes(model, [str(missing)])


@pytest.mark.parametrize("order", ["<", ">"])
def test_gguf_architecture_skips_other_metadata_without_loading_tensors(tmp_path, order):
    def string(value: bytes) -> bytes:
        return struct.pack(order + "Q", len(value)) + value

    model = tmp_path / "model.gguf"
    architecture = string(b"general.architecture") + struct.pack(order + "I", 8) + string(b"ergo")
    metadata = (
        struct.pack(order + "4sIQQ", b"GGUF", 3, 0, 3)
        + string(b"fixed")
        + struct.pack(order + "IIQII", 9, 4, 2, 1, 2)
        + string(b"texts")
        + struct.pack(order + "IIQ", 9, 8, 2)
        + string(b"first")
        + string(b"second")
    )
    model.write_bytes(metadata + architecture)
    assert weight_budget.gguf_architecture(model) == "ergo"
    model.write_bytes(metadata + architecture[:-1])
    assert weight_budget.gguf_architecture(model) is None


def test_gguf_architecture_uses_only_the_exact_metadata_key(tmp_path):
    def pair(key: bytes, value: bytes) -> bytes:
        return struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(value)) + value

    model = tmp_path / "ergo-in-name-only.gguf"
    header = struct.pack("<4sIQQ", b"GGUF", 3, 0, 2)
    model.write_bytes(
        header + pair(b"general.architecturz", b"ergo") + pair(b"general.architecture", b"llama")
    )
    assert weight_budget.gguf_architecture(model) == "llama"
