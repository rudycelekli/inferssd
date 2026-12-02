# SPDX-License-Identifier: Apache-2.0
"""Physical memory and local GGUF sizes for selecting a weight-loading path."""

from __future__ import annotations

import csv
import os
import re
import stat
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from inferssd.platform.captured_command import run_captured
from inferssd.platform.windows import win32

_MEMINFO = Path("/proc/meminfo")
_SPLIT_NAME = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})(\.gguf)", re.I)
_GGUF_VALUE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_ARCH_KEY = b"general.architecture"


def gguf_architecture(path: Path) -> Optional[str]:
    """Read the routing key without loading a model or its tensor data."""
    try:
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                return None
            version = stream.read(4)
            order = "<" if version in (b"\x02\0\0\0", b"\x03\0\0\0") else ">"
            if struct.unpack(order + "I", version)[0] not in (2, 3):
                return None
            _, keys = struct.unpack(order + "QQ", stream.read(16))
            boundary = min(os.fstat(stream.fileno()).st_size, 128 * 1024**2)

            def take(size: int) -> bytes:
                if size > boundary - stream.tell():
                    raise ValueError("GGUF header scan limit")
                return stream.read(size)

            def skip(size: int) -> None:
                if size > boundary - stream.tell():
                    raise ValueError("GGUF header scan limit")
                stream.seek(size, 1)

            def number(fmt: str) -> int:
                return int(struct.unpack(order + fmt, take(struct.calcsize(fmt)))[0])

            for _ in range(min(keys, 65536)):
                length = number("Q")
                architecture = False
                if length == len(_GGUF_ARCH_KEY):
                    architecture = take(length) == _GGUF_ARCH_KEY
                else:
                    skip(length)
                kind = number("I")
                if architecture:
                    if kind != 8 or not 0 < (length := number("Q")) <= 128:
                        return None
                    return take(length).decode("ascii")
                count = 1
                if kind == 9:
                    kind, count = number("I"), number("Q")
                if kind == 8:
                    if count > 2**20:
                        return None
                    for _ in range(count):
                        skip(number("Q"))
                else:
                    skip(count * _GGUF_VALUE_SIZES[kind])
    except (OSError, ValueError, KeyError, struct.error):
        return None
    return None


@dataclass(frozen=True)
class PhysicalMemory:
    total_bytes: int
    available_bytes: int

    def __post_init__(self) -> None:
        if self.total_bytes <= 0 or not 0 <= self.available_bytes <= self.total_bytes:
            raise ValueError("invalid physical memory counters")


def physical_memory() -> PhysicalMemory:
    """Sample physical RAM, excluding swap, pagefile and discrete GPU memory."""
    if sys.platform == "win32":
        system = win32.system_memory()
        return PhysicalMemory(system["physical_total_bytes"], system["physical_available_bytes"])
    if sys.platform == "darwin":
        sysctl = run_captured(["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=10)
        sysctl.check_returncode()
        vm = run_captured(["/usr/bin/vm_stat"], timeout=10)
        vm.check_returncode()
        total = int(sysctl.stdout)
        return PhysicalMemory(total, _darwin_available(vm.stdout))
    if sys.platform == "linux":
        counters = dict(
            re.findall(r"^(MemTotal|MemAvailable):\s*([0-9]+)\s+kB$", _MEMINFO.read_text(), re.M)
        )
        if "MemTotal" not in counters or "MemAvailable" not in counters:
            raise ValueError("Linux physical memory counters are unavailable")
        return PhysicalMemory(
            int(counters["MemTotal"]) * 1024, int(counters["MemAvailable"]) * 1024
        )
    raise ValueError(f"physical memory counters are unavailable on {sys.platform}")


def _darwin_available(vm: str) -> int:
    size = re.search(r"page size of ([0-9]+) bytes", vm)
    pages = {name: int(value) for name, value in re.findall(r"^([^:\n]+):\s*([0-9]+)\.$", vm, re.M)}
    needed = {"Pages free", "Pages inactive", "Pages speculative", "Anonymous pages"}
    if size is None or not needed <= pages.keys():
        raise ValueError("macOS physical memory counters are unavailable")
    # vm_stat subtracts speculative pages from its free count. No inactive page
    # is assumed reclaimable unless it cannot be accounted for by anonymous RAM.
    # The counters can overlap with purgeable pages, so do not add those again.
    inactive_file_pages = max(0, pages["Pages inactive"] - pages["Anonymous pages"])
    return (pages["Pages free"] + pages["Pages speculative"] + inactive_file_pages) * int(size[1])


def gguf_weight_bytes(
    model: Path, shards: Sequence[str] = (), *, projector: Optional[Path] = None
) -> int:
    """Size all local GGUF inputs without reading weights, including metadata and padding."""
    extras: list[Path] = []
    for value in shards:
        names = next(csv.reader([value]))
        if not names or "" in names:
            raise ValueError("empty GGUF shard filename")
        extras.extend(Path(name) for name in names)

    paths = [model, *extras]
    split = _SPLIT_NAME.fullmatch(model.name)
    if split is not None:
        stem, index, total, suffix = split.groups()
        count = int(total)
        if int(index) != 1 or not 1 <= count <= 65535:
            raise ValueError(f"start with the first GGUF shard of a valid split: {model}")
        by_name = {path.name: path for path in extras}
        numbered = {model.name}
        paths = [model]
        for part in range(2, count + 1):
            name = f"{stem}-{part:05d}-of-{total}{suffix}"
            numbered.add(name)
            path = model.with_name(name)
            # An explicitly supplied per-layer-embedding shard can replace a
            # deliberately omitted numbered shard. The native loader validates it.
            if name in by_name:
                paths.append(by_name[name])
            elif not extras or path.exists():
                paths.append(path)
        paths.extend(path for path in extras if path.name not in numbered)
    if projector is not None:
        paths.append(projector)

    resolved = {path.resolve(strict=True) for path in paths}
    size = 0
    for path in resolved:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            raise ValueError(f"invalid GGUF weight file: {path}")
        size += info.st_size
    return size
