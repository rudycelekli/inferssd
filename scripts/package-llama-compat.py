# SPDX-License-Identifier: Apache-2.0
"""Stage the pinned official llama.cpp runtime beside the InferSSD descriptor."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

TAG = "b12900"  # 441d0459869d534e94919e61c2193b4b7e8ef4a4
ASSETS = {
    "macos-arm64": (
        f"llama-{TAG}-bin-macos-arm64.tar.gz",
        "bdd085f886c173251c0b5eb7481581e1bab1a631dcd3a07584c5344cfda8cb5e",
    ),
    # This upstream archive includes the CPU backends as well as Vulkan.
    "windows-x64": (
        f"llama-{TAG}-bin-win-vulkan-x64.zip",
        "7434b12aca65439475cf5c91d7cc48d08c3e4ee13ca804aaab0dc21aae9e4585",
    ),
}


def stage(platform: str, root: Path, archive: Path) -> None:
    filename, digest = ASSETS[platform]
    checksum = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != digest:
        raise ValueError(f"checksum mismatch for the official {filename}")

    # Stage beside the final path so publication is a rename on the same volume. In
    # particular, the macOS archive's relative dylib symlinks must survive extraction.
    destination = root / "llama.cpp"
    with TemporaryDirectory(dir=root, prefix=".llama-") as temporary:
        directory = Path(temporary)
        if platform == "macos-arm64":
            subprocess.run(
                ["tar", "-xzf", str(archive), "-C", str(directory)], check=True
            )
            payload = directory / f"llama-{TAG}"
            executables = (
                "llama",
                "llama-server",
                "llama-cli",
                "llama-tts",
                "llama-mtmd-cli",
            )
        else:
            payload = directory / "payload"
            with ZipFile(archive) as compressed:
                compressed.extractall(payload)
            executables = (
                "llama.exe",
                "llama-server.exe",
                "llama-cli.exe",
                "llama-tts.exe",
                "llama-mtmd-cli.exe",
            )
        if not all((payload / name).is_file() for name in executables):
            raise ValueError(f"the official {filename} is missing inference tools")
        payload.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=ASSETS)
    parser.add_argument("package", type=Path)
    parser.add_argument(
        "--archive", type=Path, help="local copy of the exact pinned archive"
    )
    args = parser.parse_args()
    if args.archive is not None:
        stage(args.platform, args.package, args.archive.resolve())
        return
    filename, _ = ASSETS[args.platform]
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{filename}"
    with TemporaryDirectory(prefix="inferssd-llama-") as temporary:
        archive = Path(temporary) / filename
        request = Request(url, headers={"User-Agent": "inferssd-build"})
        with urlopen(request, timeout=60) as incoming, archive.open("wb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        stage(args.platform, args.package, archive)


if __name__ == "__main__":
    main()
