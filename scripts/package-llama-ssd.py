# SPDX-License-Identifier: Apache-2.0
"""Build the pinned llama.cpp inference tools with InferSSD direct weight reads."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

COMMIT = "441d0459869d534e94919e61c2193b4b7e8ef4a4"
BUILD = 12900
SOURCES = (
    (
        "llama.cpp",
        (f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{COMMIT}",),
        "9d543271e42ad5581572b59a0925be20e15a5454c0d2141e76e463782e8eb6a6",
    ),
    (
        "libressl-4.4.1",
        (
            "https://cdn.openbsd.org/pub/OpenBSD/LibreSSL/libressl-4.4.1.tar.gz",
            "https://cloudflare.cdn.openbsd.org/pub/OpenBSD/LibreSSL/libressl-4.4.1.tar.gz",
            "https://mirrors.aliyun.com/pub/OpenBSD/LibreSSL/libressl-4.4.1.tar.gz",
        ),
        "290cdf1b53c086255dc302f118b98602a444e9ae6d11e9bfdd8c9b1b60aa3a22",
    ),
)
TOOLS = (
    "llama-server",
    "llama-cli",
    "llama-completion",
    "llama-perplexity",
    "llama-batched-bench",
    "llama-bench",
    "llama-imatrix",
    "llama-cvector-generator",
    "llama-tts",
    "llama-mtmd-cli",
    "llama-mtmd-debug",
)
ROOT = Path(__file__).resolve().parents[1]


def unpack(
    work: Path,
    description: tuple[str, tuple[str, ...], str],
    archive: Path | None,
) -> Path:
    name, urls, sha256 = description
    if archive is None:
        archive = work / f"{name}.tar.gz"
        failures = []
        for url in urls:
            request = Request(url, headers={"User-Agent": "inferssd-build"})
            try:
                with (
                    urlopen(request, timeout=30) as incoming,
                    archive.open("wb") as output,
                ):
                    shutil.copyfileobj(incoming, output)
                break
            except (OSError, HTTPException) as error:
                failures.append(f"{url}: {error}")
        else:
            raise RuntimeError(f"could not download {name}: {'; '.join(failures)}")
    with archive.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise ValueError(f"{name} source archive checksum mismatch")
    source = work / name
    source.mkdir()
    subprocess.run(
        ["tar", "-xzf", str(archive), "-C", str(source), "--strip-components=1"],
        check=True,
    )
    return source


def stage(
    package: Path,
    archive: Path | None,
    tls_archive: Path | None,
    jobs: int,
    macos_minimum: str,
) -> None:
    patch = ROOT / "scripts" / "llama-ssd-b12900.patch"
    platform = ROOT / "engine" / "ggml" / "src" / "ggml-ssd" / "platform"
    package = package.resolve(strict=True)
    with TemporaryDirectory(prefix="llama-ssd-") as temp:
        base = Path(temp).resolve()
        source = unpack(base, SOURCES[0], archive)
        tls = unpack(base, SOURCES[1], tls_archive)
        git_env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(base)}
        # Windows checkouts can put CRLF in the patch, while the pinned archive uses LF.
        subprocess.run(
            ["git", "apply", "--unidiff-zero", "--whitespace=error", "-"],
            cwd=source,
            env=git_env,
            input=patch.read_bytes().replace(b"\r\n", b"\n"),
            check=True,
        )
        build = base / "build"
        compile_options = [
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DINFERSSD_SSD_PLATFORM_DIR={platform.as_posix()}",
            f"-DLLAMA_BUILD_NUMBER={BUILD}",
            f"-DLLAMA_BUILD_COMMIT={COMMIT[:9]}-inferssd",
            "-DGGML_METAL=OFF",
            "-DGGML_ACCELERATE=OFF",
            "-DGGML_BLAS=OFF",
            "-DGGML_OPENMP=OFF",
            "-DGGML_NATIVE=OFF",
            "-DGGML_CPU_REPACK=OFF",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DLLAMA_BUILD_LIBRESSL=ON",
            f"-DFETCHCONTENT_SOURCE_DIR_LIBRESSL={tls.as_posix()}",
            "-DLIBRESSL_APPS=OFF",
            "-DLIBRESSL_TESTS=OFF",
            "-DLLAMA_BUILD_APP=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_USE_PREBUILT_UI=OFF",
        ]
        if os.name == "nt":
            compile_options.extend(["-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl"])
        if macos_minimum:
            compile_options.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={macos_minimum}")
        subprocess.run(
            [
                "cmake",
                "-S",
                str(source),
                "-B",
                str(build),
                "-G",
                "Ninja",
                *compile_options,
            ],
            check=True,
        )
        subprocess.run(
            [
                "cmake",
                "--build",
                str(build),
                "--parallel",
                str(jobs),
                "--target",
                *TOOLS,
            ],
            check=True,
        )
        suffix = ".exe" if os.name == "nt" else ""
        with TemporaryDirectory(prefix=".llama-ssd-", dir=package) as temporary:
            payload = Path(temporary) / "tools"
            payload.mkdir()
            for tool in TOOLS:
                filename = tool + suffix
                shutil.copy2(build / "bin" / filename, payload / filename)
            payload.rename(package / "llama-ssd")
        licenses = package / "licenses"
        licenses.mkdir(exist_ok=True)
        shutil.copy2(tls / "COPYING", licenses / "LICENSE-LibreSSL-4.4.1.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--macos-minimum", default="")
    parser.add_argument(
        "--archive", type=Path, help="local copy of the pinned llama.cpp archive"
    )
    parser.add_argument(
        "--tls-archive", type=Path, help="local copy of the pinned LibreSSL archive"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    stage(
        args.package,
        args.archive and args.archive.resolve(),
        args.tls_archive and args.tls_archive.resolve(),
        args.jobs,
        args.macos_minimum,
    )


if __name__ == "__main__":
    main()
