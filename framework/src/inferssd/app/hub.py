# SPDX-License-Identifier: Apache-2.0
"""Select GGUFs from a Hugging Face repository and download one pinned snapshot."""

from __future__ import annotations

import re
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Optional

from inferssd.app import catalog

MODELS = {model.repo: model.quantization for model in catalog.MODELS}
HEADS = {model.repo: model.head for model in catalog.MODELS if model.head}
REPO = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
SPLIT = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf", re.I)
GLOB_LITERAL = str.maketrans({"[": "[[]", "*": "[*]", "?": "[?]"})


@dataclass(frozen=True)
class Download:
    model: Path
    projector: Optional[Path] = None


def selection(reference: str) -> tuple[str, str]:
    repo, colon, quant = reference.partition(":")
    if (
        not REPO.fullmatch(repo)
        or ".." in repo
        or "--" in repo
        or any(part.strip(".-") != part for part in repo.split("/"))
    ):
        raise ValueError("-hf requires a Hugging Face repository in owner/name form")
    if colon and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", quant):
        raise ValueError("invalid Hugging Face quantization; use -hff to select an exact GGUF path")
    return repo, quant


def check_filename(name: str) -> None:
    # Reject traversal and Windows drive or alternate-stream syntax on every host.
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts) or re.search(r"[\\:\x00-\x1f]", name):
        raise ValueError("unsafe GGUF filename in Hugging Face repository")
    if sys.platform == "win32" and (
        any(part.rstrip(" .") != part or PureWindowsPath(part).is_reserved() for part in parts)
        or re.search(r'[<>"|?*]', name)
    ):
        raise ValueError(f"GGUF filename cannot be stored on Windows: '{name}'")


def is_model(name: str) -> bool:
    filename = PurePosixPath(name).name.lower()
    return (
        filename.endswith(".gguf")
        and "mmproj" not in filename
        and "imatrix" not in filename
        and not filename.startswith(("mtp-", "lora-"))
    )


def quant_pattern(quant: str) -> re.Pattern[str]:
    return re.compile(r"(?:^|[-._])" + re.escape(quant) + r"(?=[-.]|$)", re.I)


def select_files(
    names: Sequence[str],
    quant: str = "",
    *,
    filename: str = "",
    default_quant: Optional[str] = None,
) -> list[str]:
    """Select one model and return its shards in loader order."""
    available = set(names)
    if filename:
        if not filename.lower().endswith(".gguf") or filename not in available:
            raise ValueError(f"GGUF file '{filename}' not found in the Hugging Face repository")
    else:
        candidates = []
        for name in sorted(available):
            if is_model(name):
                shard = SPLIT.fullmatch(name)
                if shard is None or shard[2] == "00001":
                    candidates.append(name)
        preferences = (quant,) if quant else (default_quant, "Q4_K_M", "Q8_0")
        for preferred in dict.fromkeys(preferences):
            if preferred:
                token = quant_pattern(preferred)
                filename = next(
                    (name for name in candidates if token.search(PurePosixPath(name).name)), ""
                )
                if filename:
                    break
        if not filename:
            if quant:
                raise ValueError(f"no {quant} GGUF files found; use -hff to select an exact path")
            if not candidates:
                raise ValueError("no model GGUF files found in the Hugging Face repository")
            filename = candidates[0]

    check_filename(filename)
    split = SPLIT.fullmatch(filename)
    if split is None:
        return [filename]
    prefix, index, total = split.groups()
    count = int(total)
    suffix = filename[split.end(3) :]
    files = [f"{prefix}-{part:05d}-of-{total}{suffix}" for part in range(1, count + 1)]
    if not 1 <= int(index) <= count or count > len(available) or not available.issuperset(files):
        raise ValueError(f"incomplete GGUF shard set for '{filename}'")
    return files


def quant_bits(name: str) -> int:
    shard = SPLIT.fullmatch(name)
    stem = PurePosixPath(shard[1] if shard else name[:-5]).name
    tag = re.search(r"[-.]([a-z0-9_]+)$", stem, re.I)
    bits = re.search(r"[0-9]+", tag[1]) if tag else None
    return int(bits[0]) if bits else 0


def select_projector(names: Sequence[str], model: str) -> Optional[str]:
    """Use the nearest projector at or above the model, then the closest quantization."""
    parents = set(PurePosixPath(model).parents)
    candidates = (
        PurePosixPath(name)
        for name in names
        if name.lower().endswith(".gguf") and "mmproj" in PurePosixPath(name).name.lower()
    )
    bits = quant_bits(model)
    ranked = [
        (-len(path.parent.parts), abs(quant_bits(str(path)) - bits), str(path))
        for path in candidates
        if path.parent in parents
    ]
    return min(ranked)[2] if ranked else None


def download(
    reference: str,
    revision: str,
    root: Path,
    *,
    filename: str = "",
    auto_projector: bool = True,
) -> Download:
    repo, quant = selection(reference)
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as error:
        raise ValueError('Hugging Face support requires: pip install "inferssd[hf]"') from error
    try:
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        commit: object = info.sha
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40,64}", commit):
            raise ValueError("Hugging Face did not return a pinned commit")
        siblings = info.siblings or []
        names = [item.rfilename for item in siblings]
        default_quant = MODELS.get(repo)
        files = select_files(names, quant, filename=filename, default_quant=default_quant)
        model = files[0]
        projector = select_projector(names, model) if auto_projector else None
        if projector is not None:
            projector_files = select_files(names, filename=projector)
            projector = projector_files[0]
            files.extend(projector_files)
        # Keep the tested model's paired draft head available to the launch strategy.
        head = HEADS.get(repo)
        if (
            head is not None
            and head in names
            and default_quant
            and quant_pattern(default_quant).search(PurePosixPath(model).name)
        ):
            files.append(head)
        files = list(dict.fromkeys(files))
        sizes = {
            item.rfilename: item.size
            for item in siblings
            if isinstance(item.size, int) and item.size > 0
        }
        if any(name not in sizes for name in files):
            raise ValueError("Hugging Face did not return the size of every selected GGUF file")
        # One directory per repository: the Hub client compares each file with its
        # metadata, so a commit that leaves a shard unchanged does not fetch it again.
        directory = root / repo.replace("/", "--")
        directory.mkdir(parents=True, exist_ok=True)
        missing = sum(
            sizes[name]
            for name in files
            if not (directory / name).is_file() or (directory / name).stat().st_size != sizes[name]
        )
        # Conservatively require space for whole unfinished shards, plus metadata.
        if missing and shutil.disk_usage(directory).free < missing + 1024**3:
            raise ValueError(f"not enough SSD space: need {missing / 1024**3:.1f} GiB + 1 GiB")
        print(
            f"{repo}: {len(files)} files, {sum(sizes[name] for name in files) / 1024**3:.1f} GiB; "
            f"{directory / model}",
            file=sys.stderr,
        )
        # Preserve relative shard paths and only match the exact selected filenames.
        snapshot_download(
            repo_id=repo,
            revision=commit,
            allow_patterns=[name.translate(GLOB_LITERAL) for name in files],
            local_dir=directory,
            max_workers=2,
        )
        for name in files:
            if not (directory / name).is_file() or (directory / name).stat().st_size != sizes[name]:
                raise ValueError(f"download incomplete: {name}; run the command again to resume")
        return Download(directory / model, directory / projector if projector is not None else None)
    except (OSError, ValueError):
        raise
    except Exception as error:
        # Hub v0.x and v1.x use different HTTP exception hierarchies. Do not echo
        # requests or headers, which may contain HF_TOKEN.
        raise RuntimeError(
            f"Hugging Face download failed ({type(error).__name__}); check connectivity, "
            "the revision and model access (HF_TOKEN), then rerun to resume"
        ) from error
