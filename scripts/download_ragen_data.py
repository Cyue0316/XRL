#!/usr/bin/env python3
"""Download the small RAGEN parquet bundle from a configurable HF endpoint."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request


REPO_ID = "ZihanWang314/ragen-datasets"
DEFAULT_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

# Hugging Face LFS object IDs are SHA-256 checksums of the downloaded content.
FILES = {
    "frozenlake/test.parquet": "91c2bf110058e2d35345cbdd1bbd41da53e51a85cf59b07b7f9a43d10a31db31",
    "frozenlake/train.parquet": "8749bc3ac5599a8930627965ba881f2058f0d19b13baad2489cd1080dd8042c8",
    "sokoban/test.parquet": "558c011757a4a37d8ef166e403008d87cb7caaafa4368405e80c7ef3d2e9a6fc",
    "sokoban/train.parquet": "b34ed8c6620df72bd77b0159b2f9957763a8da039614426ad2251bcf98160c1b",
    "sokoban_hard/test.parquet": "fd1143972d55e641ea5b438a03426af52d31e42a40e01bdc436b769a53d7f7aa",
    "sokoban_hard/train.parquet": "e8bf8c50503526c3ff318ef5e52107bd6f7ea1b11faf7ddd45d492be33ff6920",
    "sokoban_large/test.parquet": "aa88dde28df95b6e3a57c6ab294103814e4de0104dd31a4cf18f3189e92340d9",
    "sokoban_large/train.parquet": "da0aef956cb434d7019e4ac9f6b34d13fcc3fb6809f832ed3de63cb104b28220",
    "sokoban_multi/test.parquet": "6db4b501df88236653e869fd123b8c35f8cdc0dc03b5edbb4c10ac9c4696f81f",
    "sokoban_multi/train.parquet": "5250129e6a57f9769b826f4002d1a14c6f359b2b64aa1a102162a3e0014bb5c7",
    "sokoban_xhard/test.parquet": "fd1143972d55e641ea5b438a03426af52d31e42a40e01bdc436b769a53d7f7aa",
    "sokoban_xhard/train.parquet": "e8bf8c50503526c3ff318ef5e52107bd6f7ea1b11faf7ddd45d492be33ff6920",
    "sokoban_xlarge/test.parquet": "057cd7c6023d0df91339a3eae85b90bfa8417c23938d14e8200adac96faeda9c",
    "sokoban_xlarge/train.parquet": "478b9e56a774e39175d6af11e0146e998ae591dac466b8411068052d6ddcd519",
    "two_armed_bandit/test.parquet": "501d73f690243dc8ea0d6840db08d82116fad04850d6e6bbe998ad71896f2bd4",
    "two_armed_bandit/train.parquet": "4257912f831f02686faece090564b82fd5628f23cdd055fc8f5fd2503e6fa560",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size < 8:
        raise ValueError(f"{path} is too small to be parquet")
    with path.open("rb") as stream:
        header = stream.read(4)
        stream.seek(-4, os.SEEK_END)
        footer = stream.read(4)
    if header != b"PAR1" or footer != b"PAR1":
        raise ValueError(f"{path} does not have parquet magic bytes")
    actual = sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "XRL-RAGEN-downloader/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/ragen"))
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    endpoint = args.endpoint.rstrip("/")
    failures = []
    for relative_path, expected_sha256 in FILES.items():
        destination = args.output_dir / relative_path
        try:
            validate(destination, expected_sha256)
            print(f"OK   {destination}")
            continue
        except (FileNotFoundError, ValueError) as exc:
            if args.check_only:
                failures.append(str(exc))
                print(f"FAIL {exc}", file=sys.stderr)
                continue

        encoded_path = urllib.parse.quote(relative_path)
        url = f"{endpoint}/datasets/{REPO_ID}/resolve/main/{encoded_path}?download=true"
        print(f"GET  {url}")
        try:
            download(url, destination)
            validate(destination, expected_sha256)
            print(f"OK   {destination}")
        except (OSError, ValueError, urllib.error.URLError) as exc:
            failures.append(f"{destination}: {exc}")
            print(f"FAIL {failures[-1]}", file=sys.stderr)

    if failures:
        print(f"{len(failures)} file(s) failed validation", file=sys.stderr)
        return 1
    print(f"Validated {len(FILES)} parquet files under {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
