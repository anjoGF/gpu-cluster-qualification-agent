"""Local source/config byte fingerprints; never execution or publication evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SCHEMA = "gpuqual-source-manifest/1"
# Versioned fixed scope: no path from a manifest is ever used for filesystem I/O.
SOURCE_FILES = (
    "configs/comparison.json",
    "gpuqual/__init__.py",
    "gpuqual/__main__.py",
    "gpuqual/evidence.py",
    "gpuqual/lifecycle.py",
    "gpuqual/nccl_evidence.py",
    "gpuqual/source_manifest.py",
    "worker/collect_inventory.sh",
    "worker/train_ddp.py",
    "worker/training_plan.py",
)
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_MANIFEST_BYTES = 64 * 1024


def _read_bounded(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular non-symlink file: {path}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"File exceeds byte limit: {path}")
    return data


def _digest(root: Path, relative: str) -> str:
    path = root
    for part in relative.split("/"):
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Symlink not allowed in source scope: {relative}")
    return hashlib.sha256(_read_bounded(path, MAX_FILE_BYTES)).hexdigest()


def create_manifest(root: Path, source_commit: str) -> dict[str, Any]:
    """Fingerprint fixed local files, recording an operator-supplied commit label."""
    if not isinstance(source_commit, str) or not re.fullmatch("[0-9a-f]{40}", source_commit):
        raise ValueError("source_commit must be a full lowercase 40-hex commit SHA")
    if not root.is_dir():
        raise ValueError("Expected a local checkout directory")
    return {
        "schema": SCHEMA,
        "status": "local_checksums_not_execution_evidence",
        "source_commit": source_commit,
        "files": {name: _digest(root, name) for name in SOURCE_FILES},
        "publication_eligible": False,
    }


def verify_manifest(root: Path, source_commit: str, manifest: object) -> None:
    """Reject altered files, scope, metadata or expected commit label."""
    if not isinstance(manifest, dict) or manifest.get("publication_eligible") is not False:
        raise ValueError("Invalid source manifest")
    expected = create_manifest(root, source_commit)
    if manifest != expected:
        raise ValueError("Source manifest mismatch")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate manifest key")
        result[key] = value
    return result


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("create", "verify"):
        sub = commands.add_parser(command)
        sub.add_argument("--source-commit", required=True, help="Expected full checkout SHA")
        if command == "verify":
            sub.add_argument("manifest", type=Path, help="Local manifest JSON file")
    args = parser.parse_args()
    try:
        if args.command == "create":
            result = create_manifest(Path.cwd(), args.source_commit)
        else:
            data = json.loads(_read_bounded(args.manifest, MAX_MANIFEST_BYTES),
                              object_pairs_hook=_unique_object)
            verify_manifest(Path.cwd(), args.source_commit, data)
            result = {"status": "local_checksums_match", "publication_eligible": False}
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    cli()
