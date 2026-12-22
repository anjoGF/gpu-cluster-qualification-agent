import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gpuqual.source_manifest import (
    MAX_FILE_BYTES, MAX_MANIFEST_BYTES, SOURCE_FILES, create_manifest, verify_manifest,
)

COMMIT = "a" * 40


class SourceManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in SOURCE_FILES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode("utf-8"))
        self.manifest = create_manifest(self.root, COMMIT)

    def test_deterministic_fixed_scope_and_raw_sha256(self):
        (self.root / "ignored.txt").write_text("not in scope")
        self.assertEqual(create_manifest(self.root, COMMIT), self.manifest)
        self.assertEqual(set(self.manifest["files"]), set(SOURCE_FILES))
        name = "configs/comparison.json"
        self.assertEqual(self.manifest["files"][name],
                         hashlib.sha256(name.encode()).hexdigest())
        self.assertIs(self.manifest["publication_eligible"], False)
        verify_manifest(self.root, COMMIT, self.manifest)

    def test_changed_config_or_source_is_rejected(self):
        for name in ("configs/comparison.json", "worker/train_ddp.py"):
            with self.subTest(name=name):
                path = self.root / name
                path.write_bytes(name.encode() + b"\n")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    verify_manifest(self.root, COMMIT, self.manifest)
                path.write_bytes(name.encode())

    def test_missing_required_file(self):
        (self.root / "worker/train_ddp.py").unlink()
        with self.assertRaises(ValueError):
            verify_manifest(self.root, COMMIT, self.manifest)

    def test_mismatched_or_invalid_commit(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_manifest(self.root, "b" * 40, self.manifest)
        for label in ("main", "a" * 39, "A" * 40, None):
            with self.subTest(label=label), self.assertRaises(ValueError):
                create_manifest(self.root, label)

    def test_manifest_cannot_expand_scope_or_omit_files(self):
        for key in ("../private.txt", "/tmp/other", "https://example.invalid/file"):
            with self.subTest(key=key):
                changed = copy.deepcopy(self.manifest)
                changed["files"][key] = "0" * 64
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    verify_manifest(self.root, COMMIT, changed)
        changed = copy.deepcopy(self.manifest)
        del changed["files"]["configs/comparison.json"]
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_manifest(self.root, COMMIT, changed)

    def test_rejects_claims_or_unknown_schema(self):
        for changed in (None, [], {"publication_eligible": 0},
                        dict(self.manifest, publication_eligible=True),
                        dict(self.manifest, status="measured"),
                        dict(self.manifest, schema="unknown")):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                verify_manifest(self.root, COMMIT, changed)

    def test_rejects_symlink_file_and_directory(self):
        config = self.root / "configs/comparison.json"
        other = self.root / "other"
        other.write_bytes(config.read_bytes())
        config.unlink()
        try:
            config.symlink_to(other)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaisesRegex(ValueError, "Symlink"):
            create_manifest(self.root, COMMIT)
        config.unlink()
        config.write_bytes(other.read_bytes())
        folder = self.root / "configs"
        folder.rename(self.root / "moved")
        folder.symlink_to(self.root / "moved", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            create_manifest(self.root, COMMIT)

    def test_rejects_oversized_file(self):
        (self.root / "configs/comparison.json").write_bytes(b"x" * (MAX_FILE_BYTES + 1))
        with self.assertRaisesRegex(ValueError, "byte limit"):
            create_manifest(self.root, COMMIT)

    def test_cli_roundtrip_and_invalid_json(self):
        # The temporary fixture checkout has only the fixed source files.
        # Import the CLI from the actual source checkout, not fixture bytes.
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
        # Invoke from the fixture root without importing its fixture package.
        command = [sys.executable, "-P", "-m", "gpuqual.source_manifest"]
        args = ["--source-commit", COMMIT]
        created = subprocess.run(command + ["create"] + args, cwd=self.root,
                                 env=env, capture_output=True, text=True)
        self.assertEqual(created.returncode, 0, created.stderr)
        self.assertEqual(json.loads(created.stdout), self.manifest)
        path = self.root / "manifest.json"
        path.write_text(created.stdout)
        verify = command + ["verify"] + args + [str(path)]
        checked = subprocess.run(verify, cwd=self.root, env=env,
                                 capture_output=True, text=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertEqual(json.loads(checked.stdout), {
            "status": "local_checksums_match", "publication_eligible": False,
        })
        for malformed in ('not JSON', '{"schema": "a", "schema": "b"}',
                          " " * (MAX_MANIFEST_BYTES + 1)):
            with self.subTest(size=len(malformed)):
                path.write_text(malformed)
                checked = subprocess.run(verify, cwd=self.root, env=env,
                                         capture_output=True, text=True)
                self.assertEqual(checked.returncode, 2, checked.stderr)
                self.assertEqual(checked.stdout, "")
