"""Exercise the real audit writer and both Analyzer lookup paths."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from ade.engine.trial_artifacts import _write_sft_candidate_pool_audit
from ade.tasks.data_selection.candidate_lookup import lookup_candidates, open_candidate_lookup


class CandidateLookupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root / "artifacts"
        folder.mkdir()
        self.pool = folder / "pool.jsonl"
        self.index = folder / "index.json"
        self.source = self.root / "source.jsonl"
        self.source.write_bytes(b"".join(
            json.dumps({
                "trajectory_id": key,
                "conversations": [
                    {"from": "user", "value": "question"},
                    {"from": "assistant", "value": key},
                ],
            }).encode() + b"\n" for key in ("alpha", "beta")
        ))
        _write_sft_candidate_pool_audit(self.pool, self.index, self.source, ["alpha"])
        self.manifest = self.root / "manifest.json"
        self.bind(True)

    def bind(self, indexed):
        artifacts = []
        for path, kind in [(self.pool, "candidate_pool"), (self.index, "candidate_pool_index")]:
            content = path.read_bytes()
            artifacts.append({
                "kind": kind,
                "path": "experiment/artifacts/" + path.name,
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
                "record_count": 2,
            })
        self.manifest.write_bytes(json.dumps({"artifacts": artifacts[:2 if indexed else 1]}).encode())

    def test_index_matches_scan(self):
        keys = ["beta", "alpha", "beta"]
        rows = lookup_candidates(self.root, keys)
        self.assertEqual([row["record_id"] for row in rows], keys)
        self.bind(False)
        self.assertEqual(lookup_candidates(self.root, keys), rows)

    def test_session_rechecks_requested_bytes(self):
        with open_candidate_lookup(self.root) as read:
            self.assertEqual(read(["alpha"])[0]["record_id"], "alpha")
            self.pool.write_bytes(self.pool.read_bytes().replace(b"alpha", b"gamma"))
            with self.assertRaisesRegex(ValueError, "digest"):
                read(["alpha"])

    def test_rejects_modified_index_and_manifest(self):
        pin = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        self.manifest.write_bytes(self.manifest.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "manifest"):
            lookup_candidates(self.root, ["alpha"], manifest_sha256=pin)
        self.index.write_bytes(self.index.read_bytes().replace(b"alpha", b"gamma"))
        with self.assertRaisesRegex(ValueError, "index bytes"):
            lookup_candidates(self.root, ["alpha"])

    def test_rejects_duplicate_source_identity(self):
        self.source.write_bytes(self.source.read_bytes() * 2)
        with self.assertRaisesRegex(ValueError, "unique"):
            _write_sft_candidate_pool_audit(self.pool, self.index, self.source, [])
