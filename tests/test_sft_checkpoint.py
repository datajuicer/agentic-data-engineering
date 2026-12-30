"""Finalization must validate the checkpoint handed to evaluation."""

import json
from pathlib import Path
import tempfile
import unittest

from ade.engine.execution.sft_checkpoint import _materialize_final_sft_checkpoint


class FinalCheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / "trainer_state.json"
        self.state.write_bytes(b'{"global_step":8,"epoch":2.0}')
        self.normal = self.root / "epoch-002"
        self.normal.mkdir()
        self.weights = self.normal / "model.safetensors"
        self.weights.write_bytes(b"fixture")
        self.position = self.normal / "checkpoint_position.json"
        self.position.write_bytes(b'{"train_step":8,"epoch":2}')

    def finish(self):
        return _materialize_final_sft_checkpoint(self.root, final_step=8, final_epoch=2)

    def test_matching_and_normalized_only(self):
        self.assertEqual(self.finish(), self.normal)
        self.state.unlink()
        self.assertEqual(self.finish(), self.normal)

    def test_conflicting_position(self):
        for step, epoch in [(7, 2), (8, 1), (8.0, 2), (8, True)]:
            self.position.write_bytes(json.dumps({"train_step": step, "epoch": epoch}).encode())
            with self.subTest(step=step, epoch=epoch), self.assertRaises(RuntimeError):
                self.finish()

    def test_missing_or_malformed_position(self):
        self.position.unlink()
        with self.assertRaises(RuntimeError):
            self.finish()
        self.position.write_bytes(b"{")
        with self.assertRaises(RuntimeError):
            self.finish()

    def test_conflicting_root_state(self):
        self.state.write_bytes(b'{"global_step":7,"epoch":2}')
        with self.assertRaises(RuntimeError):
            self.finish()

    def test_native_checkpoint_conflict(self):
        native = self.root / "checkpoint-8"
        self.normal.rename(native)
        (native / "checkpoint_position.json").unlink()
        state = native / "trainer_state.json"
        state.write_bytes(b'{"global_step":7,"epoch":2}')
        with self.assertRaises(RuntimeError):
            self.finish()
        state.write_bytes(self.state.read_bytes())
        self.assertEqual(self.finish(), native)

    def test_root_only(self):
        self.weights.replace(self.root / self.weights.name)
        self.position.unlink()
        self.normal.rmdir()
        target = self.finish()
        self.assertEqual(target, self.root / "checkpoint-8")
        self.assertEqual((target / self.state.name).read_bytes(), self.state.read_bytes())
        self.assertEqual(self.finish(), target)
