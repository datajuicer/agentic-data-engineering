"""Offline regressions for fixed-pool source identity."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


# Load the standalone builder without importing the training runtime.
path = Path(__file__).resolve().parents[1] / "ade/tasks/data_selection/fixed_pool.py"
spec = importlib.util.spec_from_file_location("fixed_pool", path)
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)


class SourceIdentityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "pool.jsonl"
        self.original = self.write("A")
        self.loader = Mock()
        self.loader.return_value.apply_chat_template.return_value = [[1, 2]]
        module = Mock()
        module.AutoTokenizer.from_pretrained = self.loader
        modules = patch.dict(sys.modules, transformers=module)
        modules.start()
        self.addCleanup(modules.stop)
        self.model = Path(tmp.name)
        (self.model / "tokenizer.json").write_bytes(b"{}")
        (self.model / "tokenizer_config.json").write_bytes(
            b'{"tokenizer_class":"PreTrainedTokenizerFast"}'
        )

    def write(self, answer):
        row = {"conversations": [
            {"from": "user", "value": "question"},
            {"from": "assistant", "value": "<think>x</think>" + answer},
        ]}
        raw = (json.dumps(row) + "\n").encode()
        self.source.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def build(self, **kwargs):
        return pool.build_fixed_pool(str(self.source), str(self.model), "system", **kwargs)

    def test_same_path_size_and_mtime(self):
        stat = self.source.stat()
        _, first, stats = self.build()
        stats["source_rows"] = 0
        self.assertEqual(self.build()[2]["source_rows"], 1)
        self.loader.assert_called_once()
        replacement = self.write("B")
        os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(self.source.stat().st_size, stat.st_size)
        _, second, stats = self.build()
        self.assertNotEqual(first, second)
        self.assertEqual(stats["fixed_training_data_sha256"], replacement)
        self.assertEqual(self.loader.call_count, 2)

    def test_pin_rechecked_on_warm_cache(self):
        self.build(expected_sha256=self.original.upper())
        self.write("B")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.build(expected_sha256=self.original)
        self.loader.assert_called_once()

    def test_changed_between_hash_and_read(self):
        original_open = pool.FileIO

        def replace_before_read(*args):
            self.write("B")
            return original_open(*args)

        with patch.object(pool, "FileIO", replace_before_read):
            with self.assertRaisesRegex(ValueError, "changed while"):
                self.build()
        self.assertEqual(self.build()[2]["source_rows"], 1)

    def test_tokenizer_replacement(self):
        self.build()
        (self.model / "tokenizer.json").write_bytes(b'{"changed":true}')
        self.build()
        self.assertEqual(self.loader.call_count, 2)

    def test_unicode_separator_inside_record(self):
        self.source.write_bytes(self.source.read_bytes().replace(
            b"question", "one\u2028two".encode()
        ))
        self.assertEqual(self.build()[2]["source_rows"], 1)

    def test_invalid_pin(self):
        for bad in (True, "", "z" * 64, "a" * 63):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.build(expected_sha256=bad)
        self.loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
