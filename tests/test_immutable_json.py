"""Regression checks for immutable Engine JSON publication."""

import hashlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

from ade.engine.storage import object_store

from ade.engine.storage.object_store import FileEngineObjectStore


class ImmutableJSONTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = FileEngineObjectStore(tmp.name)
        self.uri = "engine://tests/value.json"

    def test_nested_types(self):
        for i, (old, new) in enumerate([(True, 1), (0, False), (1, 1.0), (False, 0)]):
            with self.subTest(old=old, new=new):
                uri = f"engine://tests/{i}.json"
                self.store.put_json(uri, [{"value": old}])
                before = self.store.read_bytes(uri)
                with self.assertRaisesRegex(ValueError, "immutable"):
                    self.store.put_json_with_digest(uri, [{"value": new}])
                self.assertEqual(self.store.read_bytes(uri), before)

    def test_equivalent_retry_hashes_original_bytes(self):
        original = b'{"z":true,"a":[1]}'
        self.store.put_bytes(self.uri, original)
        digest = self.store.put_json_with_digest(self.uri, {"a": [1], "z": True})
        self.assertEqual(digest, hashlib.sha256(original).hexdigest())
        self.assertEqual(self.store.read_bytes(self.uri), original)

    def test_conflicting_publishers(self):
        ready = Barrier(2, timeout=10)

        original = object_store._publish

        def simultaneous_write(*args, **kwargs):
            # Both callers must observe the missing object before either links it.
            ready.wait()
            return original(*args, **kwargs)

        def publish(value):
            try:
                return self.store.put_json_with_digest(self.uri, {"x": value})
            except ValueError as exc:
                self.assertIn("immutable", str(exc))
                return None

        with patch.object(object_store, "_publish", simultaneous_write):
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(publish, (True, 1)))
        winner = self.store.read_json(self.uri)["x"]
        index = 0 if type(winner) is bool else 1
        digest = hashlib.sha256(self.store.read_bytes(self.uri)).hexdigest()
        self.assertEqual(results[index], digest)
        self.assertIsNone(results[1 - index])


if __name__ == "__main__":
    unittest.main()
