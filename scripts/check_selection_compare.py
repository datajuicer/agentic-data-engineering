"""Exercise selection comparison with temporary, manifest-backed Trial Records."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ade.harness.cli import main
from ade.harness.selection_compare import compare_selections
from ade.memory.layout import RunLayout
from ade.memory.records import TrialRecordStore


class SelectionComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = TrialRecordStore(RunLayout(self.root))
        self.a = self.record("p001", ["b", "a"])
        self.b = self.record("p002", ["c", "b"], tokens=60)

    def record(self, plan, ids, *, tokens=40, source="pool.jsonl", status="verified"):
        key = dict(run_id="run", coordinator_id="c001", plan_id=plan, trial_id="t001")
        self.store.create(**key, created_revision=1, plan_memory_basis="PM000", run_memory_basis="RM000")
        report = {
            "schema_version": "ade.data_selection_realization.v1",
            "realization_status": status,
            "candidate_pool": {"source": source, "stats": {"training_rows": 5}},
            "selection": {
                "selected_ids": ids,
                "selection_size": len(ids),
                "total_tokens": tokens,
                "statistics": {"length_bins": {"le_4096": len(ids)}},
            },
            "selected_rows": [{"instruction": "private text"} for _ in ids],
        }
        self.store.admit(
            **key, transition_id="test", source_ref="fixture",
            files={"realization/final-realization.json": json.dumps(report).encode()},
        )
        return f"c001/{plan}/t001"

    def test_cli_membership_and_frequency(self):
        extra = self.record("p003", ["b", "d"], status="unverified")
        stdout = StringIO()
        with redirect_stdout(stdout):
            code = main([
                "--runs-root", str(self.root), "selection", "compare", "--run-id", "run",
                "--trial-a", self.a, "--trial-b", self.b,
                "--frequency-trial", extra, "--frequency-trial", extra,
            ])
        self.assertEqual(code, 0)
        self.assertNotIn("private text", stdout.getvalue())
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["shared_ids"], ["b"])
        self.assertEqual(result["removed_ids"], ["a"])
        self.assertEqual(result["added_ids"], ["c"])
        self.assertEqual(result["jaccard_similarity"], 1 / 3)
        self.assertEqual(result["mean_token_length_change"], 10)
        self.assertEqual(result["selection_frequency"], {"a": 1, "b": 3, "c": 1, "d": 1})
        self.assertEqual(result["frequency_trial_status"][extra], "unverified")

    def test_equal_summaries_can_hide_disjoint_sets(self):
        other = self.record("p003", ["c", "d"])
        result = compare_selections(self.root, "run", self.a, other)
        self.assertEqual(result["jaccard_similarity"], 0)
        self.assertEqual(result["mean_token_length_change"], 0)
        self.assertEqual(result["removed_ids"], ["a", "b"])
        self.assertEqual(result["added_ids"], ["c", "d"])

    def test_membership_ignores_order_and_deduplicates_trials(self):
        reverse = self.record("p003", ["a", "b"])
        result = compare_selections(self.root, "run", self.a, reverse, frequency_trials=[self.a])
        self.assertEqual(result["jaccard_similarity"], 1)
        self.assertEqual(result["selection_frequency"], {"a": 2, "b": 2})

    def test_partial_annotations(self):
        path = self.root / "metadata.jsonl"
        line = '{"trajectory_id":"a","source":"s","difficulty":"unlabeled"}\n'
        path.write_text(line, encoding="utf-8")
        result = compare_selections(self.root, "run", self.a, self.b, metadata=path)
        labels = result["annotations"]
        self.assertEqual(labels["removed"]["source"]["counts"], {"s": 1})
        self.assertEqual(labels["a"]["difficulty"]["missing"], 2)
        self.assertEqual(labels["added"]["source"]["missing"], 1)
        path.write_text(line * 2, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate trajectory_id"):
            compare_selections(self.root, "run", self.a, self.b, metadata=path)

    def test_rejects_mismatched_pools_and_invalid_ids(self):
        other = self.record("p003", ["a", "c"], source="other.jsonl")
        duplicate = self.record("p004", ["a", "a"])
        with self.assertRaisesRegex(ValueError, "candidate pool differs"):
            compare_selections(self.root, "run", self.a, self.b, frequency_trials=[other])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare_selections(self.root, "run", self.a, duplicate)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            compare_selections(self.root, "run", self.a, "../p001/t001")

    def test_cli_rejects_modified_record_without_partial_output(self):
        record = self.store.layout.trial_record_dir("run", "c001", "p002", "t001")
        (record / "realization/final-realization.json").write_text("{}", encoding="utf-8")
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main([
                "--runs-root", str(self.root), "selection", "compare", "--run-id", "run",
                "--trial-a", self.a, "--trial-b", self.b,
            ])
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("Trial Record content is invalid", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
