from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate_local_repair import (  # noqa: E402
    answer_f1_score,
    evaluate_answer_prediction,
    f1_score,
    normalize_answer,
    write_evaluation_artifacts,
)


class MetricTests(unittest.TestCase):
    def test_normalization(self) -> None:
        self.assertEqual(normalize_answer("The Eiffel Tower!"), "eiffel tower")

    def test_f1(self) -> None:
        self.assertAlmostEqual(f1_score("New York City", "New York"), 0.8)

    def test_categorical_answer_mismatch(self) -> None:
        scores = evaluate_answer_prediction("yes", "no")
        self.assertEqual(
            scores,
            {"EM": 0.0, "F1": 0.0, "Precision": 0.0, "Recall": 0.0},
        )

    def test_multiple_gold_answers_and_aliases(self) -> None:
        scores = answer_f1_score(
            "NYC",
            ["New York", "New York City"],
            ground_truth_id="Q60",
            alias_getter=lambda _: ["NYC"],
        )
        self.assertEqual(
            scores,
            {"f1": 1.0, "precision": 1.0, "recall": 1.0},
        )


class ReleaseArtifactTests(unittest.TestCase):
    def test_source_map_covers_curated_aggregates(self) -> None:
        manifest = ROOT / "results" / "raw" / "SHA256SUMS"
        checksummed = {line.split(maxsplit=1)[1] for line in manifest.read_text().splitlines()}
        with (ROOT / "results" / "raw" / "SOURCE_MAP.tsv").open(
            encoding="utf-8", newline=""
        ) as handle:
            mapped = {row["curated_path"] for row in csv.DictReader(handle, delimiter="\t")}
        self.assertEqual(mapped, checksummed)

    def test_details_sidecar_is_opt_in(self) -> None:
        rows = [{"mode": "test", "EM": 1.0, "details": [{"qid": "q1"}]}]
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "result.json"
            write_evaluation_artifacts(str(output), rows)
            self.assertTrue((Path(temp_dir) / "result.result.tsv").is_file())
            self.assertFalse((Path(temp_dir) / "result.details.txt").exists())

    def test_curated_aggregate_checksums(self) -> None:
        manifest = ROOT / "results" / "raw" / "SHA256SUMS"
        for line in manifest.read_text(encoding="utf-8").splitlines():
            expected, relative_path = line.split(maxsplit=1)
            payload = (ROOT / relative_path).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), expected, relative_path)

    def test_submitted_aggregate_count_and_shape(self) -> None:
        paths = sorted((ROOT / "results" / "raw" / "submitted").glob("*.json"))
        self.assertEqual(len(paths), 14)
        for path in paths:
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertIsInstance(payload, list)
            self.assertEqual(len(payload), 1)
            self.assertIn("EM", payload[0])
            self.assertIn("F1", payload[0])

    def test_main_deltas_match_submitted_values(self) -> None:
        expected = {
            "hotpotqa": (0.0035111411208642584, 0.0039605307104882415),
            "2wiki": (0.005168575063613234, 0.00582018605157919),
        }
        for dataset, (expected_em, expected_f1) in expected.items():
            baseline = json.loads(
                (ROOT / "results" / "raw" / "submitted" / f"main_{dataset}_greedy.json").read_text()
            )[0]
            repair = json.loads(
                (ROOT / "results" / "raw" / "submitted" / f"main_{dataset}_local_repair.json").read_text()
            )[0]
            self.assertAlmostEqual(repair["EM"] - baseline["EM"], expected_em)
            self.assertAlmostEqual(repair["F1"] - baseline["F1"], expected_f1)

    def test_no_machine_specific_path_in_release_text(self) -> None:
        # Construct the tokens so this test does not flag its own source text.
        forbidden = ("/" + "mnt" + "/ssd0/", "wjdtmddnjs" + "7867")
        ignored_parts = {
            ".git",
            ".mypy_cache",
            ".pytest_cache",
            ".ruff_cache",
            ".venv",
            "__pycache__",
            "artifacts",
            "checkpoints",
            "data",
            "models",
            "outputs",
            "venv",
        }
        for path in ROOT.rglob("*"):
            if not path.is_file() or ignored_parts.intersection(path.parts):
                continue
            if path.suffix.lower() not in {".py", ".sh", ".md", ".json", ".txt", ".csv"} and path.name not in {
                "LICENSE",
                ".gitignore",
            }:
                continue
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, text, path)


if __name__ == "__main__":
    unittest.main()
