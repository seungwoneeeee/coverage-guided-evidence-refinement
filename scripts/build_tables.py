#!/usr/bin/env python3
"""Regenerate compact CSV tables from the archived aggregate JSON files."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBMITTED = ROOT / "results" / "raw" / "submitted"
SUPPLEMENTARY = ROOT / "results" / "raw" / "supplementary"
RESULTS = ROOT / "results"


def load_row(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError(f"Expected one aggregate row in {path}")
    return payload[0]


def write_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_selector_table() -> None:
    rows = []
    for dataset in ("hotpotqa", "2wiki"):
        for slug, label in (
            ("greedy", "Greedy cover"),
            ("bm25_sum", "BM25 sum"),
            ("bm25_avg", "BM25 average"),
            ("hit_count", "Hit count"),
        ):
            row = load_row(SUBMITTED / f"selector_{dataset}_{slug}.json")
            rows.append(
                {
                    "dataset": dataset,
                    "selector": label,
                    "n_questions": row["n_questions"],
                    "EM": row["EM"],
                    "F1": row["F1"],
                    "Precision": row["Precision"],
                    "Recall": row["Recall"],
                    "setting": "earlier_b_lite_selector_ablation",
                }
            )
    write_rows(
        RESULTS / "table2_selector.csv",
        ["dataset", "selector", "n_questions", "EM", "F1", "Precision", "Recall", "setting"],
        rows,
    )


def build_answer_table() -> None:
    rows = []
    for dataset in ("hotpotqa", "2wiki"):
        sources = (
            ("original_query_bm25", "Original-query BM25"),
            ("greedy", "Greedy baseline"),
            ("local_repair", "Greedy + local repair"),
        )
        baseline = load_row(SUBMITTED / f"main_{dataset}_greedy.json")
        for slug, label in sources:
            row = load_row(SUBMITTED / f"main_{dataset}_{slug}.json")
            rows.append(
                {
                    "dataset": dataset,
                    "method": label,
                    "n_questions": row["n_questions"],
                    "EM": row["EM"],
                    "F1": row["F1"],
                    "delta_EM_vs_greedy": row["EM"] - baseline["EM"] if slug == "local_repair" else "",
                    "delta_F1_vs_greedy": row["F1"] - baseline["F1"] if slug == "local_repair" else "",
                    "final_document_budget": 5,
                }
            )
    write_rows(
        RESULTS / "table3_answer.csv",
        [
            "dataset",
            "method",
            "n_questions",
            "EM",
            "F1",
            "delta_EM_vs_greedy",
            "delta_F1_vs_greedy",
            "final_document_budget",
        ],
        rows,
    )


def build_evidence_table() -> None:
    rows = []
    for dataset in ("hotpotqa", "2wiki"):
        for slug, label in (("greedy", "Greedy baseline"), ("local_repair", "Greedy + local repair")):
            row = load_row(SUBMITTED / f"main_{dataset}_{slug}.json")
            rows.append(
                {
                    "dataset": dataset,
                    "method": label,
                    "supporting_title_recall": row["supporting_title_recall_after"],
                    "supporting_fact_recall": row["supporting_fact_recall_after"],
                    "uncovered_ratio": row["avg_uncovered_ratio_after"],
                    "recovered_gold_titles": row["recovered_gold_title_total"],
                    "recovered_gold_facts": row["recovered_gold_fact_total"],
                }
            )
    write_rows(
        RESULTS / "table4_5_evidence.csv",
        [
            "dataset",
            "method",
            "supporting_title_recall",
            "supporting_fact_recall",
            "uncovered_ratio",
            "recovered_gold_titles",
            "recovered_gold_facts",
        ],
        rows,
    )


def build_supplementary_table() -> None:
    rows = []
    for path in sorted(SUPPLEMENTARY.glob("*.json")):
        row = load_row(path)
        dataset = "2wiki" if "2wiki" in path.name else "hotpotqa"
        rows.append(
            {
                "source": path.name,
                "dataset": dataset,
                "n_questions": row["n_questions"],
                "repair_mode": row.get("repair_mode", "none"),
                "repair_max_subquestions": row.get("repair_max_subqs", 0),
                "repair_document_budget": row.get("repair_doc_budget", 0),
                "EM": row["EM"],
                "F1": row["F1"],
                "repair_applied_questions": row.get("repair_applied_questions", 0),
                "repair_query_attempts": row.get("repair_query_attempts", 0),
                "repair_documents_added": row.get("repair_docs_added_total", 0),
            }
        )
    write_rows(
        RESULTS / "post_submission_controls.csv",
        [
            "source",
            "dataset",
            "n_questions",
            "repair_mode",
            "repair_max_subquestions",
            "repair_document_budget",
            "EM",
            "F1",
            "repair_applied_questions",
            "repair_query_attempts",
            "repair_documents_added",
        ],
        rows,
    )


def main() -> None:
    build_selector_table()
    build_answer_table()
    build_evidence_table()
    build_supplementary_table()
    print("Wrote four CSV tables under results/.")


if __name__ == "__main__":
    main()
