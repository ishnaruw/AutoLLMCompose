"""Independent replay of audit item 24 on the optional local reference corpus."""

import json
import statistics
import unittest
from itertools import combinations
from pathlib import Path

import pandas as pd

from src.eval.ranking_metrics import MODE_ORDER, evaluate_parent_runs

ROOT = Path(__file__).resolve().parents[1] / "results/logs/RUNS_MAY_31_NEW_5/fireworks_gpt-oss-120b"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ids(path):
    return [row["api_id"] for row in read(path)]


def reference_scores(a, b, k):
    # Only used for complete, untied permutations in this experiment.
    n = len(a)
    squared = sum((i - b.index(api)) ** 2 for i, api in enumerate(a))
    agreements = [sum(api in b[:d] for api in a[:d]) / d for d in range(1, k + 1)]
    # Recursing backwards starts with the extrapolated tail at depth K.
    rbo = agreements[-1]
    for agreement in reversed(agreements[:-1]):
        rbo = 0.1 * agreement + 0.9 * rbo
    return {
        "spearman": 1 - 6 * squared / (n * (n * n - 1)),
        "jaccard": agreements[-1] / (2 - agreements[-1]),
        "average_overlap": statistics.mean(agreements),
        "rbo": rbo,
    }


@unittest.skipUnless((ROOT / "ranking_eval").is_dir(), "local thesis experiment unavailable")
class SavedEvaluationTests(unittest.TestCase):
    def test_trace_and_reference_matrices(self):
        bundle = evaluate_parent_runs(ROOT)
        self.assertEqual(len(bundle.cases), 45)
        self.assertEqual(len(bundle.planner_audit), 180)
        self.assertEqual(len(bundle.raw_rows), 7200)
        expected = {}
        for (run, query, sid), rows in bundle.raw_rows.groupby(["run_dir", "query_id", "subtask_id"]):
            run = Path(run)
            retrieved = ids(run / f"1_retriever_s{sid}.json")
            refined = read(run / "evaluation" / f"query_{query}_retrieval_functional_match_rows.json")
            labels = {
                row["Selected_API"]: row["Functional Match (0/1)"]
                for row in refined
                if str(row["Sub Task"]) == sid
            }
            self.assertCountEqual(retrieved, list(labels))
            k = sum(labels.values()) or 5
            ranks = {}
            for mode in MODE_ORDER:
                ranked = rows[rows["mode"] == mode].sort_values("mode_rank")
                ranks[mode] = ids(run / mode / f"2_ranked_s{sid}.json")
                self.assertCountEqual(ranks[mode], retrieved)
                self.assertEqual(ranks[mode], ranked.api_id.tolist())
                self.assertEqual(ranks[mode], [retrieved[int(i) - 1] for i in ranked["Retrieved Rank"]])
                self.assertEqual(ranked.functional_match_label.tolist(), [labels[a] for a in ranks[mode]])
                self.assertEqual(
                    ranked.loc[ranked.in_evaluation_top_k == 1, "api_id"].tolist(), ranks[mode][:k]
                )
                passed = ids(run / mode / f"3_selected_s{sid}.json")
                steps = read(run / mode / "4_planner.json")["primary_plan"]["steps"]
                planned = [r["api_id"] for r in steps if str(r["subtask_id"]) == sid]
                self.assertEqual(len(passed), 1)
                self.assertEqual(passed, planned)
                for flag in ("selected_for_planner", "passed_to_planner", "in_primary_plan"):
                    self.assertEqual(ranked.loc[ranked[flag] == 1, "api_id"].tolist(), passed)
            for left, right in combinations(MODE_ORDER, 2):
                for name, score in reference_scores(ranks[left], ranks[right], k).items():
                    expected.setdefault((name, left, right), []).append(score)
        for (name, left, right), scores in expected.items():
            self.assertEqual(len(scores), 45)
            self.assertEqual(bundle.pairwise_counts[name].loc[left, right], 45)
            self.assertAlmostEqual(bundle.matrices[name].loc[left, right], statistics.mean(scores), places=12)
        for name, matrix in bundle.matrices.items():
            original = pd.read_csv(ROOT / "ranking_eval" / f"{name}_matrix.csv", index_col=0)
            pd.testing.assert_frame_equal(matrix, original, check_exact=False, atol=1e-12, rtol=0)
