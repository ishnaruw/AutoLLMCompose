import json
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.eval.planner_reporting import annotate_rows, finalize_reports
from src.eval.ranking_metrics import (
    aggregate_matrices_with_counts,
    average_overlap,
    build_ranking_cases,
    jaccard_similarity,
    load_report_rows,
    rbo_score,
    spearman_full,
)


class DefinitionTests(unittest.TestCase):
    def test_hand_calculation(self):
        # Rank differences (-1, -2, 2, 1) give 1 - 6*10/(4*15).
        self.assertAlmostEqual(spearman_full("abcd", "cadb"), 0)
        # Agreements 0, 1/2, 2/3. RBO weights 1/2, 1/4, 1/4 including tail.
        self.assertAlmostEqual(average_overlap("abcd", "bdae", 3), 7 / 18)
        self.assertAlmostEqual(rbo_score("abcd", "bdae", 3, p=0.5), 7 / 24)
        self.assertAlmostEqual(jaccard_similarity("abcd", "bdae", 3), 1 / 2)

    def test_undefined_inputs(self):
        for metric in (average_overlap, rbo_score, jaccard_similarity, spearman_full):
            for left, right in [([], []), (["a", None], ["a", "b"]), ("aa", "ab")]:
                with self.assertRaises(ValueError):
                    metric(left, right)
        for metric in (average_overlap, rbo_score, jaccard_similarity):
            self.assertEqual(metric("ab", "abc"), 1)
            self.assertEqual(metric("abb", "abc", 2), 1)
            for k in (0, -1, 3):
                with self.assertRaises(ValueError):
                    metric("ab", "abc", k)
        for p in (0, 1):
            with self.assertRaises(ValueError):
                rbo_score("a", "a", p=p)
        for other in ("a", "ab"):
            with self.assertRaises(ValueError):
                spearman_full("a", other)
        self.assertTrue(aggregate_matrices_with_counts([])[0]["jaccard"].isna().all().all())


class PlannerReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run = Path(directory.name)
        self.rows = [
            {
                "Query_ID": "q01",
                "Mode": mode,
                "Sub Task": "1",
                "Mode Rank": rank,
                "Selected_API": api,
                "Functional Match (0/1)": int(rank == 1),
                "Selected for Planner": "Yes" if rank == 1 else "No",
            }
            for mode in ("no_qos", "qos_hybrid")
            for rank, api in enumerate("zab", 1)
        ]

    def evidence(self, mode, pool, choice):
        folder = self.run / mode
        folder.mkdir()
        (folder / "3_selected_s1.json").write_text(json.dumps([{"api_id": a} for a in pool]))
        steps = [{"subtask_id": 1, "api_id": choice}, {"subtask_id": 2, "api_id": "z"}]
        (folder / "4_planner.json").write_text(json.dumps({"primary_plan": {"steps": steps}}))

    def test_finalized_workbook_and_json(self):
        self.evidence("no_qos", "z", "z")
        self.evidence("qos_hybrid", "ab", "b")
        path = self.run / "rows.json"
        path.write_text(json.dumps(self.rows))
        workbook = self.run / "report.xlsx"
        finalize_reports(self.run, path, workbook)
        rows = json.loads(path.read_text())
        self.assertEqual([r["Selected for Planner"] for r in rows], ["Yes", "No", "No", "No", "Yes", "Yes"])
        self.assertEqual([r["In Primary Plan"] for r in rows], ["Yes", "No", "No", "No", "No", "Yes"])
        raw = pd.read_excel(workbook, sheet_name="Ranked APIs")
        self.assertEqual(raw["In evaluation top-K"].tolist(), ["Yes", "No", "No"] * 2)
        audit = []
        loaded = load_report_rows(workbook, self.run, audit=audit)
        self.assertEqual(loaded.selected_for_planner.tolist(), [1, 0, 0, 0, 1, 1])
        self.assertEqual(audit[1]["passed_outside_prefix"], ["a", "b"])

    def test_missing_and_empty_and_unranked(self):
        self.evidence("no_qos", [], "b")
        self.evidence("qos_hybrid", "x", "x")
        (self.run / "qos_hybrid/4_planner.json").unlink()
        audit = annotate_rows(self.rows, self.run)
        self.assertEqual(audit[0]["planned_not_passed"], ["b"])
        self.assertEqual(audit[1]["selected_ids"], ["x"])
        self.assertIsNone(audit[1]["passed_ids"])
        self.assertIsNone(audit[1]["planner_called"])
        self.assertIsNone(audit[1]["passed_unranked"])
        self.assertIsNone(audit[1]["planned_count"])
        self.assertEqual(self.rows[-1]["In Primary Plan"], "")

    def test_empty_plan_and_legacy_failures_do_not_confirm_invocation(self):
        self.evidence("no_qos", "z", "z")
        folder = self.run / "no_qos"
        for name, value in (
            ("planner_error.txt", "unknown stage"),
            ("planner_failure.json", '{"planner_called":"false"}'),
            ("planner_failure.json", "{"),
            ("4_planner.json", '{"primary_plan":{"steps":[]}}'),
        ):
            with self.subTest(name=name, value=value):
                path = folder / name
                path.write_text(value)
                audit = annotate_rows(self.rows, self.run)[0]
                self.assertEqual(audit["selected_ids"], ["z"])
                for key in ("planner_called", "passed_ids", "planned_ids"):
                    self.assertIsNone(audit[key])
                path.unlink()

    def test_unranked_input_after_confirmed_call(self):
        self.evidence("qos_hybrid", "x", "x")
        audit = annotate_rows(self.rows, self.run)
        self.assertEqual(audit[1]["passed_unranked"], ["x"])

    def test_fallback_before_planning(self):
        for row in self.rows:
            row["Functional Match (0/1)"] = 0
        annotate_rows(self.rows)
        self.assertTrue(all(r["Evaluation K"] == 5 and r["Selected for Planner"] == "" for r in self.rows))

    def test_duplicate_tail_excludes_only_spearman(self):
        self.rows[-1]["Selected_API"] = "z"
        self.rows[-1]["Functional Match (0/1)"] = 1
        path = self.run / "duplicates.xlsx"
        pd.DataFrame(self.rows).to_excel(path, index=False)
        loaded = load_report_rows(path, self.run)
        cases, _ = build_ranking_cases(loaded, selected_modes=["no_qos", "qos_hybrid"])
        self.assertEqual(cases[0].k, 1)
        matrices, counts = aggregate_matrices_with_counts(cases)
        self.assertEqual(counts["spearman"].loc["no_qos", "qos_hybrid"], 0)
        self.assertTrue(pd.isna(matrices["spearman"].loc["no_qos", "qos_hybrid"]))
        for metric in ("jaccard", "rbo", "average_overlap"):
            self.assertEqual(counts[metric].loc["no_qos", "qos_hybrid"], 1)

    def test_midrank_and_stable_prefix(self):
        self.rows[1]["Mode Rank"] = 1
        path = self.run / "legacy.xlsx"
        pd.DataFrame(self.rows).to_excel(path, index=False)
        loaded = load_report_rows(path, self.run)
        self.assertTrue(loaded.selected_for_planner.isna().all())
        cases, _ = build_ranking_cases(loaded, selected_modes=["no_qos", "qos_hybrid"])
        self.assertEqual(cases[0].top_lists["no_qos"], ["z"])
        matrices, _ = aggregate_matrices_with_counts(cases)
        # Centered ranks (-.5,-.5,1) and (-1,0,1) give 1.5/sqrt(3).
        self.assertAlmostEqual(matrices["spearman"].loc["no_qos", "qos_hybrid"], math.sqrt(3) / 2)
