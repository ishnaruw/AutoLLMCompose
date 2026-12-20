"""Offline dashboard checks against the corrected item #24 CSV export."""
import json

import pandas as pd
import pytest

from src.eval.ranking_metrics import MODE_ORDER, aggregate_matrices_with_counts
from src.ui.ranking_reports import SAVED_REPORTS, load_saved_reports, planner_view


@pytest.fixture(scope="module")
def saved():
    if not (SAVED_REPORTS / "planner_reconciliation.csv").is_file():
        pytest.skip("Local item #24 export unavailable")
    return load_saved_reports(SAVED_REPORTS, tuple(MODE_ORDER))


def test_saved_dashboard_matches_filtered_calculation(saved):
    assert len(saved.cases) == 45
    matrices, counts = aggregate_matrices_with_counts(saved.cases, p=saved.rbo_p)
    for metric, matrix in matrices.items():
        pd.testing.assert_frame_equal(saved.matrices[metric], matrix, atol=1e-12, rtol=0)
        pd.testing.assert_frame_equal(saved.pairwise_counts[metric], counts[metric])

    queries = saved.raw_rows.query_id.unique()
    tasks = saved.raw_rows.subtask_id.unique()
    exported = planner_view(saved, MODE_ORDER, queries, tasks, SAVED_REPORTS)
    calculated = planner_view(saved, MODE_ORDER, queries, tasks)
    for actual, expected in zip(exported, calculated, strict=True):
        pd.testing.assert_frame_equal(actual, expected)
    summary, pairs, detail = exported
    original_pairs = pd.read_csv(SAVED_REPORTS / "planner_pairwise.csv")
    pd.testing.assert_frame_equal(pairs, original_pairs)
    assert (summary.selected == 45).all()
    assert len(detail) == 180 and len(pairs) == 6
    assert (summary.top_k == 321).all()
    assert (summary.passed == 45).all() and (summary.planned == 45).all()


def test_dashboard_filters_plan_evidence_by_mode_query_and_subtask(saved):
    modes = ["qos_pure_llm", "qos_hybrid"]
    summary, pairs, detail = planner_view(saved, modes, ["q01"], ["1"], SAVED_REPORTS)
    assert set(summary["mode"]) == set(modes)
    assert (summary.top_k == 17).all() and (summary.passed == 1).all()
    assert pairs[["compared", "same_plan_ids"]].values.tolist() == [[1, 0]]
    hybrid = detail[detail["mode"] == "qos_hybrid"].iloc[0]
    case = next(case for case in saved.cases if case.query_id == "q01" and case.subtask_id == "1")
    assert json.loads(hybrid.planned_ids) == [case.ranked_lists["qos_hybrid"][2]]
    assert planner_view(saved, modes, ["q01"], [], SAVED_REPORTS) is None


def test_failed_workflow_export_keeps_pool_inputs_and_plan_separate(tmp_path):
    from src.eval.ranking_metrics import evaluate_parent_runs
    from src.eval.run_ranking_eval import _write_outputs

    run = tmp_path / "q01_test"
    modes = ["no_qos", "qos_hybrid"]
    rows = []
    for mode, called in zip(modes, [False, True]):
        folder = run / mode
        folder.mkdir(parents=True)
        (folder / "3_selected_s1.json").write_text(json.dumps([{"api_id": "a"}, {"api_id": "b"}]))
        (folder / "planner_failure.json").write_text(json.dumps({"planner_called": called}))
        for rank, api in enumerate("abc", 1):
            rows.append(dict(query_id="q01", mode=mode, subtask_id="1", mode_rank=rank,
                             api_id=api, functional_match_label=int(rank == 1)))
    pd.DataFrame(rows).to_excel(run / "candidate_api_rankings.xlsx", index=False)
    export = tmp_path / "ranking_eval"
    _write_outputs(evaluate_parent_runs(tmp_path, selected_modes=modes), export)
    saved = load_saved_reports(export, tuple(modes))
    assert saved.raw_rows.groupby("mode").selected_for_planner.sum().tolist() == [2, 2]
    assert saved.raw_rows.groupby("mode").passed_to_planner.sum().tolist() == [0, 2]
    assert saved.raw_rows.in_primary_plan.sum() == 0
    for directory in (export, None):
        summary, pairs, detail = planner_view(saved, modes, ["q01"], ["1"], directory)
        counts = summary.set_index("mode")[["selected", "passed", "planned"]]
        assert counts.loc["no_qos"].tolist() == [2, 0, 0]
        assert counts.loc["qos_hybrid"].tolist() == [2, 2, 0]
        assert pairs.compared.tolist() == [0]
        assert pd.isna(pairs.agreement.iloc[0])
        detail = detail.set_index("mode")
        assert json.loads(detail.at["no_qos", "selected_ids"]) == ["a", "b"]
        assert json.loads(detail.at["no_qos", "passed_ids"]) == []
        assert json.loads(detail.at["qos_hybrid", "passed_ids"]) == ["a", "b"]
        assert json.loads(detail.at["qos_hybrid", "planned_ids"]) == []
