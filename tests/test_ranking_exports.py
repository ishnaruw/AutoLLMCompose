"""Check cross-stage and export behavior on tiny, local experiment fixtures."""

import json

import pandas as pd
import pytest

from src.eval.ranking_metrics import aggregate_matrices_with_counts, build_ranking_cases, evaluate_parent_runs
from src.eval.run_ranking_eval import _write_outputs


MODES = ["no_qos", "qos_hybrid"]


def _rows():
    return pd.DataFrame(
        dict(
            run_dir="q01_run",
            report_path="report.xlsx",
            query_id="q01",
            subtask_id="1",
            mode=mode,
            api_id=api,
            mode_rank=rank,
            functional_match_label=int(rank <= 2),
        )
        for mode in MODES
        for rank, api in enumerate("abc", 1)
    )


@pytest.mark.parametrize("problem", ["constant", "short", "different_set", "duplicate_prefix"])
def test_metric_specific_denominators(problem):
    frame = _rows()
    if problem == "constant":
        frame.loc[:2, "mode_rank"] = 1
    elif problem == "short":
        frame = frame.drop([1, 2])
    elif problem == "different_set":
        frame.loc[1, "api_id"] = "d"
    else:
        frame.loc[1, "api_id"] = "a"
    cases, _ = build_ranking_cases(frame, selected_modes=MODES)
    assert len(cases) == 1
    matrices, counts = aggregate_matrices_with_counts(cases)
    available = problem in {"constant", "different_set"}
    for name, matrix in matrices.items():
        expected = available and name != "spearman"
        assert counts[name].loc[tuple(MODES)] == int(expected)
        assert pd.isna(matrix.loc[tuple(MODES)]) == (not expected)
    if problem == "different_set":
        # [a,d] and [a,b] share the first result. At depth two agreement is 1/2.
        assert matrices["jaccard"].loc[tuple(MODES)] == pytest.approx(1 / 3)
        assert matrices["average_overlap"].loc[tuple(MODES)] == pytest.approx(0.75)
        assert matrices["rbo"].loc[tuple(MODES)] == pytest.approx(0.55)


def test_filtered_modes_keep_hybrid_depth_and_legacy_fallback():
    frame = _rows()
    extra = frame[frame["mode"] == "no_qos"].assign(mode="qos_topsis", functional_match_label=0)
    frame = pd.concat([frame, extra], ignore_index=True).assign(planner_selection_k=1)
    selected = ["no_qos", "qos_topsis"]
    cases, _ = build_ranking_cases(frame, selected_modes=selected)
    assert cases[0].k == 2
    legacy = frame[frame["mode"].isin(selected)]
    cases, _ = build_ranking_cases(legacy, selected_modes=selected)
    assert cases[0].k == 1
    cases, _ = build_ranking_cases(
        legacy.assign(planner_selection_k=[1, 1, 1, 2, 2, 2]), selected_modes=selected
    )
    assert cases[0].k_fallback_used and cases[0].k == 5


def test_export_distinguishes_candidate_and_plan_denominators(tmp_path):
    # Identical rankings. Plans agree on one subtask, differ on another,
    # have an empty plan on the third, and a corrupt artifact on the fourth.
    for sid, choices in enumerate([("ab", "ba"), ("a", "b"), ("", "a"), ("b", None)], 1):
        run = tmp_path / f"q0{sid}_run"
        rows = _rows().drop(columns=["run_dir", "report_path"]).assign(query_id=f"q0{sid}")
        if sid == 1:
            rows.loc[0, "api_id"] = None  # Valid planner evidence still counts.
        for mode, choice in zip(MODES, choices):
            folder = run / mode
            folder.mkdir(parents=True)
            pool = folder / "3_selected_s1.json"
            pool.write_text(json.dumps([{"api_id": api} for api in "ab"]))
            plan = folder / "4_planner.json"
            if choice is None:
                pool.write_text("{")
                plan.write_text("{")
            else:
                if choice == "":
                    # A known failed call has an empty accepted plan and a confirmed input pool.
                    (folder / "planner_failure.json").write_text(json.dumps({"planner_called": True}))
                steps = [{"subtask_id": 1, "api_id": api} for api in choice]
                plan.write_text(json.dumps({"primary_plan": {"steps": steps}}))
        rows.to_excel(run / "candidate_api_rankings.xlsx", index=False)

    bundle = evaluate_parent_runs(tmp_path, selected_modes=MODES)
    destination = tmp_path / "exports"
    _write_outputs(bundle, destination)
    candidate = pd.read_csv(destination / "pairwise_scores.csv")
    valid = candidate[candidate.included_cases > 0]
    assert valid["included_cases"].tolist() == [3] * 4
    assert valid["score"].tolist() == pytest.approx([1] * 4)
    pairs = pd.read_csv(destination / "planner_pairwise.csv")
    assert pairs.to_dict("records") == [
        dict(mode_a=MODES[0], mode_b=MODES[1], compared=2, same_plan_ids=1, agreement=0.5)
    ]
    summary = pd.read_csv(destination / "planner_summary.csv").set_index("mode")
    assert summary.loc["no_qos", ["known_plans", "passed", "planned"]].tolist() == [4, 8, 4]
    assert summary.loc["qos_hybrid", ["known_pools", "known_plans", "passed"]].tolist() == [3, 3, 6]
    audit = pd.read_csv(destination / "planner_reconciliation.csv", keep_default_na=False)
    planned = audit.set_index(["query_id", "mode"]).planned_ids
    assert json.loads(planned["q01", "qos_hybrid"]) == ["b", "a"]
    assert json.loads(planned["q03", "no_qos"]) == []
    assert json.loads(planned["q04", "qos_hybrid"]) is None
