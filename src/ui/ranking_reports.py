"""Read the saved ranking export without depending on the original Excel workbooks."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.eval.ranking_metrics import METRIC_NAMES, EvaluationBundle, build_ranking_cases
from src.eval.run_ranking_eval import planner_tables


SAVED_REPORTS = (
    Path(__file__).resolve().parents[2]
    / "results/logs/RUNS_MAY_31_NEW_5/fireworks_gpt-oss-120b/ranking_eval"
)


def load_saved_reports(directory: Path, modes: tuple[str, ...]) -> EvaluationBundle:
    metadata = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    ids = {"query_id": str, "subtask_id": str}
    rows = pd.read_csv(directory / "loaded_rows.csv", dtype={**ids, "api_id": str})
    audit = pd.read_csv(directory / "planner_reconciliation.csv", dtype=ids, keep_default_na=False)
    legacy = "selected_ids" not in audit
    audit.attrs["legacy"] = legacy
    if legacy:
        # Older exports named the precheck pool "passed", even for skipped calls.
        audit["selected_ids"] = audit.passed_ids
        audit["selected_count"] = audit.passed_count
    for column in (
        "selected_ids",
        "passed_ids",
        "planned_ids",
        "passed_outside_prefix",
        "passed_unranked",
        "planned_not_passed",
    ):
        audit[column] = audit[column].map(json.loads)
    if legacy:
        # A nonempty accepted plan confirms invocation for the entire mode.
        known = audit.planned_ids.map(bool).groupby([audit.run_dir, audit["mode"]]).transform("any")
        audit["planner_called"] = known.where(known)
        for col in ("passed_ids", "passed_count", "passed_outside_prefix", "passed_unranked", "planned_not_passed"):
            audit.loc[~known, col] = None
    for column in ("selected_count", "passed_count", "planned_count"):
        audit[column] = pd.to_numeric(audit[column], errors="coerce")
    cases, warnings = build_ranking_cases(
        rows, selected_modes=modes, inclusion_policy=metadata["inclusion_policy"]
    )

    def matrices(suffix):
        return {
            metric: pd.read_csv(directory / f"{metric}_{suffix}.csv", index_col=0) for metric in METRIC_NAMES
        }

    return EvaluationBundle(
        cases=cases,
        matrices=matrices("matrix"),
        pairwise_counts=matrices("included_counts"),
        pairwise_scores=pd.read_csv(directory / "pairwise_scores.csv"),
        raw_rows=rows,
        planner_audit=audit,
        invalid_cases=pd.read_csv(directory / "invalid_cases.csv", dtype=ids),
        warnings=list(dict.fromkeys(json.loads((directory / "warnings.json").read_text()) + warnings)),
        discovered_run_dirs=rows.run_dir.unique().tolist(),
        loaded_report_paths=metadata["loaded_reports"],
        inclusion_policy=metadata["inclusion_policy"],
        selected_modes=metadata["selected_modes"],
        rbo_p=metadata["rbo_p"],
    )


def planner_view(bundle, modes, queries, subtasks, directory=None):
    """Filter independently of metric eligibility, including missing planner evidence."""
    audit = bundle.planner_audit
    if audit.empty:
        return None
    filtered = audit[
        audit["mode"].isin(modes) & audit.query_id.isin(queries) & audit.subtask_id.isin(subtasks)
    ]
    if filtered.empty:
        return None
    if (directory is not None and not audit.attrs.get("legacy") and "passed_to_planner" in bundle.raw_rows
            and len(filtered) == len(audit) and list(modes) == bundle.selected_modes):
        return (
            pd.read_csv(directory / "planner_summary.csv"),
            pd.read_csv(directory / "planner_pairwise.csv"),
            pd.read_csv(
                directory / "planner_reconciliation.csv", dtype={"subtask_id": str}, keep_default_na=False
            ),
        )
    return planner_tables(filtered, modes)
