"""Report-only reconciliation of ranking rows, selected pools and primary plans."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.eval.candidate_api_rankings_excel import MODE_ORDER, write_candidate_api_rankings_excel

FALLBACK_K = 5
FIELDS = {
    "evaluation_k": "Evaluation K",
    "in_evaluation_top_k": "In evaluation top-K",
    "selected_for_planner": "Selected for Planner",
    "passed_to_planner": "Passed to Planner",
    "in_primary_plan": "In Primary Plan",
}


def _read(path):
    if path and path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    return None


def _ids(items):
    if not isinstance(items, list):
        return None
    if any(not isinstance(row, dict) or not str(row.get("api_id") or "").strip() for row in items):
        return None
    return [str(row["api_id"]).strip() for row in items]


def evaluation_depth(rows):
    """Use distinct hybrid positives, or a legacy K only when hybrid is absent."""
    hybrid = rows[rows["mode"] == "qos_hybrid"]
    if not hybrid.empty:
        matches = hybrid.loc[hybrid.functional_match_label == 1, "api_id"].nunique()
        if matches:
            return matches, "qos_hybrid functional matches"
    elif "planner_selection_k" in rows:
        legacy = pd.to_numeric(rows.planner_selection_k, errors="coerce")
        positive = legacy[(legacy > 0) & (legacy % 1 == 0)].unique()
        if len(positive) == 1:
            return int(positive[0]), "legacy planner selection k"
    return FALLBACK_K, "fallback"


def reconcile(frame: pd.DataFrame, run: Path | None):
    """Annotate one run. Missing evidence remains unknown, distinct from an empty pool."""
    out = frame.copy()
    out["in_evaluation_top_k"] = 0
    out["evaluation_k"] = FALLBACK_K
    out["selected_for_planner"] = None
    out["passed_to_planner"] = None
    out["in_primary_plan"] = None
    audit = []
    plans = {}
    called = {}
    for mode in MODE_ORDER:
        if not run:
            continue
        failure_path = run / mode / "planner_failure.json"
        failure = _read(failure_path)
        if isinstance(failure, dict) and isinstance(failure.get("planner_called"), bool):
            # The driver writes selected pools before precheck. A failed mode has no accepted plan.
            called[mode] = failure["planner_called"]
            plans[mode] = []
            continue
        # Legacy errors cannot establish whether the planner was reached.
        if failure_path.exists() or (run / mode / "planner_error.txt").exists():
            continue
        plan = _read(run / mode / "4_planner.json")
        primary = plan.get("primary_plan") if isinstance(plan, dict) else None
        steps = primary.get("steps") if isinstance(primary, dict) else None
        if _ids(steps) and all(str(s.get("subtask_id") or "").strip() for s in steps):
            plans[mode] = steps
            called[mode] = True

    for (qid, sid), group in out.groupby(["query_id", "subtask_id"]):
        valid = group[group.exclude_from_ranking_eval == 0]
        k, _ = evaluation_depth(valid)
        out.loc[group.index, "evaluation_k"] = k
        for mode, rows in group.groupby("mode"):
            ranked = valid[valid["mode"] == mode].sort_values("mode_rank", kind="stable")
            prefix = ranked.head(k)
            out.loc[prefix.index, "in_evaluation_top_k"] = 1
            if mode not in MODE_ORDER or not run or "/" in str(sid):
                continue
            selected = _ids(_read(run / mode / f"3_selected_s{sid}.json"))
            planner_called = called.get(mode)
            passed = None if planner_called is None else (selected if planner_called else [])
            planned = None
            if mode in plans:
                planned = _ids([s for s in plans[mode] if str(s["subtask_id"]) == str(sid)])
            for column, ids in (
                ("selected_for_planner", selected),
                ("passed_to_planner", passed),
                ("in_primary_plan", planned),
            ):
                if ids is not None:
                    out.loc[rows.index, column] = rows.api_id.isin(ids).astype(int)
            audit.append(
                dict(
                    run_dir=run.name,
                    query_id=qid,
                    subtask_id=sid,
                    mode=mode,
                    evaluation_k=k,
                    prefix_count=len(prefix),
                    planner_called=planner_called,
                    selected_ids=selected,
                    selected_count=None if selected is None else len(selected),
                    passed_ids=passed,
                    planned_ids=planned,
                    passed_count=None if passed is None else len(passed),
                    planned_count=None if planned is None else len(planned),
                    passed_outside_prefix=(
                        None if passed is None else sorted(set(passed) - set(prefix.api_id))
                    ),
                    passed_unranked=None if passed is None else sorted(set(passed) - set(ranked.api_id)),
                    planned_not_passed=(
                        None if planned is None or passed is None else sorted(set(planned) - set(passed))
                    ),
                )
            )
    return out, audit


def annotate_rows(rows, run=None):
    if not rows:
        return []
    frame = pd.DataFrame(
        {
            "query_id": str(r.get("Query_ID", "")),
            "mode": r["Mode"],
            "subtask_id": str(r["Sub Task"]),
            "api_id": str(r.get("Selected_API") or "").strip(),
            "mode_rank": r.get("Mode Rank"),
            "functional_match_label": r.get("Functional Match (0/1)", 0),
            "exclude_from_ranking_eval": int(r.get("Exclude From Ranking Eval") or 0),
            "planner_selection_k": r.get("Planner Selection K"),
        }
        for r in rows
    )
    frame["mode_rank"] = pd.to_numeric(frame.mode_rank, errors="coerce")
    frame["functional_match_label"] = pd.to_numeric(frame.functional_match_label, errors="coerce")
    frame.loc[~frame.mode_rank.gt(0) | frame.api_id.eq(""), "exclude_from_ranking_eval"] = 1
    annotated, audit = reconcile(frame, run)
    for row, flags in zip(rows, annotated.to_dict("records")):
        row.pop("Planner Selection K", None)
        for key, name in FIELDS.items():
            value = flags[key]
            row[name] = value if key == "evaluation_k" else {None: "", 0: "No", 1: "Yes"}[value]
    return audit


def finalize_reports(run, rows_path, workbook):
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    audit = annotate_rows(rows, run)
    write_candidate_api_rankings_excel(rows, workbook)
    rows_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    rows_path.with_name(rows_path.stem + "_reconciliation.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
