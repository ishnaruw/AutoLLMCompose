from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.ranking_metrics import (  # noqa: E402
    DEFAULT_RBO_P,
    DEFAULT_INCLUSION_POLICY,
    MODE_ORDER,
    cases_to_frame,
    evaluate_parent_runs,
)


def planner_tables(audit: pd.DataFrame, selected_modes):
    """Build the same planner tables for CLI exports and filtered dashboard views."""
    audit = audit[audit["mode"].isin(selected_modes)]
    # Compare nonempty primary-plan ID sets, independent of ranking validity or K.
    pairs = []
    keys = ["run_dir", "query_id", "subtask_id"]
    for left, right in combinations(selected_modes, 2):
        a = audit[audit["mode"] == left].set_index(keys).planned_ids
        b = audit[audit["mode"] == right].set_index(keys).planned_ids
        matches = [
            set(a.at[key]) == set(b.at[key])
            for key in a.index.intersection(b.index)
            if a.at[key] and b.at[key]
        ]
        pairs.append(
            dict(
                mode_a=left,
                mode_b=right,
                compared=len(matches),
                same_plan_ids=sum(matches),
                agreement=sum(matches) / len(matches) if matches else None,
            )
        )

    export = audit.copy()
    for col in (
        "selected_ids",
        "passed_ids",
        "planned_ids",
        "passed_outside_prefix",
        "passed_unranked",
        "planned_not_passed",
    ):
        export[col] = export[col].map(json.dumps)

    summary = audit.groupby("mode").agg(
        cases=("query_id", "size"),
        top_k=("prefix_count", "sum"),
        known_pools=("selected_count", "count"),
        known_inputs=("passed_count", "count"),
        known_plans=("planned_count", "count"),
        selected=("selected_count", lambda s: s.sum(min_count=1)),
        passed=("passed_count", lambda s: s.sum(min_count=1)),
        planned=("planned_count", lambda s: s.sum(min_count=1)),
        outside_prefix=("passed_outside_prefix", lambda s: s.dropna().map(len).sum(min_count=1)),
        unranked=("passed_unranked", lambda s: s.dropna().map(len).sum(min_count=1)),
        unpassed=("planned_not_passed", lambda s: s.dropna().map(len).sum(min_count=1)),
    )
    return summary.reset_index(), pd.DataFrame(pairs), export


def _write_outputs(bundle, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for metric, matrix in bundle.matrices.items():
        matrix.to_csv(output_dir / f"{metric}_matrix.csv")
    for metric, matrix in bundle.pairwise_counts.items():
        matrix.to_csv(output_dir / f"{metric}_included_counts.csv")

    bundle.pairwise_scores.to_csv(output_dir / "pairwise_scores.csv", index=False)
    cases_to_frame(bundle.cases).to_csv(output_dir / "included_cases.csv", index=False)
    bundle.invalid_cases.to_csv(output_dir / "invalid_cases.csv", index=False)
    if not bundle.planner_audit.empty:
        summary, pairs, export = planner_tables(bundle.planner_audit, bundle.selected_modes)
        summary.to_csv(output_dir / "planner_summary.csv", index=False)
        pairs.to_csv(output_dir / "planner_pairwise.csv", index=False)
        export.to_csv(output_dir / "planner_reconciliation.csv", index=False)
    bundle.raw_rows.to_csv(output_dir / "loaded_rows.csv", index=False)
    (output_dir / "warnings.json").write_text(
        json.dumps(bundle.warnings, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "inclusion_policy": bundle.inclusion_policy,
                "rbo_p": bundle.rbo_p,
                "selected_modes": bundle.selected_modes,
                "included_cases": len(bundle.cases),
                "invalid_mode_subtask_cases": len(bundle.invalid_cases),
                "discovered_run_dirs": len(bundle.discovered_run_dirs),
                "loaded_reports": bundle.loaded_report_paths,
                "warnings": len(bundle.warnings),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate AutoLLMCompose mode-ranking agreement from completed query run outputs."
    )
    parser.add_argument(
        "parent_runs_dir",
        type=Path,
        help="Parent directory containing qXX_timestamp query run folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for CSV matrices, pairwise scores, included cases, and warnings.",
    )
    parser.add_argument(
        "--rbo-p",
        type=float,
        default=DEFAULT_RBO_P,
        help="RBO persistence parameter. Default: 0.9",
    )
    parser.add_argument(
        "--inclusion-policy",
        default=DEFAULT_INCLUSION_POLICY,
        help="Internal/debug option. Final reporting uses strict selected-mode evaluation.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=MODE_ORDER,
        choices=MODE_ORDER,
        help="Modes to include. Default: all four modes.",
    )
    args = parser.parse_args()

    bundle = evaluate_parent_runs(
        args.parent_runs_dir, p=args.rbo_p, inclusion_policy=args.inclusion_policy, selected_modes=args.modes
    )
    print(f"Evaluation inclusion policy: {bundle.inclusion_policy}")
    print(f"Selected modes: {', '.join(bundle.selected_modes)}")
    print(f"Discovered query run folders: {len(bundle.discovered_run_dirs)}")
    print(f"Loaded ranking reports: {len(bundle.loaded_report_paths)}")
    print(f"Included query/subtask cases: {len(bundle.cases)}")
    print(f"Excluded invalid mode/subtask cases: {len(bundle.invalid_cases)}")
    if "included_cases" in bundle.pairwise_scores.columns:
        print(f"Included pairwise comparisons: {int(bundle.pairwise_scores['included_cases'].sum())}")
    print(f"Warnings: {len(bundle.warnings)}")
    for warning in bundle.warnings[:12]:
        print(f"- {warning}")
    if len(bundle.warnings) > 12:
        print(f"- ... {len(bundle.warnings) - 12} more")

    for metric, matrix in bundle.matrices.items():
        print(f"\n{metric}")
        print(matrix.round(4).to_string())

    if args.output_dir:
        _write_outputs(bundle, args.output_dir)
        print(f"\nWrote ranking evaluation outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
