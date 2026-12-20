from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ui import live_demo_catalog as catalog
from src.ui import live_demo_loader as loader


@pytest.fixture
def demo_run(tmp_path):
    """Exercise the real query/API catalog lookups with two synthetic query folders."""
    query = tmp_path / "q07_20260101T000000"
    evaluation = query / "evaluation"
    evaluation.mkdir(parents=True)
    (tmp_path / "q14_20260101T000000" / "evaluation").mkdir(parents=True)
    apis = {"no_qos": "newscatcher_v1_aggregation", "qos_pure_llm": "newsnow_news_powered_by_duck_duck_go"}
    ranking = []
    scores = []
    for mode, api in apis.items():
        folder = query / mode
        folder.mkdir()
        steps = [{"step": 1, "subtask_id": "1", "api_id": api}]
        (folder / "3_selected_s1.json").write_text(json.dumps(steps))
        (folder / "4_planner.json").write_text(json.dumps({"primary_plan": {"steps": steps}}))
        ranking.append({"Sub Task": "1", "Selected_API": api, "Mode": mode, "Mode Rank": 1})
        scores.append({"Mode": mode, "QoS_Adjusted_Composition_Score": 0.8 if mode == "qos_pure_llm" else 0.5})
    retrieval = [{"Sub Task": "1", "Selected_API": api, "Retrieved Rank": i}
                 for i, api in enumerate(apis.values(), 1)]
    for name, rows in (("candidate_api_rankings", ranking), ("retrieval_functional_match", retrieval),
                       ("composition_qos_eval", scores)):
        (evaluation / f"query_q07_{name}_rows.json").write_text(json.dumps(rows))
    return tmp_path


def test_scan_run_folder_discovers_dynamic_queries(demo_run) -> None:
    scan = loader.scan_run_folder(str(demo_run))

    query_ids = {row["query_id"] for row in scan["queries"]}

    assert "q07" in query_ids
    assert "q14" in query_ids
    assert all("query_dir" in row for row in scan["queries"])


def test_live_demo_query_loads_scores_and_selected_paths(demo_run) -> None:
    bundle = loader.load_live_demo_query(str(demo_run), "q07")

    rows = {row["Mode"]: row for row in bundle["composition_rows"]}
    paths = bundle["selected_paths"]

    assert bundle["available"] is True
    assert float(rows["qos_pure_llm"]["QoS_Adjusted_Composition_Score"]) > float(rows["no_qos"]["QoS_Adjusted_Composition_Score"])
    assert paths["no_qos"]
    assert paths["qos_pure_llm"]
    assert any(row["selected_for_planner"] == "Yes" for row in bundle["ranking_rows"] if row["mode"] == "qos_pure_llm")
    assert any(row["subtask_id"] == "1" for row in bundle["retrieval_rows"])


def test_live_demo_query_enriches_retrieval_and_ranking_rows(demo_run) -> None:
    bundle = loader.load_live_demo_query(str(demo_run), "q07")

    retrieval_row = next(row for row in bundle["retrieval_rows"] if row["api_id"] == "newscatcher_v1_aggregation")
    ranking_row = next(
        row
        for row in bundle["ranking_rows"]
        if row["mode"] == "qos_pure_llm" and row["api_id"] == "newsnow_news_powered_by_duck_duck_go"
    )
    selected_retrieval_row = next(row for row in bundle["retrieval_rows"] if row["api_id"] == "newsnow_news_powered_by_duck_duck_go")

    assert retrieval_row["display_name"]
    assert retrieval_row["category"] == "News_Media"
    assert ranking_row["selected_for_planner"] == "Yes"
    assert ranking_row["category"] == "News_Media"
    assert "QoS-Pure-LLM" in selected_retrieval_row["selected_by_modes"]
    assert bundle["query_category"] == "News and Media"
    assert bundle["query_domain"] == "News summarization and SMS briefing"


@pytest.mark.parametrize("called", [False, True, None])
def test_failed_planner_has_no_inferred_workflow(demo_run, called):
    folder = demo_run / "q07_20260101T000000" / "no_qos"
    (folder / "planner_failure.json").write_text(json.dumps({"planner_called": called}))
    bundle = loader.load_live_demo_query(str(demo_run), "q07")
    assert bundle["selected_paths"]["no_qos"] == []
    assert bundle["selected_paths"]["qos_pure_llm"]
    assert next(r for r in bundle["ranking_rows"] if r["mode"] == "no_qos")["selected_for_planner"] == "Yes"


@pytest.mark.parametrize("pool, expected", [
    ([{"api_id": "newscatcher_v1_aggregation"}], "Yes"), ([], "No"), (None, "Unknown"),
])
def test_selected_pool_without_plan_is_not_a_workflow(demo_run, pool, expected):
    folder = demo_run / "q07_20260101T000000" / "no_qos"
    (folder / "4_planner.json").unlink()
    path = folder / "3_selected_s1.json"
    if pool is None:
        path.unlink()
    else:
        path.write_text(json.dumps(pool))
    bundle = loader.load_live_demo_query(str(demo_run), "q07")
    assert bundle["selected_paths"]["no_qos"] == []
    row = next(r for r in bundle["ranking_rows"] if r["mode"] == "no_qos")
    assert row["selected_for_planner"] == expected


def test_official_query_aggregate_averages_scores_across_loaded_queries(tmp_path: Path) -> None:
    q01_eval = tmp_path / "q01_20260531T000001" / "evaluation"
    q02_eval = tmp_path / "q02_20260531T000002" / "evaluation"
    q01_eval.mkdir(parents=True)
    q02_eval.mkdir(parents=True)
    (q01_eval / "query_q01_composition_qos_eval_rows.json").write_text(
        json.dumps(
            [
                {"Query_ID": "q01", "Mode": "no_qos", "QoS_Adjusted_Composition_Score": 0.2, "Functional_Coverage": 0.5},
                {"Query_ID": "q01", "Mode": "qos_pure_llm", "QoS_Adjusted_Composition_Score": 0.8, "Functional_Coverage": 1.0},
            ]
        ),
        encoding="utf-8",
    )
    (q02_eval / "query_q02_composition_qos_eval_rows.json").write_text(
        json.dumps(
            [
                {"Query_ID": "q02", "Mode": "no_qos", "QoS_Adjusted_Composition_Score": 0.4, "Functional_Coverage": 0.7},
            ]
        ),
        encoding="utf-8",
    )

    aggregate = loader.load_official_query_aggregate(str(tmp_path))
    rows = {row["Mode"]: row for row in aggregate["score_rows"]}
    components = {row["Mode"]: row for row in aggregate["component_rows"]}

    assert aggregate["found_query_ids"] == ["q01", "q02"]
    assert rows["no_qos"]["Number_of_queries_included"] == 2
    assert rows["no_qos"]["Missing_query_count"] == 13
    assert abs(rows["no_qos"]["Average_QoS_Adjusted_Composition_Score"] - 0.3) < 1e-12
    assert rows["qos_pure_llm"]["Number_of_queries_included"] == 1
    assert rows["qos_pure_llm"]["Missing_query_count"] == 14
    assert rows["qos_pure_llm"]["Average_QoS_Adjusted_Composition_Score"] == 0.8
    assert abs(components["no_qos"]["Average_Functional_Coverage"] - 0.6) < 1e-12


def test_catalog_helper_loads_inspector_metadata() -> None:
    loaded = catalog.load_api_catalog()
    metadata = catalog.find_api_metadata(loaded, "smsto_send_campaign_message-2")

    assert metadata is not None
    assert metadata["tool_name"] == "SMSto"
    assert metadata["category"] == "SMS"
    assert metadata["http_method"] == "POST"
    assert metadata["source_file"].endswith("api_repo.enriched.jsonl")
