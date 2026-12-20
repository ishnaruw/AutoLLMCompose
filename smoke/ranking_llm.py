"""Opt-in, one-request ranking smoke test. Never discovered by pytest or unittest."""

import argparse
import os

from src.agents.ranker import _parse_ranked_output


def check_ranking(backend):
    candidates = {"C01": "send_sms", "C02": "forecast_weather"}
    reply = backend.chat_json(
        "Rank every candidate by relevance, best first. Return JSON only.",
        "Task: forecast weather. C01 sends SMS. C02 forecasts weather. "
        'Use {"ranked":[{"candidate_id":"..."},{"candidate_id":"..."}]} with each ID once.',
        temperature=0.0,
        force_json=True,
        max_tokens=128,
        timeout_seconds=20,
    )
    ranked, issue = _parse_ranked_output(reply, list(candidates.values()), candidates)
    if issue or [row["api_id"] for row in ranked] != ["forecast_weather", "send_sms"]:
        raise AssertionError("Invalid or unexpected ranking for the synthetic weather task")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allow-paid-call", action="store_true", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    if not args.model.strip() or not os.environ.get("FIREWORKS_API_KEY"):
        parser.error("An explicit Fireworks model and FIREWORKS_API_KEY are required.")
    from src.llm.backends import FireworksBackend

    # A single backend avoids model failover. Its SDK client sets max_retries=0.
    check_ranking(FireworksBackend(model=args.model))
    print("Live ranking smoke test passed.")


if __name__ == "__main__":
    main()
