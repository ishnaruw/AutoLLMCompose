"""One explicit, non-retrying free-model connectivity check."""

import argparse
import json
from pathlib import Path

from src.core.run_logging import clear_run_log, configure_model_usage, configure_run_log
from src.llm.backends import make_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    backend = make_backend("openrouter")
    args.output.mkdir(parents=True, exist_ok=False)
    configure_run_log(args.output / "run.log")
    configure_model_usage(
        provider=backend.provider,
        model_tag=backend.name(),
        multi_model_mode=False,
        model_pool=backend.model_pool(),
    )
    try:
        text = backend.chat_json("Return JSON.", 'Reply with {"ok":true}', max_tokens=128, timeout_seconds=45)
        success = json.loads(text) == {"ok": True}
    except Exception as exc:
        success = False
        print("Check failed:", type(exc).__name__)
    finally:
        clear_run_log()
    print("Connectivity verified:", success)
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
