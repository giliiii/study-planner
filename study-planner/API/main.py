"""python API/main.py --scenario scenario.json --out results/api.json

Needs a Claude API credential in the environment (ANTHROPIC_API_KEY, or an `ant auth login`
profile). Nothing is read from a file in the project.
"""
import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic  # noqa: E402

from API.agent import ApiAgent  # noqa: E402
from API.harness.compaction import DEFAULT_THRESHOLD  # noqa: E402
from shared.config import DATA_DIR  # noqa: E402
from shared.loc import api_loc  # noqa: E402
from shared.log import log  # noqa: E402
from shared.runner import run_scenario  # noqa: E402
from shared.scenario import load  # noqa: E402
from shared.store import Store  # noqa: E402


def main(argv=None, client=None) -> dict:
    if hasattr(sys.stdout, "reconfigure"):  # Hebrew prompts in the log must not crash a cp1252 console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Study Planner on the raw Messages API")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-dir", default=str(DATA_DIR / "api"))
    parser.add_argument("--compact-threshold", type=int, default=DEFAULT_THRESHOLD)
    args = parser.parse_args(argv)

    scenario = load(args.scenario)
    today = date.fromisoformat(scenario["today"])
    client = client or anthropic.Anthropic()
    log(__file__, f"scenario '{scenario['name']}', data in {args.data_dir}")

    def make_agent(session_id: str, resume: bool = False) -> ApiAgent:
        return ApiAgent(client, args.data_dir, session_id, today, resume=resume,
                        compact_threshold=args.compact_threshold)

    return run_scenario(scenario, "api", make_agent, Store(args.data_dir), args.out, api_loc())


if __name__ == "__main__":
    main()
