"""python SDK/main.py --scenario scenario.json --out results/sdk.json

Runs on your Claude Code login (personal use). ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN must
NOT be set, or the run would be billed to that credential: main() stops before anything starts.
"""
import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from SDK.agent import TURN_TIMEOUT_S, SdkAgent, credential_problem  # noqa: E402
from shared.config import DATA_DIR  # noqa: E402
from shared.loc import sdk_loc  # noqa: E402
from shared.log import log  # noqa: E402
from shared.runner import run_scenario  # noqa: E402
from shared.scenario import load  # noqa: E402
from shared.store import Store  # noqa: E402


def main(argv=None, transport_factory=None) -> dict:
    """transport_factory(options) -> Transport is for offline tests; None means the real Claude Code CLI."""
    if hasattr(sys.stdout, "reconfigure"):  # Hebrew prompts in the log must not crash a cp1252 console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Study Planner on the Claude Agent SDK")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-dir", default=str(DATA_DIR / "sdk"))
    parser.add_argument("--turn-timeout", type=float, default=TURN_TIMEOUT_S,
                        help="seconds to wait for a turn's ResultMessage before stopping the CLI")
    args = parser.parse_args(argv)

    if problem := credential_problem():
        print(f"[main.py] STOP: {problem}", file=sys.stderr, flush=True)
        raise SystemExit(2)

    scenario = load(args.scenario)
    today = date.fromisoformat(scenario["today"])
    data_dir = Path(args.data_dir).resolve()
    log(__file__, f"scenario '{scenario['name']}', data in {data_dir}")

    def make_agent(session_id: str, resume: bool = False) -> SdkAgent:
        agent = SdkAgent(data_dir, session_id, today, resume=resume, transport_factory=transport_factory,
                         turn_timeout_s=args.turn_timeout)
        agent.start()  # CLI + MCP start-up is timed apart from the turns (cli_startup_s)
        return agent

    results = run_scenario(scenario, "sdk", make_agent, Store(data_dir), args.out, sdk_loc())
    for problem in harness_problems(results):
        print(f"[main.py] HARNESS PROBLEM: {problem}", file=sys.stderr, flush=True)
    return results


def harness_problems(results: dict) -> list[str]:
    """Problems any turn reported (tool outside the 7, CLAUDE.md not loaded). Any of them: exit code 1."""
    turns = results["turns"] + ([results["resume_check"]["turn"]] if results.get("resume_check") else [])
    return sorted({p for t in turns for p in t.get("harness_problems", [])})


if __name__ == "__main__":
    raise SystemExit(1 if harness_problems(main()) else 0)
