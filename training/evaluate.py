"""Evaluate the saved trial-and-error pilot on fresh, unseen landing attempts.

    python training/evaluate.py --episodes 200 --seed-start 70000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.policy import MLPPolicy
from training.report import evaluate_expert, evaluate_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved TriThrust pilot.")
    parser.add_argument("--model", type=str, default=str(PROJECT_ROOT / "models" / "policy.json"))
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=70_000)
    parser.add_argument("--json", action="store_true", help="Print the result as JSON.")
    args = parser.parse_args()

    policy = MLPPolicy.load(args.model)
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    ai = evaluate_policy(policy, seeds)
    expert = evaluate_expert(seeds)

    if args.json:
        print(json.dumps({"ai": ai, "expert": expert}, indent=2))
        return

    print(f"Seeds {seeds.start}-{seeds.stop - 1} ({args.episodes} drops)")
    for name, result in (("AI pilot", ai), ("Expert teacher", expert)):
        print(
            f"{name:15s}: {result['successes']}/{result['episodes']} landed "
            f"({result['success_rate']:.1%}), mean score {result.get('mean_score', 0):.1f}, "
            f"mean fuel {result.get('mean_fuel_percent', 0):.1f}%"
        )
        if result["failure_reasons"]:
            print(f"  results: {result['failure_reasons']}")


if __name__ == "__main__":
    main()
