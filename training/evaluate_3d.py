"""Report landing probabilities for the trained 3D PPO policy.

Run from the rocket-landing folder:
    python training/evaluate_3d.py

The script loads models/ppo3d_policy.json. It flies the held-out test drops
and extra fresh "future" drops. It reports:
- landing probability with a 95% confidence interval,
- probability of each outcome (soft landing, missed pad, too fast, ...),
- landing probability at each start difficulty level.

Use --write-metrics to store the probability block in models/ppo3d_metrics.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.mujoco_lander import (  # noqa: E402
    MAX_STEPS,
    SAFE_TILT,
    SAFE_VH,
    SAFE_VZ,
    PAD_RADIUS,
    random_policy,
    run_episode_3d,
)
from training.ppo_policy import PPO3DPolicy  # noqa: E402

OUTCOMES = [
    "landed",
    "missed_pad",
    "too_fast",
    "sideways_speed",
    "too_tilted",
    "out_of_bounds",
    "fell_over",
    "timeout",
]


def wilson_interval(successes: int, count: int, z: float = 1.96) -> tuple[float, float]:
    if count <= 0:
        return 0.0, 0.0
    p = successes / count
    denom = 1.0 + z * z / count
    center = (p + z * z / (2.0 * count)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * count)) / count) / denom
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    return round(low, 4), round(high, 4)


def evaluate(policy_fn, seeds, difficulty: float = 1.0) -> dict:
    reasons: Counter[str] = Counter()
    successes = 0
    scores: list[float] = []
    for seed in seeds:
        summary = run_episode_3d(policy_fn, int(seed), difficulty=difficulty)["summary"]
        reasons[summary["reason"]] += 1
        if summary["success"]:
            successes += 1
            scores.append(float(summary["score"]))
    count = len(seeds)
    low, high = wilson_interval(successes, count)
    return {
        "episodes": count,
        "successes": successes,
        "success_rate": round(successes / max(count, 1), 4),
        "success_probability_95ci": [low, high],
        "mean_score": round(float(np.mean(scores)), 2) if scores else None,
        "outcome_probabilities": {
            reason: {
                "count": int(reasons.get(reason, 0)),
                "probability": round(reasons.get(reason, 0) / max(count, 1), 4),
            }
            for reason in OUTCOMES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Landing probability report for the 3D PPO pilot.")
    parser.add_argument("--model", type=str, default=str(PROJECT_ROOT / "models" / "ppo3d_policy.json"))
    parser.add_argument("--metrics", type=str, default=str(PROJECT_ROOT / "models" / "ppo3d_metrics.json"))
    parser.add_argument("--test-episodes", type=int, default=300)
    parser.add_argument("--test-seed-start", type=int, default=50_000)
    parser.add_argument("--future-episodes", type=int, default=1000)
    parser.add_argument("--future-seed-start", type=int, default=70_000)
    parser.add_argument("--write-metrics", action="store_true")
    args = parser.parse_args()

    policy = PPO3DPolicy.load(Path(args.model))
    actor = policy.act
    rng = np.random.default_rng(2026)
    random_actor = lambda obs: random_policy(obs, rng)

    test_seeds = range(args.test_seed_start, args.test_seed_start + args.test_episodes)
    future_seeds = range(args.future_seed_start, args.future_seed_start + args.future_episodes)

    print("Held-out test: 300 drops, full difficulty (standard start range)", flush=True)
    test = evaluate(actor, test_seeds)
    test_random = evaluate(random_actor, test_seeds)

    print("Future drops: 1000 new drops, full difficulty", flush=True)
    future = evaluate(actor, future_seeds)

    levels = {}
    for level in [0.25, 0.4, 0.55, 0.7, 0.85, 1.0]:
        seeds = range(60_000 + int(level * 1000), 60_000 + int(level * 1000) + 200)
        levels[str(level)] = evaluate(actor, seeds, difficulty=level)

    print(f"\nTest PPO: {test['successes']}/{test['episodes']} = {test['success_rate']:.1%} "
          f"(95% CI {test['success_probability_95ci'][0]:.1%} to {test['success_probability_95ci'][1]:.1%})")
    print(f"Test random: {test_random['successes']}/{test_random['episodes']} = {test_random['success_rate']:.1%}")
    print(f"Future PPO: {future['successes']}/{future['episodes']} = {future['success_rate']:.1%} "
          f"(95% CI {future['success_probability_95ci'][0]:.1%} to {future['success_probability_95ci'][1]:.1%})")
    print("\nOutcome probabilities on the 1000 future drops:")
    for reason, row in future["outcome_probabilities"].items():
        print(f"  {reason:<15} {row['count']:4d}  {row['probability']:.1%}")
    print("\nSuccess probability by start difficulty:")
    for level, row in levels.items():
        print(f"  level {level:<4}  {row['successes']:3d}/{row['episodes']}  {row['success_rate']:.1%}")

    report = {
        "safe_window": {
            "pad_radius_m": PAD_RADIUS,
            "max_vertical_speed_m_s": SAFE_VZ,
            "max_horizontal_speed_m_s": SAFE_VH,
            "max_tilt_rad": SAFE_TILT,
            "max_steps": MAX_STEPS,
        },
        "test": test,
        "test_random": test_random,
        "future": {**future, "seed_start": args.future_seed_start,
                   "seed_end": args.future_seed_start + args.future_episodes - 1},
        "by_difficulty": levels,
    }
    print("\nPROBABILITY REPORT JSON")
    print(json.dumps(report, indent=2))

    if args.write_metrics:
        metrics_path = Path(args.metrics)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["test"]["ppo"]["success_probability_95ci"] = test["success_probability_95ci"]
        metrics["test"]["ppo"]["outcome_probabilities"] = test["outcome_probabilities"]
        metrics["test"]["random"]["success_probability_95ci"] = test_random["success_probability_95ci"]
        metrics["test"]["random"]["outcome_probabilities"] = test_random["outcome_probabilities"]
        metrics["future"] = report["future"]
        metrics["probability_by_difficulty"] = levels
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"\nWrote probability block to {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
