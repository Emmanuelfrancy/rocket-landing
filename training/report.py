"""Shared evaluation helpers for TriThrust pilots."""

from __future__ import annotations

from collections import Counter

import numpy as np

from simulation.physics import FUEL_MASS, run_episode
from training.expert import ExpertPilot, RandomPilot


RANDOM_SEED_OFFSET = 900_000


def summarize_results(results: list) -> dict:
    count = len(results)
    successes = [r for r in results if r.success]
    reasons = Counter(r.reason for r in results)
    summary = {
        "episodes": count,
        "successes": len(successes),
        "success_rate": round(len(successes) / max(count, 1), 4),
        "failure_reasons": dict(sorted(reasons.items())),
    }
    if successes:
        summary.update(
            {
                "mean_score": round(float(np.mean([r.score for r in successes])), 2),
                "mean_fuel_used": round(float(np.mean([r.fuel_used for r in successes])), 2),
                "mean_fuel_percent": round(
                    100.0 * float(np.mean([r.fuel_used for r in successes])) / FUEL_MASS, 1
                ),
                "mean_duration": round(float(np.mean([r.duration for r in successes])), 2),
                "worst_touchdown_vy": round(
                    float(max(abs(r.touchdown_vy or 0.0) for r in successes)), 2
                ),
                "worst_touchdown_vx": round(
                    float(max(abs(r.touchdown_vx or 0.0) for r in successes)), 2
                ),
                "worst_touchdown_angle_deg": round(
                    float(max(abs(np.degrees(r.touchdown_angle or 0.0)) for r in successes)), 2
                ),
            }
        )
    return summary


def evaluate_policy(policy, seeds) -> dict:
    return summarize_results([run_episode(policy.act, seed) for seed in seeds])


def evaluate_expert(seeds) -> dict:
    crew = ExpertPilot()
    return summarize_results([run_episode(crew.act, seed) for seed in seeds])


def evaluate_random(seeds) -> dict:
    results = []
    for seed in seeds:
        pilot = RandomPilot(seed=seed * 7919 + RANDOM_SEED_OFFSET)
        results.append(run_episode(pilot.act, seed))
    return summarize_results(results)
