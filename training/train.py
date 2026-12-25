"""Train the TriThrust pilot by trial and error with Augmented Random Search.

The network starts with random weights and learns only from its own landing
reward. It never sees the hand-coded teacher controller. Each iteration tries
small random changes to the weights, keeps the changes that raised reward,
and moves the weights in that direction.

Run from the rocket-landing folder:
    python training/train.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.physics import (  # noqa: E402
    DRY_MASS,
    DT,
    ENGINE_ARM,
    FUEL_MASS,
    FUEL_RATE,
    GRAVITY,
    LANDING_PAD_LIMIT,
    MAX_STEPS,
    MAX_THRUST,
    OBS_SCALE,
    ROCKET_LENGTH,
    SAFE_ANGLE,
    SAFE_VX,
    SAFE_VY,
    STATE_NAMES,
    X_BOUND,
    Y_BOUND,
)
from training.policy import MLPPolicy  # noqa: E402
from training.report import evaluate_expert, evaluate_policy, evaluate_random  # noqa: E402

# Reward for trial-and-error learning.
# potential() is high when the rocket is near the pad, low, slow and upright.
# Each step pays the change in potential, so hovering earns nothing.
PHI_SCALE = 300.0
ALIVE_BONUS = 0.2
SUCCESS_BONUS = 500.0
CRASH_PENALTY = -400.0
W_FUEL = 0.02

# Motor mixer: the network commands a lean angle, and this fast inner loop
# fires the side engines that turn the rocket toward that angle.
ATT_KP = 5.0
ATT_KD = 3.6
TILT_CMD_MAX = 0.5


def potential(x, y, vx, vy, ang, om):
    d = (
        (x / 25.0) ** 2
        + (y / 30.0) ** 2
        + (vx / 3.0) ** 2
        + (vy / 4.0) ** 2
        + (ang / 0.3) ** 2
        + (om / 0.6) ** 2
    )
    return 1.0 / (1.0 + d)


def unit_inertia(mass: np.ndarray) -> np.ndarray:
    return mass * ROCKET_LENGTH**2 / 12.0


def unpack(theta_batch: np.ndarray, hidden: int):
    """Split flattened parameters (P, n) into layer arrays.

    The network has two outputs: thrust level and left/right balance.
    """
    P = theta_batch.shape[0]
    if hidden == 0:
        W = theta_batch[:, : 7 * 2].reshape(P, 7, 2)
        b = theta_batch[:, 7 * 2 : 7 * 2 + 2]
        return (W, b)
    n = 7 * hidden
    W1 = theta_batch[:, :n].reshape(P, 7, hidden)
    o = n
    b1 = theta_batch[:, o : o + hidden]
    o += hidden
    W2 = theta_batch[:, o : o + hidden * 2].reshape(P, hidden, 2)
    o += hidden * 2
    b2 = theta_batch[:, o : o + 2]
    return W1, b1, W2, b2


def raw_output(theta_batch: np.ndarray, pidx: np.ndarray, state_norm: np.ndarray, hidden: int) -> np.ndarray:
    if hidden == 0:
        W, b = unpack(theta_batch, hidden)
        return np.einsum("bi,bio->bo", state_norm, W[pidx]) + b[pidx]
    W1, b1, W2, b2 = unpack(theta_batch, hidden)
    h = np.tanh(np.einsum("bi,bih->bh", state_norm, W1[pidx]) + b1[pidx])
    return np.einsum("bh,bho->bo", h, W2[pidx]) + b2[pidx]


def forward(theta_batch: np.ndarray, pidx: np.ndarray, state_norm: np.ndarray, hidden: int) -> np.ndarray:
    """Turn two network outputs into [centre, left, right] throttles.

    Output 1 sets the base throttle for all three engines (sigmoid).
    Output 2 sets the wanted lean angle (tanh). The motor mixer compares
    that angle with the real angle and spin, then fires the side engines
    that turn the rocket the right way.
    """
    z = raw_output(theta_batch, pidx, state_norm, hidden)
    base = 1.0 / (1.0 + np.exp(-np.clip(z[:, 0], -30.0, 30.0)))
    angle = state_norm[:, 4] * OBS_SCALE[4]
    omega = state_norm[:, 5] * OBS_SCALE[5]
    fuel = np.maximum(state_norm[:, 6] * OBS_SCALE[6], 0.0)
    want_angle = TILT_CMD_MAX * np.tanh(z[:, 1])
    alpha_want = ATT_KP * (want_angle - angle) - ATT_KD * omega
    mass = DRY_MASS + fuel
    diff_want = unit_inertia(mass) * alpha_want / (ENGINE_ARM * MAX_THRUST)
    max_diff = 2.0 * np.minimum(base, 1.0 - base)
    diff = np.clip(diff_want, -max_diff, max_diff)
    return np.stack([base, base + diff / 2.0, base - diff / 2.0], axis=1)


def initial_parameter_count(hidden: int) -> int:
    if hidden == 0:
        return 7 * 2 + 2
    return 7 * hidden + hidden + hidden * 2 + 2


def initial_theta(hidden: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hover_logit = float(np.log(0.16 / (1.0 - 0.16)))
    if hidden == 0:
        W = rng.normal(0.0, 0.15, size=(7, 2))
        b = np.array([hover_logit, 0.0])
        return np.concatenate([W.ravel(), b])
    W1 = rng.normal(0.0, 0.3, size=(7, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0.0, 0.15, size=(hidden, 2))
    b2 = np.array([hover_logit, 0.0])
    return np.concatenate([W1.ravel(), b1, W2.ravel(), b2])


def initial_states(seeds: np.ndarray, level: float = 1.0) -> np.ndarray:
    """Initial states for each seed. level=1 is the full RocketEnv.reset range;
    level=0 is an easy, low, almost vertical drop for curriculum learning."""
    out = np.zeros((len(seeds), 7), dtype=np.float64)
    level = max(0.0, min(1.0, float(level)))
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        fuel = float(rng.uniform(0.82, 1.0) * FUEL_MASS)
        out[i] = [
            rng.uniform(-32.0 * level, 32.0 * level),
            rng.uniform(20.0 + 110.0 * level, 40.0 + 145.0 * level),
            rng.uniform(-3.5 * level, 3.5 * level),
            rng.uniform(-1.5 - 5.5 * level, -0.5 - 0.5 * level),
            rng.uniform(-0.15 * level, 0.15 * level),
            rng.uniform(-0.04 * level, 0.04 * level),
            fuel,
        ]
    return out


def rollout_batch(
    theta_batch: np.ndarray,
    pidx: np.ndarray,
    init: np.ndarray,
    hidden: int,
    record: bool = False,
):
    """Run many episodes at once. Returns reward sum, success flags, lengths."""
    B = init.shape[0]
    state = init.copy()
    x, y, vx, vy, ang, om, fuel = [state[:, i].copy() for i in range(7)]
    init_fuel = fuel.copy()
    reward = np.zeros(B, dtype=np.float64)
    done = np.zeros(B, dtype=bool)
    success = np.zeros(B, dtype=bool)
    steps = np.zeros(B, dtype=np.int32)
    reasons = np.zeros(B, dtype=np.int8) if record else None
    phi_old = potential(x, y, vx, vy, ang, om)

    for step in range(1, MAX_STEPS + 1):
        alive = ~done
        state = np.stack([x, y, vx, vy, ang, om, fuel], axis=1)
        n = state / OBS_SCALE
        u = forward(theta_batch, pidx, n, hidden)
        u = np.where((fuel <= 0.0)[:, None] | (~alive)[:, None], 0.0, u)
        mass = DRY_MASS + fuel
        u_sum = u.sum(axis=1)
        thrust = MAX_THRUST * u_sum
        ax = thrust * np.sin(ang) / mass
        ay = thrust * np.cos(ang) / mass - GRAVITY
        alpha = ENGINE_ARM * MAX_THRUST * (u[:, 1] - u[:, 2]) / unit_inertia(mass)

        vx_n = vx + ax * DT
        vy_n = vy + ay * DT
        om_n = om + alpha * DT
        x_n = x + vx_n * DT
        y_n = y + vy_n * DT
        ang_n = ang + om_n * DT
        fuel_n = np.maximum(0.0, fuel - FUEL_RATE * u_sum * DT)

        # Progress toward a safe landing state + small fuel and time costs.
        phi_new = potential(x_n, y_n, vx_n, vy_n, ang_n, om_n)
        step_reward = ALIVE_BONUS + PHI_SCALE * (phi_new - phi_old) - W_FUEL * u_sum
        reward += np.where(alive, step_reward, 0.0)
        phi_old = np.where(alive, phi_new, phi_old)

        # Assign new state only to alive episodes.
        x = np.where(alive, x_n, x)
        y = np.where(alive, y_n, y)
        vx = np.where(alive, vx_n, vx)
        vy = np.where(alive, vy_n, vy)
        ang = np.where(alive, ang_n, ang)
        om = np.where(alive, om_n, om)
        fuel = np.where(alive, fuel_n, fuel)
        steps = np.where(alive, step, steps).astype(np.int32)

        ground = alive & (y <= 0.0)
        safe = (
            ground
            & (np.abs(x) <= LANDING_PAD_LIMIT)
            & (np.abs(vy) <= SAFE_VY)
            & (np.abs(vx) <= SAFE_VX)
            & (np.abs(ang) <= SAFE_ANGLE)
        )
        fail_reason = np.zeros(B, dtype=np.int8)
        fail_reason[ground & ~safe & (np.abs(x) > LANDING_PAD_LIMIT)] = 1
        fail_reason[ground & ~safe & (np.abs(x) <= LANDING_PAD_LIMIT) & (np.abs(vy) > SAFE_VY)] = 2
        fail_reason[
            ground
            & ~safe
            & (np.abs(x) <= LANDING_PAD_LIMIT)
            & (np.abs(vy) <= SAFE_VY)
            & (np.abs(vx) > SAFE_VX)
        ] = 3
        fail_reason[ground & ~safe & (fail_reason == 0)] = 4
        other_fail = alive & ~ground & ((np.abs(x) > X_BOUND) | (y > Y_BOUND) | (np.abs(ang) > 1.2))
        fail_reason[other_fail & (np.abs(ang) > 1.2)] = 6
        fail_reason[other_fail & (fail_reason == 0)] = 5
        timeout = alive & ~ground & ~other_fail & (step >= MAX_STEPS)
        fail_reason[timeout] = 7

        new_done = safe | (ground & ~safe) | other_fail | timeout
        reward += np.where(alive & safe, SUCCESS_BONUS, 0.0)
        reward += np.where(alive & ~safe & new_done, CRASH_PENALTY, 0.0)
        if safe.any():
            y = np.where(safe, 0.0, y)
        success |= safe
        if reasons is not None:
            reasons = np.where(alive & new_done, fail_reason, reasons)
        done |= new_done
        if done.all():
            break

    if record:
        return reward, success, steps, reasons, fuel
    return reward, success, steps


def evaluate_theta(theta: np.ndarray, hidden: int, seeds: np.ndarray):
    init = initial_states(seeds)
    rewards, success, steps = rollout_batch(
        theta[None, :], np.zeros(len(seeds), dtype=np.int64), init, hidden
    )
    return rewards, success, steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["linear", "mlp"], default="linear")
    parser.add_argument("--hidden", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=180)
    parser.add_argument("--directions", type=int, default=16)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--step-size", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--curriculum-ramp", type=int, default=0, help="iterations to ramp from easy drops to full drops (0 = off)")
    parser.add_argument("--test-episodes", type=int, default=300)
    parser.add_argument("--test-seed-start", type=int, default=50_000)
    parser.add_argument("--model-out", type=str, default=str(PROJECT_ROOT / "models" / "policy.json"))
    parser.add_argument("--metrics-out", type=str, default=str(PROJECT_ROOT / "models" / "metrics.json"))
    parser.add_argument("--checkpoint", type=str, default="")
    args = parser.parse_args()

    hidden = args.hidden if args.policy == "mlp" else 0
    n_params = initial_parameter_count(hidden)
    theta = initial_theta(hidden, args.seed)
    rng = np.random.default_rng(args.seed + 1000)
    dev_seeds = np.arange(20000, 20000 + args.eval_episodes)

    print(
        f"ARS policy={args.policy} hidden={hidden} params={n_params} iterations={args.iterations} "
        f"directions={args.directions} rollouts={args.rollouts} top={args.top} "
        f"noise={args.noise} step={args.step_size}"
    )
    start = time.time()
    best = (-1.0, -1e18, theta.copy())
    best_iteration = 0
    history = []

    def log_eval(it):
        nonlocal best, best_iteration
        r, s, st = evaluate_theta(theta, hidden, dev_seeds)
        rate = float(s.mean())
        mean_r = float(r.mean())
        history.append({"iteration": it, "dev_success_rate": rate, "dev_reward": mean_r, "mean_steps": float(st.mean())})
        print(f"  eval it={it:4d}  success={int(s.sum())}/{len(s)} ({rate:.0%})  reward={mean_r:7.1f}  steps={st.mean():6.1f}")
        if (rate, mean_r) > (best[0], best[1]):
            best = (rate, mean_r, theta.copy())
            best_iteration = it
        return rate

    log_eval(0)
    for it in range(1, args.iterations + 1):
        seeds = rng.integers(0, 1_000_000_000, size=args.rollouts)
        level = min(1.0, it / args.curriculum_ramp) if args.curriculum_ramp > 0 else 1.0
        init = initial_states(seeds, level)
        P = 2 * args.directions
        deltas = rng.standard_normal((args.directions, n_params))
        theta_batch = np.concatenate([theta[None, :] + args.noise * deltas, theta[None, :] - args.noise * deltas], axis=0)
        pidx = np.repeat(np.arange(P, dtype=np.int64), args.rollouts)
        init_big = np.tile(init, (P, 1))
        rewards, success, steps = rollout_batch(theta_batch, pidx, init_big, hidden)
        per_policy = rewards.reshape(P, args.rollouts).mean(axis=1)
        r_plus = per_policy[: args.directions]
        r_minus = per_policy[args.directions :]
        scores = np.maximum(r_plus, r_minus)
        top_idx = np.argsort(scores)[-args.top :]
        sigma = float(np.std(np.concatenate([r_plus[top_idx], r_minus[top_idx]]))) + 1e-8
        update = ((r_plus[top_idx] - r_minus[top_idx])[:, None] * deltas[top_idx]).mean(axis=0)
        theta = theta + (args.step_size / sigma) * update
        if it % args.eval_every == 0 or it == args.iterations:
            log_eval(it)

    chosen = best[2]
    r, s, st, reasons, fuel = rollout_batch(chosen[None, :], np.zeros(args.eval_episodes, dtype=np.int64), initial_states(dev_seeds), hidden, record=True)
    names = ["landed", "missed_pad", "too_fast", "sideways", "too_tilted", "out_of_bounds", "fell_over", "timeout"]
    counts = {names[i]: int((reasons == i).sum()) for i in range(8) if int((reasons == i).sum()) > 0}
    print(f"Done in {time.time()-start:.1f}s. Final dev success {int(s.sum())}/{len(s)}. Best dev rate {best[0]:.0%} (reward {best[1]:.1f}).")
    print(f"  Best outcome counts: {counts}; mean steps {st.mean():.1f}")
    print(f"  Theta max abs: {np.abs(chosen).max():.3f}")
    if args.checkpoint:
        Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.checkpoint, chosen)

    # Save the learned network in the format used by the app and tests.
    architecture = [7, hidden, 2] if hidden else [7, 2]
    metadata = {
        "architecture": architecture,
        "hidden_layers": [hidden] if hidden else [],
        "activation": "tanh hidden; sigmoid thrust; tanh lean command",
        "inputs": list(STATE_NAMES),
        "observation_scale": OBS_SCALE.tolist(),
        "outputs": ["base throttle", "lean-angle command"],
        "motor_mixer": "PD attitude loop fires the side engines toward the wanted lean angle",
        "parameter_count": initial_parameter_count(hidden),
    }
    policy = MLPPolicy.from_theta(
        chosen,
        hidden,
        metadata=metadata,
        mixer={"att_kp": ATT_KP, "att_kd": ATT_KD, "tilt_cmd_max": TILT_CMD_MAX},
    )
    policy_path = Path(args.model_out)
    policy.save(policy_path)

    # Held-out test: same drops for the learned pilot, the teacher and random.
    test_seeds = range(args.test_seed_start, args.test_seed_start + args.test_episodes)
    ai_test = evaluate_policy(policy, test_seeds)
    test_payload = {
        "episodes": args.test_episodes,
        "seed_start": args.test_seed_start,
        "seed_end": args.test_seed_start + args.test_episodes - 1,
        "ai": ai_test,
        "expert": evaluate_expert(test_seeds),
        "random": evaluate_random(test_seeds),
    }
    metrics = {
        "project": "TriThrust",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "type": "Neural network + attitude motor mixer" if hidden else "Linear neural network + attitude motor mixer",
            "architecture": architecture,
            "hidden_layers": [hidden] if hidden else [],
            "activation": "tanh hidden; sigmoid thrust; tanh lean command",
            "parameters": policy.parameter_count,
            "inputs": list(STATE_NAMES),
            "observation_scale": OBS_SCALE.tolist(),
            "outputs": ["base throttle", "lean-angle command"],
            "motor_mixer": "PD attitude loop: Kp %.1f, Kd %.1f, max lean %.2f rad" % (ATT_KP, ATT_KD, TILT_CMD_MAX),
        },
        "training": {
            "method": "Augmented Random Search (trial-and-error reinforcement learning)",
            "policy": ("7 → %d → 2 network" % hidden) if hidden else "7 → 2 linear network",
            "iterations": args.iterations,
            "directions": args.directions,
            "rollouts_per_direction": args.rollouts,
            "top_directions": args.top,
            "noise": args.noise,
            "step_size": args.step_size,
            "random_seed": args.seed,
            "training_episodes": args.iterations * 2 * args.directions * args.rollouts,
            "best_iteration": best_iteration,
            "train_seconds": round(time.time() - start, 1),
            "reward": {
                "progress_scale": PHI_SCALE,
                "alive_bonus": ALIVE_BONUS,
                "landing_bonus": SUCCESS_BONUS,
                "crash_penalty": CRASH_PENALTY,
                "fuel_cost": W_FUEL,
            },
        },
        "dev": {
            "episodes": args.eval_episodes,
            "seed_start": 20_000,
            "history": history,
            "best_success_rate": best[0],
            "best_reward": best[1],
        },
        "test": test_payload,
    }
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model: {policy_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Test drops: AI {ai_test['successes']}/{ai_test['episodes']}, teacher {test_payload['expert']['successes']}/{args.test_episodes}, random {test_payload['random']['successes']}/{args.test_episodes}")


if __name__ == "__main__":
    main()
