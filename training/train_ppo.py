"""Train the 3D MuJoCo rocket lander with PPO (reinforcement learning).

Run from the rocket-landing folder:
    python training/train_ppo.py

The policy starts with random weights and learns by trial and error from the
landing reward. MuJoCo runs the 3D rigid-body physics. Stable-Baselines3 runs
PPO. The best validation checkpoint is exported to models/ppo3d_policy.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor  # noqa: E402

from simulation.mujoco_lander import (  # noqa: E402
    ACTION_SIZE,
    ALIVE_BONUS,
    CRASH_PENALTY,
    DT,
    HALF_HEIGHT,
    MAX_STEPS,
    MAX_THRUST,
    MAX_TORQUE,
    OBS_SIZE,
    PAD_APPROACH_PENALTY,
    PAD_RADIUS,
    PHI_SCALE,
    REWARD_SCALE,
    SAFE_TILT,
    SAFE_VH,
    SAFE_VZ,
    SUCCESS_BONUS,
    TIMEOUT_PENALTY,
    TILT_CMD_MAX,
    TOUCHDOWN_SHAPING,
    RocketLander3D,
    run_episode_3d,
)
from training.expert_3d import RulePilot3D  # noqa: E402
from training.ppo_policy import PPO3DPolicy  # noqa: E402


OBS_NAMES = [
    "x",
    "y",
    "height",
    "vx",
    "vy",
    "vz",
    "body_z_x",
    "body_z_y",
    "wx",
    "wy",
    "wz",
    "fuel",
]


def random_policy(seed: int):
    rng = np.random.default_rng(seed * 7919 + 900_000)

    def act(obs: np.ndarray) -> np.ndarray:
        return rng.uniform(-1.0, 1.0, size=ACTION_SIZE)

    return act


def model_policy(model: PPO):
    def act(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float64)

    return act


def summarize_3d(results: list[dict]) -> dict:
    count = len(results)
    successes = [r for r in results if r["success"]]
    reasons = Counter(r["reason"] for r in results)
    summary = {
        "episodes": count,
        "successes": len(successes),
        "success_rate": round(len(successes) / max(count, 1), 4),
        "failure_reasons": dict(sorted(reasons.items())),
    }
    if successes:
        summary.update(
            {
                "mean_score": round(float(np.mean([r["score"] for r in successes])), 2),
                "mean_fuel_percent": round(
                    100.0 * float(np.mean([r["fuel_used"] for r in successes])), 1
                ),
                "mean_duration": round(float(np.mean([r["duration"] for r in successes])), 2),
                "worst_touchdown_vz": round(
                    float(max(abs(r["touchdown_vz"]) for r in successes)), 2
                ),
                "worst_touchdown_vh": round(
                    float(max(abs(r["touchdown_vh"]) for r in successes)), 2
                ),
                "worst_touchdown_angle_deg": round(
                    float(max(abs(r["touchdown_angle_deg"]) for r in successes)), 2
                ),
            }
        )
    return summary


def evaluate(policy_fn, seeds, difficulty: float = 1.0) -> tuple[dict, float]:
    summaries = []
    returns = []
    for seed in seeds:
        res = run_episode_3d(policy_fn, int(seed), record=False, difficulty=difficulty)
        summaries.append(res["summary"])
        returns.append(float(res["return"]))
    return summarize_3d(summaries), float(np.mean(returns)) if returns else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the 3D MuJoCo lander with PPO.")
    parser.add_argument("--timesteps", type=int, default=450_000)
    parser.add_argument("--chunk", type=int, default=20_480)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda", type=float, default=0.98)
    parser.add_argument("--clip-range", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--log-std-init", type=float, default=-2.0)
    parser.add_argument("--target-kl", type=float, default=0.02)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--curriculum-mode", choices=["adaptive", "linear", "none"], default="none")
    parser.add_argument("--curriculum-steps", type=int, default=240_000)
    parser.add_argument("--curriculum-episodes", type=int, default=15)
    parser.add_argument("--curriculum-seed-start", type=int, default=40_000)
    parser.add_argument("--difficulty-step", type=float, default=0.15)
    parser.add_argument("--advance-success", type=float, default=0.75)
    parser.add_argument("--start-difficulty", type=float, default=1.0)
    parser.add_argument("--eval-difficulty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-episodes", type=int, default=30)
    parser.add_argument("--dev-seed-start", type=int, default=20_000)
    parser.add_argument("--test-episodes", type=int, default=300)
    parser.add_argument("--test-seed-start", type=int, default=50_000)
    parser.add_argument("--demo-episodes", type=int, default=160, help="Rule-teacher episodes for the behavior-cloning warm start (0 disables).")
    parser.add_argument("--demo-seed-start", type=int, default=800_000)
    parser.add_argument("--bc-steps", type=int, default=1500)
    parser.add_argument("--bc-batch", type=int, default=256)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--model-out", type=str, default=str(PROJECT_ROOT / "models" / "ppo3d_policy.json"))
    parser.add_argument("--metrics-out", type=str, default=str(PROJECT_ROOT / "models" / "ppo3d_metrics.json"))
    parser.add_argument("--zip-out", type=str, default=str(PROJECT_ROOT / "models" / "ppo3d_best.zip"))
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.torch_threads))

    vec_env = VecMonitor(DummyVecEnv([lambda: RocketLander3D() for _ in range(args.n_envs)]))
    vec_env.env_method("set_difficulty", args.start_difficulty)
    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        target_kl=args.target_kl if args.target_kl > 0 else None,
        learning_rate=args.learning_rate,
        ent_coef=args.ent_coef,
        policy_kwargs={
            "net_arch": [64, 64],
            "activation_fn": torch.nn.Tanh,
            "log_std_init": args.log_std_init,
        },
        seed=args.seed,
        device="cpu",
        verbose=args.verbose,
    )

    warm_start = None
    if args.demo_episodes > 0:
        teacher = RulePilot3D()
        demo_env = RocketLander3D()
        demo_obs: list[np.ndarray] = []
        demo_act: list[np.ndarray] = []
        for i in range(args.demo_episodes):
            level = 0.25 + 0.75 * ((i % 4) / 3.0)
            demo_env.set_difficulty(level)
            obs_d, _ = demo_env.reset(seed=args.demo_seed_start + i)
            done_d = False
            while not done_d:
                action_d = np.clip(teacher.act(obs_d), -1.0, 1.0)
                demo_obs.append(obs_d.copy())
                demo_act.append(action_d)
                obs_d, _, term_d, trunc_d, _ = demo_env.step(action_d)
                done_d = term_d or trunc_d
        x_demo = torch.tensor(np.asarray(demo_obs), dtype=torch.float32)
        y_demo = torch.tensor(np.asarray(demo_act), dtype=torch.float32)
        gen = torch.Generator().manual_seed(args.seed)
        bc_params = list(model.policy.mlp_extractor.policy_net.parameters()) + list(
            model.policy.action_net.parameters()
        )
        bc_opt = torch.optim.Adam(bc_params, lr=args.bc_lr)
        bc_loss = 0.0
        model.policy.set_training_mode(True)
        for _ in range(args.bc_steps):
            idx = torch.randint(0, x_demo.shape[0], (args.bc_batch,), generator=gen)
            pred = model.policy.action_net(model.policy.mlp_extractor.policy_net(x_demo[idx]))
            loss = torch.nn.functional.mse_loss(pred, y_demo[idx])
            bc_opt.zero_grad()
            loss.backward()
            bc_opt.step()
            bc_loss = float(loss.item())
        with torch.no_grad():
            model.policy.log_std.data.fill_(args.log_std_init)
        warm_start = {
            "enabled": True,
            "teacher": "rule-based guidance controller (training/expert_3d.py)",
            "demo_episodes": int(args.demo_episodes),
            "demo_transitions": int(x_demo.shape[0]),
            "bc_steps": int(args.bc_steps),
            "bc_batch": int(args.bc_batch),
            "bc_learning_rate": args.bc_lr,
            "bc_final_mse": round(bc_loss, 5),
        }
        print(
            f"Teacher warm start: demos={args.demo_episodes} transitions={x_demo.shape[0]} "
            f"bc_steps={args.bc_steps} final_mse={bc_loss:.5f}",
            flush=True,
        )

    dev_seeds = list(range(args.dev_seed_start, args.dev_seed_start + args.dev_episodes))
    cur_seeds = list(
        range(args.curriculum_seed_start, args.curriculum_seed_start + args.curriculum_episodes)
    )
    test_seeds = list(range(args.test_seed_start, args.test_seed_start + args.test_episodes))
    zip_path = Path(args.zip_out)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    best = (-1.0, -1e18, 0, None)  # success rate, mean return, timesteps, no model yet
    best_model = None
    history: list[dict] = []
    start = time.time()
    train_level = float(args.start_difficulty)

    def evaluate_and_log(timesteps: int, level: float) -> float:
        nonlocal best
        summary, mean_return = evaluate(model_policy(model), dev_seeds, difficulty=args.eval_difficulty)
        rate = float(summary["success_rate"])
        entry = {
            "timesteps": int(timesteps),
            "train_difficulty": round(level, 3),
            "dev_success_rate": rate,
            "mean_reward": round(mean_return * 100.0, 2),
            "dev_reward": round(mean_return * 100.0, 2),
            "mean_steps": 0.0,
            "dev_successes": summary["successes"],
            "dev_episodes": summary["episodes"],
        }
        history.append(entry)
        recent = list(model.ep_info_buffer or [])
        recent_rew = round(float(np.mean([e["r"] for e in recent])) * 100.0, 1) if recent else 0.0
        recent_len = round(float(np.mean([e["l"] for e in recent])), 1) if recent else 0.0
        std = float(torch.exp(model.policy.log_std.detach()).mean().item())
        print(
            f"  eval t={timesteps:7d}  level={level:.2f}  success={summary['successes']}/{summary['episodes']} "
            f"({rate:.0%})  reward={mean_return * 100.0:7.1f}  std={std:.2f} "
            f"train_ep={recent_rew:6.1f} len={recent_len:5.1f}  elapsed={time.time() - start:.1f}s",
            flush=True,
        )
        if (rate, mean_return) > (best[0], best[1]) and (timesteps > 0 or warm_start):
            best = (rate, mean_return, int(timesteps), None)
            model.save(str(zip_path))
        if timesteps > 0 and args.curriculum_mode == "adaptive" and level < 1.0:
            cur_summary, _ = evaluate(model_policy(model), cur_seeds, difficulty=level)
            cur_rate = float(cur_summary["success_rate"])
            entry["curriculum_success_rate"] = cur_rate
            print(
                f"    curriculum level={level:.2f}  success={cur_summary['successes']}/{cur_summary['episodes']} "
                f"({cur_rate:.0%})  target={args.advance_success:.0%}",
                flush=True,
            )
            if cur_rate >= args.advance_success:
                level = round(min(1.0, level + args.difficulty_step), 4)
                vec_env.env_method("set_difficulty", level)
                print(f"    curriculum -> level={level:.2f}", flush=True)
        return level

    print(
        f"PPO 3D MuJoCo: timesteps={args.timesteps} envs={args.n_envs} chunk={args.chunk} "
        f"curriculum={args.curriculum_mode} obs={OBS_SIZE} actions={ACTION_SIZE} seed={args.seed}",
        flush=True,
    )
    train_level = evaluate_and_log(0, train_level)

    total = int(model.num_timesteps)
    while total < args.timesteps:
        step = min(args.chunk, args.timesteps - total)
        model.learn(total_timesteps=step, reset_num_timesteps=False)
        total = int(model.num_timesteps)
        if args.curriculum_mode == "linear" and args.curriculum_steps > 0:
            train_level = args.start_difficulty + (1.0 - args.start_difficulty) * min(
                1.0, total / args.curriculum_steps
            )
            vec_env.env_method("set_difficulty", train_level)
        train_level = evaluate_and_log(total, train_level)

    # Pick the best checkpoint saved on disk.
    best_rate, best_return, best_steps, _ = best
    if best_rate < 0.0:
        best_model = model
        best_rate, best_return, best_steps = 0.0, 0.0, int(total)
    elif zip_path.exists():
        best_model = PPO.load(str(zip_path), device="cpu")
    else:
        best_model = model
    print(f"Best dev: {best_rate:.0%} success, reward {best_return * 100.0:.1f}, timesteps {best_steps}", flush=True)

    # Verify NumPy export matches Stable-Baselines3 deterministic actions.
    metadata = {
        "architecture": [OBS_SIZE, 64, 64, ACTION_SIZE],
        "hidden_layers": [64, 64],
        "activation": "tanh",
        "framework": "Stable-Baselines3 PPO",
        "inputs": OBS_NAMES,
        "outputs": ["throttle command", "lean x command", "lean y command"],
        "action_space": "[-1, 1]^3",
        "motor_mixer": "PD attitude loop: Kp 4000, Kd 3000, max torque 1500 N m, max lean 0.35 rad",
    }
    policy = PPO3DPolicy.from_sb3(best_model, metadata)
    rng = np.random.default_rng(7)
    env_probe = RocketLander3D()
    obs_probe, _ = env_probe.reset(seed=7)
    max_diff = 0.0
    for _ in range(50):
        action_expr = np.asarray(best_model.predict(obs_probe, deterministic=True)[0], dtype=np.float64)
        action_json = policy.act(obs_probe)
        max_diff = max(max_diff, float(np.max(np.abs(action_expr - action_json))))
        obs_probe, _, term, trunc, _ = env_probe.step(action_expr)
        if term or trunc:
            obs_probe, _ = env_probe.reset(seed=int(rng.integers(0, 1_000_000)))
    print(f"NumPy export max action diff: {max_diff:.2e}", flush=True)
    if max_diff > 1e-4:
        raise RuntimeError("NumPy PPO export does not match Stable-Baselines3 policy")
    policy_path = Path(args.model_out)
    policy.save(policy_path)

    # Held-out test: trained PPO and random actions on the same drops.
    ppo_test, _ = evaluate(model_policy(best_model), test_seeds)
    random_test, _ = evaluate(random_policy(1), test_seeds)
    train_seconds = round(time.time() - start, 1)

    metrics = {
        "project": "TriThrust 3D",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "type": "PPO actor network (MLP) + MuJoCo attitude motor mixer",
            "architecture": [OBS_SIZE, 64, 64, ACTION_SIZE],
            "hidden_layers": [64, 64],
            "activation": "tanh",
            "parameters": policy.parameter_count,
            "inputs": OBS_NAMES,
            "outputs": ["throttle command", "lean x command", "lean y command"],
            "motor_mixer": metadata["motor_mixer"],
            "physics_engine": "MuJoCo 4.2.0",
            "policy_file": "ppo3d_policy.json",
        },
        "training": {
            "method": "Proximal Policy Optimization (PPO, reinforcement learning)",
            "library": "Stable-Baselines3 2.9.2",
            "physics_engine": "MuJoCo 4.2.0",
            "timesteps": int(best_steps),
            "total_timesteps": int(total),
            "warm_start": warm_start or {"enabled": False},
            "n_envs": args.n_envs,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip_range": args.clip_range,
            "learning_rate": args.learning_rate,
            "ent_coef": args.ent_coef,
            "log_std_init": args.log_std_init,
            "target_kl": args.target_kl if args.target_kl > 0 else None,
            "curriculum_mode": args.curriculum_mode,
            "curriculum_steps": args.curriculum_steps,
            "difficulty_step": args.difficulty_step,
            "advance_success": args.advance_success,
            "start_difficulty": args.start_difficulty,
            "final_train_difficulty": round(train_level, 3),
            "eval_difficulty": args.eval_difficulty,
            "random_seed": args.seed,
            "train_seconds": train_seconds,
            "best_dev_timesteps": int(best_steps),
            "dt": DT,
            "max_steps": MAX_STEPS,
            "reward": {
                "progress_scale": PHI_SCALE,
                "alive_bonus": ALIVE_BONUS,
                "landing_bonus": SUCCESS_BONUS,
                "crash_penalty": CRASH_PENALTY,
                "timeout_penalty": TIMEOUT_PENALTY,
                "touchdown_shaping": TOUCHDOWN_SHAPING,
                "pad_approach_penalty": PAD_APPROACH_PENALTY,
                "reward_scale": REWARD_SCALE,
            },
        },
        "dev": {
            "episodes": args.dev_episodes,
            "seed_start": args.dev_seed_start,
            "history": history,
            "best_success_rate": best_rate,
            "best_reward": round(best_return * 100.0, 2),
        },
        "test": {
            "episodes": args.test_episodes,
            "seed_start": args.test_seed_start,
            "seed_end": args.test_seed_start + args.test_episodes - 1,
            "ppo": ppo_test,
            "random": random_test,
        },
    }
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved policy: {policy_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Test drops: PPO {ppo_test['successes']}/{args.test_episodes}, random {random_test['successes']}/{args.test_episodes}")


if __name__ == "__main__":
    main()
