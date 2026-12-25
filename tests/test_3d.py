"""Automated checks for the 3D MuJoCo rocket lander, PPO policy and 3D web API.

Run from the rocket-landing folder:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app  # noqa: E402
from simulation.mujoco_lander import (  # noqa: E402
    ACTION_SIZE,
    DT,
    HALF_HEIGHT,
    MAX_STEPS,
    OBS_SIZE,
    PAD_RADIUS,
    STATE_SIZE,
    RocketLander3D,
    random_policy,
    run_episode_3d,
)
from training.ppo_policy import PPO3DPolicy  # noqa: E402

POLICY_PATH = ROOT / "models" / "ppo3d_policy.json"
METRICS_PATH = ROOT / "models" / "ppo3d_metrics.json"

OUTCOMES_3D = {
    "landed",
    "missed_pad",
    "too_fast",
    "sideways_speed",
    "too_tilted",
    "out_of_bounds",
    "fell_over",
    "timeout",
}


class MuJoCoEnvTests(unittest.TestCase):
    def test_reset_is_deterministic_and_has_expected_shapes(self) -> None:
        env = RocketLander3D()
        first, _ = env.reset(seed=123)
        second, _ = env.reset(seed=123)
        third, _ = env.reset(seed=124)
        self.assertEqual(first.shape, (OBS_SIZE,))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, third))
        self.assertEqual(env.action_space.shape, (ACTION_SIZE,))
        self.assertEqual(env.observation_space.shape, (OBS_SIZE,))

    def test_full_difficulty_covers_designed_start_ranges(self) -> None:
        env = RocketLander3D()
        xs, ys, hs, vzs = [], [], [], []
        for seed in range(150):
            env.reset(seed=seed)
            x, y, z = [float(v) for v in env.data.qpos[0:3]]
            xs.append(x)
            ys.append(y)
            hs.append(z - HALF_HEIGHT)
            vzs.append(float(env.data.qvel[2]))
        self.assertLessEqual(max(abs(v) for v in xs), 7.0 + 1e-6)
        self.assertLessEqual(max(abs(v) for v in ys), 7.0 + 1e-6)
        self.assertGreater(max(abs(v) for v in xs), 4.0)
        self.assertGreaterEqual(min(hs), 16.0 - 1e-6)
        self.assertLessEqual(max(hs), 24.0 + 1e-6)
        self.assertGreaterEqual(min(vzs), -3.0 - 1e-6)
        self.assertLessEqual(max(vzs), -0.5 + 1e-6)

    def test_easy_difficulty_shrinks_start_ranges(self) -> None:
        env = RocketLander3D()
        env.set_difficulty(0.25)
        for seed in range(100):
            env.reset(seed=seed)
            x, y, z = [float(v) for v in env.data.qpos[0:3]]
            h = z - HALF_HEIGHT
            self.assertLessEqual(abs(x), 7.0 * 0.25 + 1e-6)
            self.assertLessEqual(abs(y), 7.0 * 0.25 + 1e-6)
            self.assertGreaterEqual(h, 10.0 - 1e-6)
            self.assertLessEqual(h, 14.25 + 1e-6)

    def test_hover_action_is_finite_and_burns_fuel(self) -> None:
        env = RocketLander3D()
        obs, _ = env.reset(seed=7)
        fuel_before = env.fuel
        obs, reward, terminated, truncated, info = env.step([0.0, 0.0, 0.0])
        self.assertEqual(obs.shape, (OBS_SIZE,))
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertTrue(math.isfinite(float(reward)))
        self.assertLess(env.fuel, fuel_before)
        self.assertFalse(terminated and truncated)
        self.assertIn(info["reason"], OUTCOMES_3D)
        self.assertEqual(env.last_engines.shape, (5,))

    def test_soft_touchdown_on_pad_is_a_success(self) -> None:
        env = RocketLander3D()
        env.reset(seed=1)
        env.data.qpos[0:3] = [0.0, 0.0, HALF_HEIGHT + 0.01]
        env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[0:6] = [0.0, 0.0, -0.5, 0.0, 0.0, 0.0]
        mujoco.mj_forward(env.model, env.data)
        _, reward, terminated, truncated, info = env.step([0.0, 0.0, 0.0])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["success"])
        self.assertEqual(info["reason"], "landed")
        self.assertGreater(float(reward), 0.0)
        self.assertEqual(env.playback_state()[2] > 0.0, True)
        self.assertEqual(env.last_touchdown["distance"] <= PAD_RADIUS, True)

    def test_missed_pad_is_not_a_success(self) -> None:
        env = RocketLander3D()
        env.reset(seed=1)
        env.data.qpos[0:3] = [5.0, 0.0, HALF_HEIGHT + 0.01]
        env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[0:6] = [0.0, 0.0, -0.5, 0.0, 0.0, 0.0]
        mujoco.mj_forward(env.model, env.data)
        _, _, terminated, _, info = env.step([0.0, 0.0, 0.0])
        self.assertTrue(terminated)
        self.assertFalse(info["success"])
        self.assertEqual(info["reason"], "missed_pad")

    def test_step_after_episode_end_raises(self) -> None:
        env = RocketLander3D()
        env.reset(seed=1)
        env.data.qpos[0:3] = [0.0, 0.0, HALF_HEIGHT + 0.01]
        env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[0:6] = [0.0, 0.0, -0.5, 0.0, 0.0, 0.0]
        mujoco.mj_forward(env.model, env.data)
        env.step([0.0, 0.0, 0.0])
        with self.assertRaises(RuntimeError):
            env.step([0.0, 0.0, 0.0])

    def test_random_episode_returns_complete_summary(self) -> None:
        rng = np.random.default_rng(99)
        result = run_episode_3d(lambda obs: random_policy(obs, rng), 12, record=True)
        summary = result["summary"]
        self.assertIn(summary["reason"], OUTCOMES_3D)
        self.assertEqual(summary["success"], summary["reason"] == "landed")
        self.assertGreater(summary["steps"], 0)
        self.assertLessEqual(summary["steps"], MAX_STEPS)
        self.assertEqual(len(result["states"]), summary["steps"] + 1)
        self.assertEqual(len(result["actions"]), summary["steps"])
        self.assertEqual(len(result["states"][0]), STATE_SIZE)
        self.assertTrue(all(len(action) == 5 for action in result["actions"]))
        self.assertTrue(
            all(0.0 <= value <= 1.0 for action in result["actions"] for value in action)
        )
        json.dumps(result["summary"])


class PPOPolicy3DTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy = PPO3DPolicy.load(POLICY_PATH)
        cls.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    def test_model_shape_and_parameter_count(self) -> None:
        self.assertEqual(self.policy.metadata["architecture"], [12, 64, 64, 3])
        self.assertEqual(self.policy.metadata["hidden_layers"], [64, 64])
        self.assertEqual(self.policy.parameter_count, 12 * 64 + 64 + 64 * 64 + 64 + 64 * 3 + 3)
        self.assertEqual(self.policy.layers[0]["W"].shape, (12, 64))
        self.assertEqual(self.policy.layers[-1]["W"].shape, (64, 3))

    def test_policy_actions_are_valid_and_deterministic(self) -> None:
        env = RocketLander3D()
        for seed in range(10):
            obs, _ = env.reset(seed=seed)
            first = self.policy.act(obs)
            second = self.policy.act(obs)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(first.shape, (ACTION_SIZE,))
            self.assertTrue(np.all(np.isfinite(first)))
            self.assertTrue(np.all((first >= -1.0) & (first <= 1.0)))
            obs, reward, terminated, truncated, _ = env.step(first)
            self.assertTrue(math.isfinite(float(reward)))
            if terminated or truncated:
                break

    def test_3d_episode_is_deterministic(self) -> None:
        first = run_episode_3d(self.policy.act, 50000)["summary"]
        second = run_episode_3d(self.policy.act, 50000)["summary"]
        self.assertEqual(first, second)

    def test_metrics_are_internally_consistent(self) -> None:
        m = self.metrics
        self.assertEqual(m["project"], "TriThrust 3D")
        self.assertEqual(m["model"]["architecture"], [12, 64, 64, 3])
        self.assertEqual(m["model"]["parameters"], self.policy.parameter_count)
        self.assertIn("PPO", m["training"]["method"])
        self.assertIn("MuJoCo", m["model"]["physics_engine"])
        self.assertGreaterEqual(m["training"]["total_timesteps"], 400_000)
        history = m["dev"]["history"]
        self.assertGreaterEqual(len(history), 2)
        self.assertEqual(history[0]["timesteps"], 0)
        self.assertEqual(
            [h["timesteps"] for h in history],
            sorted(h["timesteps"] for h in history),
        )
        test = m["test"]
        self.assertEqual(test["episodes"], 300)
        self.assertEqual(test["seed_start"], 50_000)
        self.assertEqual(test["seed_end"], 50_299)
        self.assertEqual(test["ppo"]["episodes"], 300)
        self.assertEqual(test["random"]["episodes"], 300)
        self.assertGreater(test["ppo"]["successes"], test["random"]["successes"])
        self.assertGreater(test["ppo"]["successes"], 0)
        self.assertEqual(sum(test["ppo"]["failure_reasons"].values()), 300)
        self.assertEqual(sum(test["random"]["failure_reasons"].values()), 300)


class Web3DApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app.config.update(TESTING=True)
        cls.client = app.test_client()

    def test_3d_page_loads_and_2d_page_links_to_it(self) -> None:
        response = self.client.get("/3d")
        self.assertEqual(response.status_code, 200)
        text = response.get_data(as_text=True)
        self.assertIn("/static/3d.js", text)
        self.assertIn("Live 3D landing simulation", text)
        self.assertIn("no-store", response.headers.get("Cache-Control", ""))
        response.close()
        index = self.client.get("/")
        self.assertIn('href="/3d"', index.get_data(as_text=True))
        index.close()

    def test_3d_static_assets(self) -> None:
        for path, needle in [
            ("/static/3d.css", "#sky3d"),
            ("/static/3d.js", "/api/3d/episode"),
        ]:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn(needle, response.get_data(as_text=True))
                response.close()
                response.close()

    def test_3d_health(self) -> None:
        response = self.client.get("/api/3d/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {"ok": True, "model": "ppo3d_policy.json", "trained": True},
        )

    def test_3d_metrics_endpoint(self) -> None:
        response = self.client.get("/api/3d/metrics")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["project"], "TriThrust 3D")
        self.assertEqual(data["model"]["architecture"], [12, 64, 64, 3])
        self.assertEqual(data["world"]["dt"], DT)
        self.assertEqual(data["world"]["pad_radius"], PAD_RADIUS)
        self.assertEqual(data["test"]["episodes"], 300)
        self.assertIn("no-store", response.headers.get("Cache-Control", ""))
        response.close()

    def test_3d_episode_for_both_pilots(self) -> None:
        for pilot in ("ppo", "random"):
            with self.subTest(pilot=pilot):
                response = self.client.post("/api/3d/episode", json={"pilot": pilot, "seed": 50000})
                self.assertEqual(response.status_code, 200)
                self.assertIn("no-store", response.headers.get("Cache-Control", ""))
                data = response.get_json()
                self.assertEqual(data["pilot"], pilot)
                self.assertEqual(data["seed"], 50000)
                self.assertTrue(data["pilot_label"])
                summary = data["summary"]
                self.assertIn(summary["reason"], OUTCOMES_3D)
                self.assertEqual(len(data["actions"]), summary["steps"])
                self.assertEqual(len(data["states"]), summary["steps"] + 1)
                self.assertTrue(all(len(state) == STATE_SIZE for state in data["states"]))
                self.assertTrue(all(len(action) == 5 for action in data["actions"]))
                self.assertTrue(
                    all(0.0 <= value <= 1.0 for action in data["actions"] for value in action)
                )
                self.assertEqual(data["world"]["dt"], DT)
                json.dumps(data)
                response.close()

    def test_3d_random_pilot_does_not_land_and_is_deterministic(self) -> None:
        payload = {"pilot": "random", "seed": 424242}
        first = self.client.post("/api/3d/episode", json=payload).get_json()
        second = self.client.post("/api/3d/episode", json=payload).get_json()
        self.assertEqual(first, second)
        self.assertFalse(first["summary"]["success"])
        self.assertIn(first["summary"]["reason"], OUTCOMES_3D)

    def test_3d_ppo_episode_is_deterministic(self) -> None:
        payload = {"pilot": "ppo", "seed": 777}
        first = self.client.post("/api/3d/episode", json=payload).get_json()
        second = self.client.post("/api/3d/episode", json=payload).get_json()
        self.assertEqual(first, second)

    def test_3d_invalid_inputs(self) -> None:
        response = self.client.post("/api/3d/episode", json={"pilot": "cheat", "seed": 1})
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())
        for bad_seed in ["abc", None, [1], {"a": 1}]:
            with self.subTest(seed=bad_seed):
                response = self.client.post(
                    "/api/3d/episode", json={"pilot": "ppo", "seed": bad_seed}
                )
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())

    def test_3d_wrong_method_and_unknown_route(self) -> None:
        self.assertEqual(self.client.get("/api/3d/episode").status_code, 405)
        self.assertEqual(self.client.get("/api/3d/does-not-exist").status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
