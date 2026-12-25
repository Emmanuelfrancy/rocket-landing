"""Automated checks for TriThrust: physics, policies, metrics and the web API.

Run from the rocket-landing folder:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app  # noqa: E402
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
    ROCKET_LENGTH,
    SAFE_ANGLE,
    SAFE_VX,
    SAFE_VY,
    X_BOUND,
    Y_BOUND,
    RocketEnv,
    inertia,
    run_episode,
)
from training.expert import ExpertPilot, RandomPilot  # noqa: E402
from training.policy import MLPPolicy  # noqa: E402


POLICY_PATH = ROOT / "models" / "policy.json"
METRICS_PATH = ROOT / "models" / "metrics.json"

ALL_OUTCOMES = {
    "landed",
    "missed_pad",
    "too_fast",
    "sideways_speed",
    "too_tilted",
    "out_of_bounds",
    "fell_over",
    "timeout",
}


def make_env(state: np.ndarray, fuel: float = FUEL_MASS, steps: int = 0) -> RocketEnv:
    """Build an environment positioned at an exact state for edge tests."""
    env = RocketEnv(seed=0)
    env.reset(0)
    env.state = np.asarray(state, dtype=np.float64)
    env.initial_fuel = fuel
    env.steps = steps
    return env


class PhysicsTests(unittest.TestCase):
    def test_reset_is_deterministic_and_seed_dependent(self) -> None:
        env = RocketEnv(seed=123)
        first = env.reset(123)
        second = env.reset(123)
        third = env.reset(124)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, third))
        self.assertEqual(len(first), 7)

    def test_initial_state_is_inside_designed_ranges(self) -> None:
        env = RocketEnv(seed=42)
        states = np.array([env.reset(seed) for seed in range(300)])
        self.assertTrue(np.all(np.abs(states[:, 0]) <= 32.0))
        self.assertTrue(np.all((states[:, 1] >= 130.0) & (states[:, 1] <= 185.0)))
        self.assertTrue(np.all(np.abs(states[:, 2]) <= 3.5))
        self.assertTrue(np.all((states[:, 3] >= -7.0) & (states[:, 3] <= -1.0)))
        self.assertTrue(np.all(np.abs(states[:, 4]) <= 0.15))
        self.assertTrue(np.all((states[:, 6] >= 0.82 * FUEL_MASS) & (states[:, 6] <= FUEL_MASS)))

    def test_centre_thrust_burns_fuel_and_pushes_along_rocket_axis(self) -> None:
        fuel = 320.0
        env = make_env([0.0, 150.0, 0.0, -2.0, 0.2, 0.0, fuel], fuel)
        mass = DRY_MASS + fuel
        state, info = env.step([0.5, 0.0, 0.0])

        self.assertFalse(info.done)
        self.assertAlmostEqual(state[6], fuel - FUEL_RATE * 0.5 * DT, places=9)
        self.assertAlmostEqual(state[2], 0.5 * MAX_THRUST * np.sin(0.2) / mass * DT, places=9)
        self.assertAlmostEqual(
            state[3], -2.0 + (0.5 * MAX_THRUST * np.cos(0.2) / mass - GRAVITY) * DT, places=9
        )
        self.assertEqual(state[5], 0.0)

    def test_side_engines_turn_in_opposite_directions(self) -> None:
        mass = DRY_MASS + FUEL_MASS
        expected = ENGINE_ARM * MAX_THRUST / inertia(mass) * DT

        left_env = make_env([0.0, 150.0, 0.0, 0.0, 0.0, 0.0, FUEL_MASS])
        left_state, _ = left_env.step([0.0, 1.0, 0.0])

        right_env = make_env([0.0, 150.0, 0.0, 0.0, 0.0, 0.0, FUEL_MASS])
        right_state, _ = right_env.step([0.0, 0.0, 1.0])

        self.assertAlmostEqual(left_state[5], expected, places=9)
        self.assertAlmostEqual(right_state[5], -expected, places=9)
        self.assertGreater(left_state[3], -GRAVITY * DT)  # side engine adds lift
        self.assertGreater(right_state[3], -GRAVITY * DT)

    def test_fuel_exhaustion_turns_engines_off(self) -> None:
        env = make_env([0.0, 100.0, 3.0, -1.0, 0.1, 0.2, 0.0], fuel=0.0)
        state, info = env.step([1.0, 1.0, 1.0])
        self.assertFalse(info.done)
        self.assertEqual(state[6], 0.0)
        self.assertAlmostEqual(state[2], 3.0, places=9)  # no horizontal force
        self.assertAlmostEqual(state[3], -1.0 - GRAVITY * DT, places=9)  # free fall
        self.assertAlmostEqual(state[5], 0.2, places=9)  # no torque

    def test_fuel_never_goes_negative(self) -> None:
        env = make_env([0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.001], fuel=0.001)
        state, _ = env.step([1.0, 1.0, 1.0])
        self.assertEqual(state[6], 0.0)

    def test_heavier_rocket_accelerates_less(self) -> None:
        heavy = make_env([0.0, 100.0, 0.0, 0.0, 0.0, 0.0, FUEL_MASS], fuel=FUEL_MASS)
        light = make_env([0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 10.0], fuel=10.0)
        heavy_state, _ = heavy.step([1.0, 0.0, 0.0])
        light_state, _ = light.step([1.0, 0.0, 0.0])
        self.assertGreater(light_state[3], heavy_state[3])
        self.assertAlmostEqual(heavy_state[2], light_state[2], places=9)

    def test_actions_are_clipped_to_throttle_range(self) -> None:
        env = make_env([0.0, 150.0, 0.0, -1.0, 0.0, 0.0, FUEL_MASS])
        high, _ = env.step([5.0, 5.0, 5.0])
        self.assertAlmostEqual(high[3], -1.0 + (3.0 * MAX_THRUST / (DRY_MASS + FUEL_MASS) - GRAVITY) * DT, places=9)
        env = make_env([0.0, 150.0, 0.0, -1.0, 0.0, 0.0, FUEL_MASS])
        low, _ = env.step([-2.0, -2.0, -2.0])
        self.assertAlmostEqual(low[3], -1.0 - GRAVITY * DT, places=9)

    def test_state_stays_finite_during_an_episode(self) -> None:
        env = RocketEnv(seed=11)
        env.reset(11)
        info = None
        for _ in range(200):
            state, info = env.step([0.4, 0.3, 0.3])
            self.assertTrue(np.all(np.isfinite(state)))
            if info.done:
                break
        self.assertIsNotNone(info)

    def test_done_episode_rejects_more_steps(self) -> None:
        env = make_env([0.0, 0.001, 0.0, -0.5, 0.0, 0.0, FUEL_MASS])
        _, info = env.step([0.0, 0.0, 0.0])
        self.assertTrue(info.done)
        with self.assertRaises(RuntimeError):
            env.step([0.0, 0.0, 0.0])


class OutcomeTests(unittest.TestCase):
    """Force the simulator into every possible terminal outcome."""

    def _ground_case(self, **overrides) -> tuple[RocketEnv, object]:
        values = {"x": 0.0, "y": 0.0001, "vx": 0.0, "vy": -0.5, "angle": 0.0, "omega": 0.0, "fuel": FUEL_MASS}
        values.update(overrides)
        env = make_env(
            [values["x"], values["y"], values["vx"], values["vy"], values["angle"], values["omega"], values["fuel"]],
            fuel=values["fuel"],
        )
        _, info = env.step([0.0, 0.0, 0.0])
        return env, info

    def test_soft_landing(self) -> None:
        env, info = self._ground_case()
        self.assertTrue(env.info.done)
        self.assertTrue(info.success)
        self.assertEqual(info.reason, "landed")
        self.assertEqual(env.state[1], 0.0)

    def test_landing_just_inside_all_limits(self) -> None:
        env, info = self._ground_case(x=10.4, vx=0.9, vy=-0.5, angle=0.09)
        self.assertTrue(info.success)
        self.assertEqual(info.reason, "landed")
        self.assertGreater(env.state[1], -0.01)

    def test_every_unsafe_ground_outcome(self) -> None:
        cases = [
            ("missed_pad", {"x": 11.0}),
            ("too_fast", {"vy": -3.0}),
            ("sideways_speed", {"vx": 1.2}),
            ("too_tilted", {"angle": 0.2}),
        ]
        for expected_reason, overrides in cases:
            with self.subTest(reason=expected_reason):
                env, info = self._ground_case(**overrides)
                self.assertTrue(info.done)
                self.assertFalse(info.success)
                self.assertEqual(info.reason, expected_reason)
                self.assertEqual(env.state[1], 0.0)

    def test_just_outside_vertical_limit_fails(self) -> None:
        env, info = self._ground_case(vy=-2.43)
        self.assertFalse(info.success)
        self.assertEqual(info.reason, "too_fast")

    def test_out_of_bounds_sideways(self) -> None:
        env = make_env([X_BOUND - 0.05, 50.0, 2.0, 0.0, 0.0, 0.0, FUEL_MASS])
        _, info = env.step([0.0, 0.0, 0.0])
        self.assertFalse(info.success)
        self.assertEqual(info.reason, "out_of_bounds")
        self.assertGreater(abs(env.state[0]), X_BOUND)

    def test_out_of_bounds_above(self) -> None:
        env = make_env([0.0, Y_BOUND - 0.1, 0.0, 5.0, 0.0, 0.0, FUEL_MASS])
        _, info = env.step([0.0, 0.0, 0.0])
        self.assertFalse(info.success)
        self.assertEqual(info.reason, "out_of_bounds")
        self.assertGreater(env.state[1], Y_BOUND)

    def test_fell_over(self) -> None:
        env = make_env([0.0, 100.0, 0.0, 0.0, 1.19, 0.5, FUEL_MASS])
        _, info = env.step([0.0, 0.0, 0.0])
        self.assertFalse(info.success)
        self.assertEqual(info.reason, "fell_over")
        self.assertGreater(abs(env.state[4]), 1.2)

    def test_timeout(self) -> None:
        env = make_env([0.0, 100.0, 0.0, 0.0, 0.0, 0.0, FUEL_MASS], steps=MAX_STEPS - 1)
        _, info = env.step([0.0, 0.0, 0.0])
        self.assertFalse(info.success)
        self.assertEqual(info.reason, "timeout")
        self.assertEqual(env.steps, MAX_STEPS)

    def test_forced_outcomes_cover_all_eight_reasons(self) -> None:
        seen = {
            "landed": self._ground_case()[1].reason,
            "missed_pad": self._ground_case(x=11.0)[1].reason,
            "too_fast": self._ground_case(vy=-3.0)[1].reason,
            "sideways_speed": self._ground_case(vx=1.2)[1].reason,
            "too_tilted": self._ground_case(angle=0.2)[1].reason,
            "out_of_bounds": make_env([X_BOUND - 0.05, 50.0, 2.0, 0.0, 0.0, 0.0, FUEL_MASS]).step([0, 0, 0])[1].reason,
            "fell_over": make_env([0.0, 100.0, 0.0, 0.0, 1.19, 0.5, FUEL_MASS]).step([0, 0, 0])[1].reason,
            "timeout": make_env([0.0, 100.0, 0.0, 0.0, 0.0, 0.0, FUEL_MASS], steps=MAX_STEPS - 1).step([0, 0, 0])[1].reason,
        }
        self.assertEqual(set(seen.values()), ALL_OUTCOMES)

    def test_landing_safety_constants(self) -> None:
        self.assertAlmostEqual(LANDING_PAD_LIMIT, 10.5)
        self.assertAlmostEqual(SAFE_VY, 2.5)
        self.assertAlmostEqual(SAFE_VX, 1.0)
        self.assertAlmostEqual(SAFE_ANGLE, 0.10)
        self.assertAlmostEqual(DT, 0.05)
        self.assertAlmostEqual(ROCKET_LENGTH, 8.0)


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy = MLPPolicy.load(POLICY_PATH)
        cls.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    def test_model_shape_and_parameter_count(self) -> None:
        self.assertEqual(self.policy.metadata["architecture"], [7, 2])
        self.assertEqual(self.policy.parameter_count, 16)
        self.assertEqual(len(self.policy.layers), 1)
        self.assertEqual(self.policy.layers[0]["W"].shape, (7, 2))
        self.assertEqual(self.policy.layers[0]["b"].shape, (2,))
        self.assertEqual(set(self.policy.mixer), {"att_kp", "att_kd", "tilt_cmd_max"})

    def test_side_engines_fire_to_correct_tilt(self) -> None:
        # Zero weights mean zero raw outputs: base throttle 0.5, wanted lean 0.
        straight = MLPPolicy.from_theta(np.zeros(16), 0)
        base = [0.0, 100.0, 0.0, 0.0, 0.0, 0.0, FUEL_MASS]
        right_tilted = list(base)
        right_tilted[4] = 0.15
        left_tilted = list(base)
        left_tilted[4] = -0.15
        u_right = straight.act(np.asarray(right_tilted))
        u_left = straight.act(np.asarray(left_tilted))
        self.assertTrue(np.all((u_right >= 0.0) & (u_right <= 1.0)))
        self.assertTrue(np.all((u_left >= 0.0) & (u_left <= 1.0)))
        # Tilted clockwise (positive angle): right engine fires more to turn it back.
        self.assertGreater(u_right[2], u_right[1])
        # Tilted anticlockwise (negative angle): left engine fires more.
        self.assertGreater(u_left[1], u_left[2])

    def test_policy_outputs_three_valid_throttles(self) -> None:
        env = RocketEnv(seed=3)
        for seed in range(20):
            state = env.reset(seed)
            for _ in range(10):
                action = self.policy.act(state)
                self.assertEqual(action.shape, (3,))
                self.assertTrue(np.all(np.isfinite(action)))
                self.assertTrue(np.all((action >= 0.0) & (action <= 1.0)))
                state, _ = env.step(action)

    def test_expert_lands_60_fixed_drops(self) -> None:
        crew = ExpertPilot()
        results = [run_episode(crew.act, seed) for seed in range(300_000, 300_060)]
        failures = [r.summary() for r in results if not r.success]
        self.assertEqual(failures, [])
        self.assertTrue(all(r.reason == "landed" for r in results))

    def test_neural_pilot_lands_100_unseen_drops(self) -> None:
        results = [run_episode(self.policy.act, seed) for seed in range(200_000, 200_100)]
        failures = [r.summary() for r in results if not r.success]
        self.assertEqual(failures, [])
        self.assertTrue(all(r.score > 0 for r in results))
        self.assertTrue(all(r.fuel_used < FUEL_MASS for r in results))

    def test_neural_pilot_is_deterministic(self) -> None:
        first = run_episode(self.policy.act, 424_242).summary()
        second = run_episode(self.policy.act, 424_242).summary()
        self.assertEqual(first, second)

    def test_random_pilot_fails_and_only_with_known_reasons(self) -> None:
        results = []
        for seed in range(40):
            pilot = RandomPilot(seed=seed * 7919 + 900_000)
            results.append(run_episode(pilot.act, seed))
        self.assertTrue(all(not r.success for r in results))
        self.assertTrue(all(r.reason in ALL_OUTCOMES for r in results))

    def test_episode_recording_matches_result(self) -> None:
        result = run_episode(self.policy.act, 60_001, record=True)
        self.assertTrue(result.success)
        self.assertEqual(len(result.states), result.steps + 1)
        self.assertEqual(len(result.actions), result.steps)
        self.assertEqual(result.states[0].shape, (7,))
        self.assertTrue(all(a.shape == (3,) for a in result.actions))
        self.assertTrue(all(float(np.min(a)) >= 0.0 and float(np.max(a)) <= 1.0 for a in result.actions))
        self.assertEqual(len(result.mean_throttle), 3)
        self.assertEqual(result.summary()["reason"], "landed")
        json.dumps(result.summary())  # must be JSON serializable

    def test_empty_recording_has_no_trajectory(self) -> None:
        result = run_episode(self.policy.act, 60_002, record=False)
        self.assertEqual(result.states, [])
        self.assertEqual(result.actions, [])

    def test_metrics_are_internally_consistent(self) -> None:
        m = self.metrics
        self.assertEqual(m["model"]["parameters"], self.policy.parameter_count)
        self.assertEqual(m["model"]["architecture"], [7, 2])
        training = m["training"]
        self.assertIn("Augmented Random Search", training["method"])
        self.assertEqual(
            training["training_episodes"],
            training["iterations"] * 2 * training["directions"] * training["rollouts_per_direction"],
        )
        history = m["dev"]["history"]
        self.assertGreaterEqual(len(history), 2)
        self.assertEqual(history[0]["iteration"], 0)
        self.assertEqual(history[0]["dev_success_rate"], 0.0)
        self.assertEqual(history[-1]["dev_success_rate"], 1.0)
        self.assertEqual(m["dev"]["best_success_rate"], 1.0)
        self.assertEqual([h["iteration"] for h in history], sorted(h["iteration"] for h in history))
        test = m["test"]
        self.assertEqual(test["episodes"], 300)
        self.assertEqual(test["seed_start"], 50_000)
        self.assertEqual(test["seed_end"], 50_299)
        self.assertEqual(test["ai"]["successes"], 298)
        self.assertEqual(test["ai"]["success_rate"], 0.9933)
        self.assertEqual(test["expert"]["successes"], 300)
        self.assertEqual(test["random"]["successes"], 0)
        self.assertEqual(test["random"]["success_rate"], 0.0)
        reasons = test["ai"]["failure_reasons"]
        self.assertEqual(reasons, {"landed": 298, "timeout": 2})
        self.assertEqual(sum(reasons.values()), 300)
        self.assertEqual(sum(test["random"]["failure_reasons"].values()), 300)


class WebApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app.config.update(TESTING=True)
        cls.client = app.test_client()

    def test_index_page(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        text = response.get_data(as_text=True)
        self.assertIn("Teach an AI to", text)
        self.assertIn("/static/app.js", text)
        self.assertIn("no-store", response.headers.get("Cache-Control", ""))
        response.close()

    def test_static_assets(self) -> None:
        for path, needle in [
            ("/static/styles.css", "--mint"),
            ("/static/app.js", "runEpisode"),
            ("/static/favicon.svg", "<svg"),
        ]:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn(needle, response.get_data(as_text=True))
                response.close()

    def test_health(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"ok": True, "model": "policy.json"})

    def test_metrics_endpoint(self) -> None:
        response = self.client.get("/api/metrics")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["test"]["ai"]["successes"], 298)
        self.assertIn("Augmented Random Search", data["training"]["method"])
        self.assertEqual(data["world"]["dt"], 0.05)
        self.assertEqual(data["world"]["fuel_mass"], 320.0)
        self.assertEqual(data["world"]["pad_half_width"], 12.0)
        self.assertIn("no-store", response.headers.get("Cache-Control", ""))

    def test_each_pilot_returns_a_complete_episode(self) -> None:
        expected_success = {"ai": True, "expert": True, "random": False}
        for pilot, success in expected_success.items():
            with self.subTest(pilot=pilot):
                response = self.client.post("/api/episode", json={"pilot": pilot, "seed": 424_242})
                self.assertEqual(response.status_code, 200)
                self.assertIn("no-store", response.headers.get("Cache-Control", ""))
                data = response.get_json()
                self.assertEqual(data["pilot"], pilot)
                self.assertEqual(data["seed"], 424_242)
                self.assertTrue(data["pilot_label"])
                summary = data["summary"]
                self.assertEqual(summary["success"], success)
                self.assertIn(summary["reason"], ALL_OUTCOMES)
                self.assertEqual(len(data["actions"]), summary["steps"])
                self.assertEqual(len(data["states"]), summary["steps"] + 1)
                self.assertTrue(all(len(state) == 7 for state in data["states"]))
                self.assertTrue(all(len(action) == 3 for action in data["actions"]))
                self.assertTrue(all(0.0 <= value <= 1.0 for action in data["actions"] for value in action))
                self.assertEqual(data["world"]["dt"], DT)
                json.dumps(data)

    def test_episode_is_deterministic_for_same_seed(self) -> None:
        payload = {"pilot": "ai", "seed": 777}
        first = self.client.post("/api/episode", json=payload).get_json()
        second = self.client.post("/api/episode", json=payload).get_json()
        self.assertEqual(first, second)

    def test_different_seeds_change_the_flight(self) -> None:
        first = self.client.post("/api/episode", json={"pilot": "ai", "seed": 777}).get_json()
        second = self.client.post("/api/episode", json={"pilot": "ai", "seed": 778}).get_json()
        self.assertNotEqual(first["states"][0], second["states"][0])

    def test_random_pilot_summary_has_no_touchdown_score(self) -> None:
        data = self.client.post("/api/episode", json={"pilot": "random", "seed": 424_242}).get_json()
        self.assertEqual(data["summary"]["score"], 0.0)
        self.assertFalse(data["summary"]["success"])
        self.assertIn(data["summary"]["reason"], {"fell_over", "out_of_bounds"})

    def test_invalid_pilot_returns_400(self) -> None:
        response = self.client.post("/api/episode", json={"pilot": "cheat", "seed": 1})
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_invalid_seed_returns_400(self) -> None:
        for bad_seed in ["abc", None, [1], {"a": 1}]:
            with self.subTest(seed=bad_seed):
                response = self.client.post("/api/episode", json={"pilot": "ai", "seed": bad_seed})
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())

    def test_missing_body_uses_defaults(self) -> None:
        response = self.client.post("/api/episode")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["pilot"], "ai")
        self.assertEqual(data["seed"], 0)
        self.assertTrue(data["summary"]["success"])

    def test_large_seed_is_reduced_to_supported_range(self) -> None:
        data = self.client.post("/api/episode", json={"pilot": "ai", "seed": 1_000_000_007}).get_json()
        self.assertEqual(data["seed"], 7)
        self.assertTrue(data["summary"]["success"])

    def test_wrong_method_and_unknown_route(self) -> None:
        self.assertEqual(self.client.get("/api/episode").status_code, 405)
        self.assertEqual(self.client.get("/api/does-not-exist").status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
