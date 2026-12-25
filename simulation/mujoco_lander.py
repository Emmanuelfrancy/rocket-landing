"""3D rocket lander built on the MuJoCo physics engine.

The rocket is a free rigid body with one main engine and side jets. A policy
commands a main throttle and a wanted lean in x and y. A fast motor mixer uses
the side jets to turn the rocket toward the wanted lean.

Run a quick random smoke test:
    python -m simulation.mujoco_lander
"""

from __future__ import annotations

import math

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


# Physics and task constants.
SIM_DT = 0.01
FRAME_SKIP = 2
DT = SIM_DT * FRAME_SKIP
MAX_STEPS = 900
GRAVITY = 1.62
DRY_MASS = 900.0
MAX_THRUST = 12600.0
MAX_TORQUE = 1500.0
ROCKET_RADIUS = 0.4
HALF_HEIGHT = 1.5
PAD_RADIUS = 3.5
SAFE_VZ = 1.5
SAFE_VH = 0.8
SAFE_TILT = 0.12
HOVER_THROTTLE = DRY_MASS * GRAVITY / MAX_THRUST
THROTTLE_ACTION_GAIN = 0.30
TILT_CMD_MAX = 0.35
ATT_KP = 4000.0
ATT_KD = 3000.0
YAW_KD = 300.0
FUEL_BURN = 0.0007
START_XY = 7.0
START_H_LOW = 16.0
START_H_HIGH = 24.0
X_BOUND = 25.0
Z_BOUND = 40.0

# Reward shaping, scaled down for PPO stability.
PHI_SCALE = 300.0
ALIVE_BONUS = 0.1
SUCCESS_BONUS = 500.0
CRASH_PENALTY = -400.0
TIMEOUT_PENALTY = -450.0
TOUCHDOWN_SHAPING = 300.0
PROXIMITY_SCALE = 5.0
PAD_APPROACH_PENALTY = 0.03
W_FUEL = 0.05
REWARD_SCALE = 0.01

OBS_SIZE = 12
STATE_SIZE = 11
ACTION_SIZE = 3
ENGINE_COUNT = 5

XML = """
<mujoco model="tri_thrust_3d">
  <option timestep="0.01" gravity="0 0 -1.62" integrator="Euler"/>
  <worldbody>
    <geom name="floor" type="plane" size="45 45 0.1" rgba="0.07 0.1 0.16 1"
          friction="0.8 0.02 0.01"/>
    <geom name="pad" type="cylinder" size="3.5 0.03" pos="0 0 0.03"
          rgba="0.25 0.9 0.7 1" contype="0" conaffinity="0"/>
    <body name="rocket" pos="0 0 20">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="900" diaginertia="720 720 72"/>
      <geom name="hull" type="cylinder" size="0.4 1.5" rgba="0.9 0.95 1 1"
            friction="0.8 0.02 0.01"/>
      <geom name="nose" type="cylinder" size="0.06 0.55" pos="0 0 1.62"
            rgba="1 0.55 0.3 1" contype="0" conaffinity="0"/>
      <site name="main_site" pos="0 0 -1.5" size="0.08" rgba="1 0.5 0.2 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return [w, x, y, z] for a world rotation Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return np.array(
        [
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
        ],
        dtype=np.float64,
    )


def _body_potential(
    x: float,
    y: float,
    h: float,
    vx: float,
    vy: float,
    vz: float,
    tilt: float,
    spin: float,
) -> float:
    d = (
        (x / 6.0) ** 2
        + (y / 6.0) ** 2
        + (h / 12.0) ** 2
        + (vx / 3.0) ** 2
        + (vy / 3.0) ** 2
        + (vz / 4.0) ** 2
        + (tilt / 0.25) ** 2
        + (spin / 0.6) ** 2
    )
    return 1.0 / (1.0 + d)


def _score(
    distance: float,
    vz: float,
    vh: float,
    tilt: float,
) -> float:
    value = 100.0 - 18.0 * abs(vz) - 25.0 * vh - 60.0 * tilt - 3.0 * distance
    return round(max(0.0, value), 2)


class RocketLander3D(gym.Env):
    """Gymnasium environment for the 3D MuJoCo rocket lander."""

    metadata = {"render_modes": [], "render_fps": int(1.0 / DT)}

    def __init__(self) -> None:
        super().__init__()
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rocket")
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACTION_SIZE,), dtype=np.float32)

        self._rng = np.random.default_rng(0)
        self.difficulty = 1.0
        self.step_count = 0
        self.fuel = 1.0
        self.prev_phi = 0.0
        self.last_engines = np.zeros(ENGINE_COUNT, dtype=np.float64)
        self.last_action = np.zeros(3, dtype=np.float64)
        self.last_touchdown: dict = {}
        self._done = False
        self._reason = "timeout"

    # ------------------------------------------------------------------ helpers
    def _rotation(self) -> np.ndarray:
        return self.data.xmat[self.body_id].reshape(3, 3).copy()

    def _body_z(self) -> np.ndarray:
        return self.data.xmat[self.body_id].reshape(3, 3)[:, 2].copy()

    def _angular_velocity_world(self, R: np.ndarray | None = None) -> np.ndarray:
        if R is None:
            R = self._rotation()
        return R @ self.data.qvel[3:6]

    def _observation(self) -> np.ndarray:
        x, y, z = self.data.qpos[0:3]
        vx, vy, vz = self.data.qvel[0:3]
        omega = self.data.qvel[3:6]
        R = self._rotation()
        bz = R[:, 2]
        h = z - HALF_HEIGHT
        return np.array(
            [
                x / 8.0,
                y / 8.0,
                h / 20.0,
                vx / 5.0,
                vy / 5.0,
                vz / 5.0,
                bz[0],
                bz[1],
                omega[0] / 2.0,
                omega[1] / 2.0,
                omega[2] / 2.0,
                self.fuel,
            ],
            dtype=np.float32,
        )

    def _potential(self, x: float, y: float, h: float, vx: float, vy: float, vz: float, tilt: float) -> float:
        spin = float(np.linalg.norm(self.data.qvel[3:6]))
        return _body_potential(x, y, max(h, 0.0), vx, vy, vz, tilt, spin)

    def playback_state(self) -> list[float]:
        x, y, z = self.data.qpos[0:3]
        q = self.data.qpos[3:7]
        vx, vy, vz = self.data.qvel[0:3]
        return [
            round(float(x), 5),
            round(float(y), 5),
            round(float(z), 5),
            round(float(q[0]), 6),
            round(float(q[1]), 6),
            round(float(q[2]), 6),
            round(float(q[3]), 6),
            round(float(vx), 4),
            round(float(vy), 4),
            round(float(vz), 4),
            round(float(self.fuel), 4),
        ]

    def set_difficulty(self, level: float) -> None:
        """Set start difficulty: 0.25 is an easy drop, 1.0 is the full range."""
        self.difficulty = float(max(0.15, min(1.0, level)))

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        mujoco.mj_resetData(self.model, self.data)
        level = self.difficulty

        x = float(self._rng.uniform(-START_XY * level, START_XY * level))
        y = float(self._rng.uniform(-START_XY * level, START_XY * level))
        h_low = 8.0 + 8.0 * level
        h_high = 11.0 + 13.0 * level
        h = float(self._rng.uniform(h_low, h_high))
        vx = float(self._rng.uniform(-1.5 * level, 1.5 * level))
        vy = float(self._rng.uniform(-1.5 * level, 1.5 * level))
        vz = float(self._rng.uniform(-1.0 - 2.0 * level, -1.2 + 0.7 * level))
        roll = float(self._rng.uniform(-0.07 * level, 0.07 * level))
        pitch = float(self._rng.uniform(-0.07 * level, 0.07 * level))
        yaw = float(self._rng.uniform(-math.pi, math.pi))
        omega = self._rng.uniform(-0.05 * level, 0.05 * level, size=3)
        self.fuel = float(self._rng.uniform(0.88, 1.0))

        self.data.qpos[0:3] = [x, y, h + HALF_HEIGHT]
        self.data.qpos[3:7] = _quat_from_euler(roll, pitch, yaw)
        self.data.qvel[0:6] = [vx, vy, vz, omega[0], omega[1], omega[2]]
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.last_engines = np.zeros(ENGINE_COUNT, dtype=np.float64)
        self.last_action = np.zeros(3, dtype=np.float64)
        self.last_touchdown = {}
        self._done = False
        self._reason = "timeout"
        bz = self._body_z()
        tilt = math.acos(max(-1.0, min(1.0, float(bz[2]))))
        self.prev_phi = self._potential(x, y, h, vx, vy, vz, tilt)
        return self._observation(), {}

    def step(self, action):
        if self._done:
            raise RuntimeError("step called after episode end")
        raw = np.asarray(action, dtype=np.float64).reshape(3)
        raw = np.clip(raw, -1.0, 1.0)
        self.last_action = raw.copy()

        base = min(1.0, max(0.0, HOVER_THROTTLE + THROTTLE_ACTION_GAIN * raw[0]))
        want_x = TILT_CMD_MAX * raw[1]
        want_y = TILT_CMD_MAX * raw[2]
        desired_up = np.array([math.tan(want_x), math.tan(want_y), 1.0], dtype=np.float64)
        desired_up /= np.linalg.norm(desired_up)

        R = self._rotation()
        bz = R[:, 2]
        omega_body = self.data.qvel[3:6].copy()
        omega_world = R @ omega_body

        # PD attitude loop: fire side jets to turn body +z toward desired_up.
        err = np.cross(bz, desired_up)
        torque = ATT_KP * err - ATT_KD * omega_world
        torque[2] -= YAW_KD * omega_world[2]
        t_norm = float(np.linalg.norm(torque))
        if t_norm > MAX_TORQUE:
            torque *= MAX_TORQUE / t_norm

        main = base if self.fuel > 0.0 else 0.0
        if self.fuel <= 0.0:
            torque[:] = 0.0
        main_force = MAX_THRUST * main

        self.data.xfrc_applied[self.body_id, 0:3] = main_force * bz
        self.data.xfrc_applied[self.body_id, 3:6] = torque

        torque_body = R.T @ torque
        left = float(np.clip(torque_body[1] / MAX_TORQUE, 0.0, 1.0))
        right = float(np.clip(-torque_body[1] / MAX_TORQUE, 0.0, 1.0))
        front = float(np.clip(torque_body[0] / MAX_TORQUE, 0.0, 1.0))
        back = float(np.clip(-torque_body[0] / MAX_TORQUE, 0.0, 1.0))
        side_sum = left + right + front + back
        self.last_engines = np.array([main, left, right, front, back], dtype=np.float64)

        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        self.fuel = max(0.0, self.fuel - FUEL_BURN * (main + 0.2 * side_sum))

        x, y, z = [float(v) for v in self.data.qpos[0:3]]
        vx, vy, vz = [float(v) for v in self.data.qvel[0:3]]
        h = z - HALF_HEIGHT
        R = self._rotation()
        bz = R[:, 2]
        tilt = math.acos(max(-1.0, min(1.0, float(bz[2]))))
        vh = math.hypot(vx, vy)
        r_pad = math.hypot(x, y)
        contact = self.data.ncon > 0
        touching = contact or (h <= 0.02)

        phi_now = self._potential(x, y, h, vx, vy, vz, tilt)
        reward_raw = (
            ALIVE_BONUS
            + PHI_SCALE * (phi_now - self.prev_phi)
            - W_FUEL * main
            - PAD_APPROACH_PENALTY * r_pad
        )
        self.prev_phi = phi_now

        terminated = False
        truncated = False
        info = {
            "reason": "timeout",
            "success": False,
            "touchdown_vz": 0.0,
            "touchdown_vh": 0.0,
            "touchdown_tilt": 0.0,
            "touchdown_distance": 0.0,
            "fuel": self.fuel,
        }

        if touching:
            if r_pad > PAD_RADIUS:
                reason = "missed_pad"
            elif abs(vz) > SAFE_VZ:
                reason = "too_fast"
            elif vh > SAFE_VH:
                reason = "sideways_speed"
            elif tilt > SAFE_TILT:
                reason = "too_tilted"
            else:
                reason = "landed"
            success = reason == "landed"
            # Grade the touchdown reward so a soft landing near the pad is
            # clearly better than a hard or far-away crash. This gives PPO a
            # learning signal for lateral guidance before it lands on the pad.
            softness = math.exp(
                -max(0.0, abs(vz) - SAFE_VZ) / 1.0
                - max(0.0, vh - SAFE_VH) / 0.5
                - max(0.0, tilt - SAFE_TILT) / 0.1
            )
            proximity = math.exp(-((r_pad / PROXIMITY_SCALE) ** 2))
            self.last_touchdown = {
                "vz": vz,
                "vh": vh,
                "tilt": tilt,
                "distance": r_pad,
                "x": x,
                "y": y,
                "score": _score(r_pad, vz, vh, tilt) if success else 0.0,
            }
            info.update(
                {
                    "reason": reason,
                    "success": success,
                    "touchdown_vz": vz,
                    "touchdown_vh": vh,
                    "touchdown_tilt": tilt,
                    "touchdown_distance": r_pad,
                }
            )
            reward_raw += (SUCCESS_BONUS if success else CRASH_PENALTY) + TOUCHDOWN_SHAPING * softness * proximity
            terminated = True
            self._done = True
            self._reason = reason
        elif abs(x) > X_BOUND or abs(y) > X_BOUND or z > Z_BOUND or tilt > 1.2:
            reason = "fell_over" if tilt > 1.2 else "out_of_bounds"
            info["reason"] = reason
            reward_raw += CRASH_PENALTY
            terminated = True
            self._done = True
            self._reason = reason
        elif self.step_count >= MAX_STEPS:
            info["reason"] = "timeout"
            reward_raw += TIMEOUT_PENALTY
            truncated = True
            self._done = True
            self._reason = "timeout"

        return (
            self._observation(),
            float(reward_raw * REWARD_SCALE),
            terminated,
            truncated,
            info,
        )


def _summary_from_env(env: RocketLander3D, reason: str, success: bool, steps: int) -> dict:
    td = env.last_touchdown
    if success and td:
        return {
            "success": True,
            "reason": reason,
            "steps": steps,
            "duration": round(steps * DT, 2),
            "fuel_used": round(max(0.0, 1.0 - env.fuel), 4),
            "score": float(td["score"]),
            "touchdown_vz": round(float(td["vz"]), 2),
            "touchdown_vh": round(float(td["vh"]), 2),
            "touchdown_angle_deg": round(math.degrees(float(td["tilt"])), 2),
            "touchdown_distance": round(float(td["distance"]), 2),
        }
    info = {
        "success": False,
        "reason": reason,
        "steps": steps,
        "duration": round(steps * DT, 2),
        "fuel_used": round(max(0.0, 1.0 - env.fuel), 4),
        "score": 0.0,
        "touchdown_vz": round(float(td.get("vz", 0.0)), 2),
        "touchdown_vh": round(float(td.get("vh", 0.0)), 2),
        "touchdown_angle_deg": round(math.degrees(float(td.get("tilt", 0.0))), 2),
        "touchdown_distance": round(float(td.get("distance", 0.0)), 2),
    }
    return info


def run_episode_3d(policy_fn, seed: int, record: bool = False, difficulty: float = 1.0) -> dict:
    """Run one 3D drop with a policy that maps an observation to 3 actions."""
    env = RocketLander3D()
    env.set_difficulty(difficulty)
    obs, _ = env.reset(seed=seed)
    states = [env.playback_state()] if record else []
    actions = []
    done = False
    info = {"reason": "timeout", "success": False}
    steps = 0
    total_return = 0.0
    while not done:
        action = policy_fn(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_return += float(reward)
        steps += 1
        if record:
            states.append(env.playback_state())
            actions.append([round(float(v), 4) for v in env.last_engines])
        done = terminated or truncated
    summary = _summary_from_env(env, str(info.get("reason", "timeout")), bool(info.get("success", False)), steps)
    return {
        "summary": summary,
        "states": states,
        "actions": actions,
        "return": round(total_return, 4),
    }


def random_policy(obs: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(0)
    return rng.uniform(-1.0, 1.0, size=ACTION_SIZE)


if __name__ == "__main__":
    import time

    env = RocketLander3D()
    rng = np.random.default_rng(0)
    t0 = time.time()
    reasons: dict[str, int] = {}
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            obs, reward, term, trunc, info = env.step(rng.uniform(-1, 1, 3))
            done = term or trunc
        reasons[info["reason"]] = reasons.get(info["reason"], 0) + 1
    print("10 random drops in", round(time.time() - t0, 2), "s;", reasons)
