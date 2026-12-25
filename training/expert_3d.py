"""Rule-based teacher pilot for the 3D rocket lander.

The teacher is a hand-written guidance rule. It commands a wanted lean that
damps horizontal position and speed, and a throttle that tracks a safe descent
speed. Near the pad it limits the lean so the rocket touches down upright.

The PPO trainer uses this teacher for a short demonstration warm start
(behavior cloning). After that, PPO improves the policy with its own reward.
The teacher is not used at test time or by the web server.
"""

from __future__ import annotations

import math

import numpy as np

from simulation.mujoco_lander import (
    DRY_MASS,
    GRAVITY,
    MAX_THRUST,
    THROTTLE_ACTION_GAIN,
)

HOVER_THROTTLE = DRY_MASS * GRAVITY / MAX_THRUST


class RulePilot3D:
    """Hand-written guidance controller used as a demonstration teacher."""

    def __init__(
        self,
        kx: float = 0.20,
        kv: float = 0.60,
        low_altitude: float = 3.0,
        low_lean_cap: float = 0.05,
        vertical_gain: float = 2.2,
        descent_slope: float = 0.10,
    ) -> None:
        self.kx = kx
        self.kv = kv
        self.low_altitude = low_altitude
        self.low_lean_cap = low_lean_cap
        self.vertical_gain = vertical_gain
        self.descent_slope = descent_slope

    def act(self, obs: np.ndarray) -> np.ndarray:
        x, y, h, vx, vy, vz, bzx, bzy, _wx, _wy, _wz, _fuel = obs
        x, y, h = x * 8.0, y * 8.0, h * 20.0
        vx, vy, vz = vx * 5.0, vy * 5.0, vz * 5.0
        bzz = math.sqrt(max(0.25, 1.0 - bzx * bzx - bzy * bzy))

        ax = float(np.clip(-self.kx * x - self.kv * vx, -0.9, 0.9))
        ay = float(np.clip(-self.kx * y - self.kv * vy, -0.9, 0.9))
        raw_x = float(np.clip(math.atan2(ax, GRAVITY) / 0.35, -1.0, 1.0))
        raw_y = float(np.clip(math.atan2(ay, GRAVITY) / 0.35, -1.0, 1.0))

        # Limit the lean command near the pad so the rocket lands upright.
        cap = self.low_lean_cap + (1.0 - self.low_lean_cap) * min(
            1.0, max(h, 0.0) / self.low_altitude
        )
        mag = math.hypot(raw_x, raw_y)
        if mag > cap:
            raw_x *= cap / mag
            raw_y *= cap / mag

        target_vz = -min(2.2, 0.55 + self.descent_slope * max(h, 0.0))
        a_up = GRAVITY + self.vertical_gain * (target_vz - vz)
        a_up = max(0.2, min(13.0, a_up))
        throttle = (DRY_MASS * a_up / MAX_THRUST) / bzz
        raw_thr = (throttle - HOVER_THROTTLE) / THROTTLE_ACTION_GAIN
        return np.array([raw_thr, raw_x, raw_y], dtype=np.float64)
