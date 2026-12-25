"""Classical guidance controller used as the teacher.

It is not learned. It turns the physics state into three throttle commands
with a small set of feedback rules. The neural network learns to copy it.
"""

from __future__ import annotations

import math

import numpy as np

from simulation.physics import (
    DRY_MASS,
    ENGINE_ARM,
    GRAVITY,
    MAX_THRUST,
    ROCKET_LENGTH,
    inertia,
)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def expert_action(state: np.ndarray) -> np.ndarray:
    """Return [centre, left, right] throttles for a physics state."""
    x, y, vx, vy, angle, omega, fuel = [float(v) for v in state]
    mass = DRY_MASS + max(fuel, 0.0)

    # 1. Vertical plan: sink slowly, with a speed that falls near the ground.
    vy_des = -_clip(0.58 * math.sqrt(max(y, 0.0)) + 0.65, 0.65, 9.0)
    ay_des = _clip((vy_des - vy) / 1.6, -2.2, 2.6)

    # 2. Horizontal plan: drift back over the pad and stop above it.
    vx_des = _clip(-x / 6.0, -6.0, 6.0)
    ax_des = _clip((vx_des - vx) / 2.0, -2.5, 2.5)

    # 3. Thrust vector and the tilt that produces the wanted sideways push.
    vertical_accel = GRAVITY + ay_des
    angle_des = _clip(math.atan2(ax_des, max(vertical_accel, 0.5)), -0.38, 0.38)

    # 4. Attitude loop: a PD controller on tilt and spin.
    alpha_des = _clip(5.0 * (angle_des - angle) - 3.6 * omega, -1.6, 1.6)

    # 5. Total thrust and side-engine difference.
    thrust_needed = mass * vertical_accel / max(math.cos(angle), 0.55)
    u_total = _clip(thrust_needed / MAX_THRUST, 0.0, 3.0)
    diff = inertia(mass) * alpha_des / (ENGINE_ARM * MAX_THRUST)
    # A side-engine pulse also adds lift. Keep it in proportion to the
    # requested total thrust so the attitude loop cannot make the rocket climb.
    diff = _clip(diff, -0.8 * u_total, 0.8 * u_total)
    diff = _clip(diff, -1.0, 1.0)

    # 6. Share thrust across the three engines. The centre engine carries the
    # main load; the side engines add lift and make the torque difference.
    side_base = _clip(u_total / 3.0, abs(diff) / 2.0, 1.0 - abs(diff) / 2.0)
    u_left = _clip(side_base + diff / 2.0, 0.0, 1.0)
    u_right = _clip(side_base - diff / 2.0, 0.0, 1.0)
    u_centre = _clip(u_total - u_left - u_right, 0.0, 1.0)
    return np.array([u_centre, u_left, u_right], dtype=np.float64)


class ExpertPilot:
    name = "Expert controller (teacher)"

    def act(self, state: np.ndarray) -> np.ndarray:
        return expert_action(state)


class RandomPilot:
    """Untrained baseline: random throttles, held briefly to look like pulses."""

    name = "Random pilot (untrained)"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.action = np.zeros(3)
        self.hold = 0

    def act(self, state: np.ndarray) -> np.ndarray:
        if self.hold <= 0:
            self.action = self.rng.uniform(0.0, 1.0, size=3)
            self.hold = int(self.rng.integers(2, 6))
        self.hold -= 1
        return self.action
