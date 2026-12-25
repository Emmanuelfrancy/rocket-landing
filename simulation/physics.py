"""2D rocket landing simulator with three engines.

The model is a rigid rocket in a vacuum above a flat landing pad.
Coordinate system: x points right, y points up. The angle is measured
clockwise from vertical (positive = leaning right).

Engines:
    centre: thrust along the rocket axis, no torque
    left:   thrust along the rocket axis, rotates the rocket clockwise
    right:  thrust along the rocket axis, rotates the rocket anticlockwise
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Protocol

import numpy as np


# ---------------------------------------------------------------------------
# Physical constants (lunar-class, scaled to a small uncrewed lander)
# ---------------------------------------------------------------------------
GRAVITY = 1.62              # m/s^2, lunar surface gravity
DRY_MASS = 900.0            # kg, rocket without fuel
FUEL_MASS = 320.0           # kg, full load
MAX_THRUST = 4200.0         # N per engine at full throttle
FUEL_RATE = 2.1             # kg/s per engine at full throttle
ENGINE_ARM = 1.5            # m, sideways offset of each side engine from centre
ROCKET_LENGTH = 8.0         # m, used for the moment of inertia
DT = 0.05                   # s, control step (20 Hz)
MAX_STEPS = 1200            # 60 s episode limit

PAD_HALF_WIDTH = 12.0       # m, physical pad half width
LANDING_PAD_LIMIT = 10.5    # m, centre must be inside this to land on the pad

SAFE_VY = 2.5               # m/s, maximum safe touchdown vertical speed
SAFE_VX = 1.0               # m/s, maximum safe touchdown horizontal speed
SAFE_ANGLE = 0.10           # rad, about 5.7 degrees
MAX_TILT = 1.2              # rad, beyond this the rocket has fallen over
X_BOUND = 60.0              # m
Y_BOUND = 260.0             # m

# Initial conditions. Training, evaluation and the demo all use this range.
INIT_X = 32.0
INIT_Y_MIN = 130.0
INIT_Y_MAX = 185.0
INIT_VX = 3.5
INIT_VY_MIN = -7.0
INIT_VY_MAX = -1.0
INIT_ANGLE = 0.15
INIT_OMEGA = 0.04

# Fixed scales used to put observations in roughly [-1, 1] for the network.
OBS_SCALE = np.array([40.0, 200.0, 10.0, 10.0, 0.6, 0.6, FUEL_MASS], dtype=np.float64)
STATE_NAMES = ["x", "y", "vx", "vy", "angle", "omega", "fuel"]


class Policy(Protocol):
    def act(self, state: np.ndarray) -> np.ndarray:
        ...


def normalize_state(state: np.ndarray) -> np.ndarray:
    """Scale raw physics state for the neural network."""
    return np.asarray(state, dtype=np.float64) / OBS_SCALE


def inertia(mass: float) -> float:
    """Moment of inertia of a uniform rod, kg m^2."""
    return mass * ROCKET_LENGTH**2 / 12.0


@dataclass
class StepInfo:
    done: bool = False
    success: bool = False
    reason: str = ""
    time: float = 0.0


@dataclass
class EpisodeResult:
    seed: int
    success: bool
    reason: str
    steps: int
    duration: float
    fuel_used: float
    touchdown_vy: float | None
    touchdown_vx: float | None
    touchdown_angle: float | None
    touchdown_x: float | None
    score: float
    mean_throttle: list[float]
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)

    def summary(self) -> dict:
        """JSON-friendly result without the trajectory."""
        return {
            "seed": self.seed,
            "success": self.success,
            "reason": self.reason,
            "steps": self.steps,
            "duration": round(self.duration, 2),
            "fuel_used": round(self.fuel_used, 2),
            "fuel_percent": round(100.0 * self.fuel_used / FUEL_MASS, 1),
            "touchdown_vy": None if self.touchdown_vy is None else round(self.touchdown_vy, 2),
            "touchdown_vx": None if self.touchdown_vx is None else round(self.touchdown_vx, 2),
            "touchdown_angle_deg": None if self.touchdown_angle is None else round(math.degrees(self.touchdown_angle), 2),
            "touchdown_x": None if self.touchdown_x is None else round(self.touchdown_x, 2),
            "score": self.score,
            "mean_throttle": [round(float(v), 3) for v in self.mean_throttle],
        }


class RocketEnv:
    """Small, dependency-free rocket landing environment."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(7, dtype=np.float64)
        self.steps = 0
        self.initial_fuel = FUEL_MASS
        self.info = StepInfo()

    # -- episode control ----------------------------------------------------
    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed(seed)
        rng = self.rng
        fuel = float(rng.uniform(0.82, 1.0) * FUEL_MASS)
        self.initial_fuel = fuel
        self.state = np.array(
            [
                rng.uniform(-INIT_X, INIT_X),
                rng.uniform(INIT_Y_MIN, INIT_Y_MAX),
                rng.uniform(-INIT_VX, INIT_VX),
                rng.uniform(INIT_VY_MIN, INIT_VY_MAX),
                rng.uniform(-INIT_ANGLE, INIT_ANGLE),
                rng.uniform(-INIT_OMEGA, INIT_OMEGA),
                fuel,
            ],
            dtype=np.float64,
        )
        self.steps = 0
        self.info = StepInfo()
        return self.state.copy()

    def _finish(self, success: bool, reason: str) -> StepInfo:
        self.info = StepInfo(
            done=True,
            success=success,
            reason=reason,
            time=self.steps * DT,
        )
        return self.info

    # -- physics ------------------------------------------------------------
    def step(self, action: np.ndarray | list[float]) -> tuple[np.ndarray, StepInfo]:
        """Advance the simulation by DT seconds.

        action = [centre, left, right] throttle, each in [0, 1].
        """
        if self.info.done:
            raise RuntimeError("Episode is over. Call reset() first.")

        x, y, vx, vy, angle, omega, fuel = self.state
        u = np.clip(np.asarray(action, dtype=np.float64), 0.0, 1.0)
        if fuel <= 0.0:
            u = np.zeros(3)

        mass = DRY_MASS + fuel
        thrust = MAX_THRUST * float(u.sum())

        # Translational dynamics: thrust along the rocket axis minus gravity.
        ax = thrust * math.sin(angle) / mass
        ay = thrust * math.cos(angle) / mass - GRAVITY

        # Rotational dynamics: the left engine pushes the nose right
        # (positive angle), the right engine pushes it left.
        torque = ENGINE_ARM * MAX_THRUST * float(u[1] - u[2])
        alpha = torque / inertia(mass)

        # Semi-implicit Euler integration.
        vx += ax * DT
        vy += ay * DT
        omega += alpha * DT
        x += vx * DT
        y += vy * DT
        angle += omega * DT
        fuel = max(0.0, fuel - FUEL_RATE * float(u.sum()) * DT)
        self.steps += 1
        self.state = np.array([x, y, vx, vy, angle, omega, fuel], dtype=np.float64)

        # -- termination checks -------------------------------------------
        if y <= 0.0:
            self.state[1] = 0.0
            touchdown_ok = (
                abs(x) <= LANDING_PAD_LIMIT
                and abs(vy) <= SAFE_VY
                and abs(vx) <= SAFE_VX
                and abs(angle) <= SAFE_ANGLE
            )
            if touchdown_ok:
                self._finish(True, "landed")
            elif abs(x) > LANDING_PAD_LIMIT:
                self._finish(False, "missed_pad")
            elif abs(vy) > SAFE_VY:
                self._finish(False, "too_fast")
            elif abs(vx) > SAFE_VX:
                self._finish(False, "sideways_speed")
            else:
                self._finish(False, "too_tilted")
        elif abs(x) > X_BOUND or y > Y_BOUND:
            self._finish(False, "out_of_bounds")
        elif abs(angle) > MAX_TILT:
            self._finish(False, "fell_over")
        elif self.steps >= MAX_STEPS:
            self._finish(False, "timeout")
        elif fuel <= 0.0 and y > 0.0:
            # No fuel left: the rocket can no longer stop. Let it fall.
            pass

        return self.state.copy(), self.info


def run_episode(
    policy: Callable[[np.ndarray], np.ndarray],
    seed: int,
    record: bool = False,
    env: RocketEnv | None = None,
) -> EpisodeResult:
    """Run one full landing attempt with a policy callable."""
    env = env or RocketEnv()
    state = env.reset(seed)
    initial_fuel = env.initial_fuel
    states = [state.copy()] if record else []
    actions: list[np.ndarray] = []
    throttle_sum = np.zeros(3, dtype=np.float64)

    info = StepInfo()
    while not info.done:
        action = np.clip(np.asarray(policy(state.copy()), dtype=np.float64), 0.0, 1.0)
        if record:
            actions.append(action.copy())
        throttle_sum += action
        state, info = env.step(action)
        if record:
            states.append(state.copy())

    mean_throttle = throttle_sum / max(env.steps, 1)
    success = info.success
    touchdown_vy = touchdown_vx = touchdown_angle = touchdown_x = None
    if state[1] <= 0.0 or info.reason in {"landed", "missed_pad", "too_fast", "sideways_speed", "too_tilted"}:
        touchdown_vy = float(state[3])
        touchdown_vx = float(state[2])
        touchdown_angle = float(state[4])
        touchdown_x = float(state[0])

    fuel_used = float(initial_fuel - max(state[6], 0.0))
    score = 0.0
    if success:
        score = 100.0
        score -= 10.0 * abs(touchdown_vy or 0.0) / SAFE_VY
        score -= 8.0 * abs(touchdown_vx or 0.0) / SAFE_VX
        score -= 10.0 * abs(touchdown_angle or 0.0) / SAFE_ANGLE
        score -= 3.0 * fuel_used / FUEL_MASS
        score = round(max(0.0, score), 1)

    return EpisodeResult(
        seed=seed,
        success=success,
        reason=info.reason,
        steps=env.steps,
        duration=env.steps * DT,
        fuel_used=fuel_used,
        touchdown_vy=touchdown_vy,
        touchdown_vx=touchdown_vx,
        touchdown_angle=touchdown_angle,
        touchdown_x=touchdown_x,
        score=score,
        mean_throttle=[float(v) for v in mean_throttle],
        states=states,
        actions=actions,
    )
