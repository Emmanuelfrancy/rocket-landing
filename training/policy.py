"""Neural-network pilot and its JSON export format.

The network is trained by trial and error with Augmented Random Search. It
outputs two numbers: a base throttle and a wanted lean angle. A small PD motor
mixer turns the lean command into left/right engine thrust, so the pilot can
stabilise its tilt. Inference needs only NumPy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from simulation.physics import (
    DRY_MASS,
    ENGINE_ARM,
    MAX_THRUST,
    ROCKET_LENGTH,
    normalize_state,
)


DEFAULT_MIXER = {"att_kp": 5.0, "att_kd": 3.6, "tilt_cmd_max": 0.5}


class MLPPolicy:
    """Fully connected network (tanh hidden layers) + optional motor mixer."""

    def __init__(
        self,
        layers: list[dict],
        metadata: dict | None = None,
        mixer: dict | None = None,
        fmt: str = "trithrust-rl-v1",
    ) -> None:
        self.layers = [
            {
                "W": np.asarray(layer["W"], dtype=np.float64),
                "b": np.asarray(layer["b"], dtype=np.float64),
            }
            for layer in layers
        ]
        self.metadata = metadata or {}
        self.mixer = dict(DEFAULT_MIXER) if mixer is None else dict(mixer)
        self.format = fmt

    @classmethod
    def load(cls, path: str | Path) -> "MLPPolicy":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            data["layers"],
            data.get("metadata", {}),
            data.get("mixer"),
            data.get("format", "trithrust-rl-v1"),
        )

    @classmethod
    def from_theta(
        cls,
        theta: np.ndarray,
        hidden: int = 0,
        metadata: dict | None = None,
        mixer: dict | None = None,
    ) -> "MLPPolicy":
        """Build the policy from a flat ARS parameter vector."""
        flat = np.asarray(theta, dtype=np.float64).ravel()
        layers: list[dict] = []
        if hidden == 0:
            W = flat[: 7 * 2].reshape(7, 2)
            b = flat[7 * 2 : 7 * 2 + 2]
            layers.append({"W": W, "b": b})
        else:
            n = 7 * hidden
            W1 = flat[:n].reshape(7, hidden)
            o = n
            b1 = flat[o : o + hidden]
            o += hidden
            W2 = flat[o : o + hidden * 2].reshape(hidden, 2)
            o += hidden * 2
            b2 = flat[o : o + 2]
            layers.extend(
                [
                    {"W": W1, "b": b1},
                    {"W": W2, "b": b2},
                ]
            )
        return cls(layers, metadata or {}, mixer if mixer is not None else DEFAULT_MIXER)

    def to_dict(self) -> dict:
        return {
            "format": self.format,
            "layers": [
                {"W": layer["W"].round(8).tolist(), "b": layer["b"].round(8).tolist()}
                for layer in self.layers
            ],
            "mixer": self.mixer,
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @property
    def parameter_count(self) -> int:
        return int(sum(layer["W"].size + layer["b"].size for layer in self.layers))

    def raw_output(self, normalized_state: np.ndarray) -> np.ndarray:
        """Return the two network outputs before the action mapping."""
        h = np.asarray(normalized_state, dtype=np.float64)
        for i, layer in enumerate(self.layers):
            h = h @ layer["W"] + layer["b"]
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        return h

    def act(self, state: np.ndarray) -> np.ndarray:
        """Return [centre, left, right] throttles for a raw physics state."""
        raw = np.asarray(state, dtype=np.float64)
        z = self.raw_output(normalize_state(raw))

        # Output 0: common base throttle for all three engines.
        base = 1.0 / (1.0 + np.exp(-np.clip(z[0], -30.0, 30.0)))

        # Output 1: wanted lean angle. The motor mixer fires the side engines
        # that turn the rocket toward it and damps the spin.
        angle = float(raw[4])
        omega = float(raw[5])
        fuel = max(float(raw[6]), 0.0)
        want_angle = self.mixer["tilt_cmd_max"] * np.tanh(z[1])
        alpha_want = self.mixer["att_kp"] * (want_angle - angle) - self.mixer["att_kd"] * omega
        mass = DRY_MASS + fuel
        unit_inertia = mass * ROCKET_LENGTH**2 / 12.0
        diff_want = unit_inertia * alpha_want / (ENGINE_ARM * MAX_THRUST)
        max_diff = 2.0 * min(base, 1.0 - base)
        diff = float(np.clip(diff_want, -max_diff, max_diff))
        return np.array([base, base + diff / 2.0, base - diff / 2.0], dtype=np.float64)
