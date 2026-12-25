"""NumPy-only export of the PPO actor for the 3D rocket lander.

The PPO network is trained with PyTorch through Stable-Baselines3. The actor
mean network is exported to JSON so the Flask server can run episodes without
loading PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class PPO3DPolicy:
    """Actor mean network with tanh hidden layers and clipped actions."""

    def __init__(self, layers: list[dict], metadata: dict | None = None) -> None:
        self.layers = [
            {
                "W": np.asarray(layer["W"], dtype=np.float64),
                "b": np.asarray(layer["b"], dtype=np.float64),
            }
            for layer in layers
        ]
        self.metadata = metadata or {}

    @classmethod
    def load(cls, path: str | Path) -> "PPO3DPolicy":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["layers"], data.get("metadata", {}))

    @classmethod
    def from_sb3(cls, model, metadata: dict | None = None) -> "PPO3DPolicy":
        import torch.nn as nn

        layers: list[dict] = []
        policy_net = model.policy.mlp_extractor.policy_net
        for module in policy_net:
            if isinstance(module, nn.Linear):
                layers.append(
                    {
                        "W": module.weight.detach().cpu().numpy().T.astype(float),
                        "b": module.bias.detach().cpu().numpy().astype(float),
                    }
                )
        action_net = model.policy.action_net
        layers.append(
            {
                "W": action_net.weight.detach().cpu().numpy().T.astype(float),
                "b": action_net.bias.detach().cpu().numpy().astype(float),
            }
        )
        return cls(layers, metadata or {})

    def to_dict(self) -> dict:
        return {
            "format": "trithrust-ppo3d-v1",
            "layers": [
                {"W": layer["W"].round(8).tolist(), "b": layer["b"].round(8).tolist()}
                for layer in self.layers
            ],
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @property
    def parameter_count(self) -> int:
        return int(sum(layer["W"].size + layer["b"].size for layer in self.layers))

    def forward(self, obs: np.ndarray) -> np.ndarray:
        h = np.asarray(obs, dtype=np.float64)
        for i, layer in enumerate(self.layers):
            h = h @ layer["W"] + layer["b"]
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        return np.clip(h, -1.0, 1.0)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.forward(obs)
