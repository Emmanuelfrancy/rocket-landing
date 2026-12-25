"""TriThrust web demo: serve the dashboard and run landing episodes.

    python app.py

Open http://127.0.0.1:5050 in a browser. The server loads the trained
network from models/policy.json. Each demo episode runs on the server with
the same physics code that was used for training.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from simulation.mujoco_lander import (
    DT as DT_3D,
    GRAVITY as GRAVITY_3D,
    HALF_HEIGHT as HALF_HEIGHT_3D,
    MAX_STEPS as MAX_STEPS_3D,
    MAX_THRUST as MAX_THRUST_3D,
    MAX_TORQUE as MAX_TORQUE_3D,
    PAD_RADIUS as PAD_RADIUS_3D,
    SAFE_TILT as SAFE_TILT_3D,
    SAFE_VH as SAFE_VH_3D,
    SAFE_VZ as SAFE_VZ_3D,
    random_policy as random_policy_3d,
    run_episode_3d,
)
from simulation.physics import (
    DT,
    FUEL_MASS,
    LANDING_PAD_LIMIT,
    MAX_STEPS,
    PAD_HALF_WIDTH,
    SAFE_ANGLE,
    SAFE_VX,
    SAFE_VY,
    run_episode,
)
from training.expert import ExpertPilot, RandomPilot
from training.policy import MLPPolicy
from training.ppo_policy import PPO3DPolicy


PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
MODEL_PATH = PROJECT_ROOT / "models" / "policy.json"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
MODEL_3D_PATH = PROJECT_ROOT / "models" / "ppo3d_policy.json"
METRICS_3D_PATH = PROJECT_ROOT / "models" / "ppo3d_metrics.json"
RANDOM_SEED_OFFSET = 900_000
_POLICY_3D: PPO3DPolicy | None = None
_POLICY_3D_MTIME: float = 0.0

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")
app.json.sort_keys = False

if not MODEL_PATH.exists():
    raise SystemExit(
        "models/policy.json is missing. Run 'python training/train.py' first."
    )

POLICY = MLPPolicy.load(MODEL_PATH)
METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}

PILOT_LABELS = {
    "ai": "Neural pilot",
    "expert": "Teacher controller",
    "random": "Random pilot",
}


def _round_rows(rows, digits: int = 4) -> list[list[float]]:
    return [[round(float(value), digits) for value in row] for row in rows]


def _get_policy_3d() -> PPO3DPolicy | None:
    global _POLICY_3D, _POLICY_3D_MTIME
    if not MODEL_3D_PATH.exists():
        return None
    mtime = MODEL_3D_PATH.stat().st_mtime
    if _POLICY_3D is None or mtime != _POLICY_3D_MTIME:
        _POLICY_3D = PPO3DPolicy.load(MODEL_3D_PATH)
        _POLICY_3D_MTIME = mtime
    return _POLICY_3D


def _world_3d() -> dict:
    return {
        "dt": DT_3D,
        "max_steps": MAX_STEPS_3D,
        "pad_radius": PAD_RADIUS_3D,
        "safe_vz": SAFE_VZ_3D,
        "safe_vh": SAFE_VH_3D,
        "safe_tilt": SAFE_TILT_3D,
        "half_height": HALF_HEIGHT_3D,
        "gravity": GRAVITY_3D,
        "max_thrust": MAX_THRUST_3D,
        "max_torque": MAX_TORQUE_3D,
    }


@app.get("/")
def index():
    response = send_from_directory(WEB_DIR, "index.html")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/3d")
def index_3d():
    response = send_from_directory(WEB_DIR, "3d.html")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "model": str(MODEL_PATH.name)})


@app.get("/api/3d/health")
def health_3d():
    return jsonify(
        {
            "ok": True,
            "model": str(MODEL_3D_PATH.name),
            "trained": MODEL_3D_PATH.exists(),
        }
    )


@app.get("/api/3d/metrics")
def metrics_3d():
    payload: dict = {}
    if METRICS_3D_PATH.exists():
        try:
            payload = json.loads(METRICS_3D_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
    response = jsonify({**payload, "world": _world_3d()})
    response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/api/3d/episode")
def episode_3d():
    data = request.get_json(silent=True) or {}
    pilot = str(data.get("pilot", "ppo")).lower()
    if pilot not in {"ppo", "random"}:
        return jsonify({"error": "pilot must be one of: ppo, random"}), 400
    try:
        seed = abs(int(data.get("seed", 0))) % 1_000_000_000
    except (TypeError, ValueError):
        return jsonify({"error": "seed must be an integer"}), 400

    if pilot == "ppo":
        policy = _get_policy_3d()
        if policy is None:
            return jsonify({"error": "3D PPO model is not trained yet"}), 503
        actor = policy.act
        label = "PPO pilot"
    else:
        rng = np.random.default_rng(seed * 7919 + 900_000)
        actor = lambda obs: random_policy_3d(obs, rng)
        label = "Random pilot"

    result = run_episode_3d(actor, seed, record=True)
    payload = {
        "pilot": pilot,
        "pilot_label": label,
        "seed": seed,
        "summary": result["summary"],
        "states": result["states"],
        "actions": result["actions"],
        "world": _world_3d(),
    }
    response = jsonify(payload)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/metrics")
def metrics():
    response = jsonify(
        {
            **METRICS,
            "world": {
                "dt": DT,
                "max_steps": MAX_STEPS,
                "fuel_mass": FUEL_MASS,
                "pad_half_width": PAD_HALF_WIDTH,
                "landing_pad_limit": LANDING_PAD_LIMIT,
                "safe_vy": SAFE_VY,
                "safe_vx": SAFE_VX,
                "safe_angle": SAFE_ANGLE,
            },
        }
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/api/episode")
def episode():
    data = request.get_json(silent=True) or {}
    pilot = str(data.get("pilot", "ai")).lower()
    if pilot not in PILOT_LABELS:
        return jsonify({"error": "pilot must be one of: ai, expert, random"}), 400
    try:
        seed = abs(int(data.get("seed", 0))) % 1_000_000_000
    except (TypeError, ValueError):
        return jsonify({"error": "seed must be an integer"}), 400

    if pilot == "ai":
        actor = POLICY.act
        label = "Neural pilot"
    elif pilot == "expert":
        actor = ExpertPilot().act
        label = "Teacher controller"
    else:
        actor = RandomPilot(seed=seed * 7919 + RANDOM_SEED_OFFSET).act
        label = "Random pilot"

    result = run_episode(actor, seed, record=True)
    payload = {
        "pilot": pilot,
        "pilot_label": label,
        "seed": seed,
        "summary": result.summary(),
        "states": _round_rows(result.states),
        "actions": _round_rows(result.actions),
        "world": {
            "dt": DT,
            "fuel_mass": FUEL_MASS,
            "pad_half_width": PAD_HALF_WIDTH,
            "landing_pad_limit": LANDING_PAD_LIMIT,
            "safe_vy": SAFE_VY,
            "safe_vx": SAFE_VX,
            "safe_angle": SAFE_ANGLE,
        },
    }
    response = jsonify(payload)
    response.headers["Cache-Control"] = "no-store"
    return response


if __name__ == "__main__":
    port = int(os.environ.get("PORT") or os.environ.get("TRITHRUST_PORT", "5050"))
    host = os.environ.get("HOST", "127.0.0.1" if "PORT" not in os.environ else "0.0.0.0")
    print(f"TriThrust demo: http://{host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
