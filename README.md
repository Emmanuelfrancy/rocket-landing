# TriThrust — Teach an AI to land a rocket

**Live demo:** https://rocket-landing-ghdg.onrender.com (2D at `/`, 3D at `/3d`).
It runs on Render's free plan, so the first visit after 15 idle minutes can take
about a minute to wake up.

A reinforcement-learning project: a tiny neural network learns to land a
three-engine rocket in a 2D physics simulator by trial and error. It starts
with random weights, crashes, reads its reward, and improves. It never copies
the hand-coded teacher controller; the teacher is used only as a comparison
baseline.

![TriThrust dashboard](docs/screenshot.png)

## What the AI learns

The pilot reads seven numbers from the simulator: position `x, y`, velocity
`vx, vy`, tilt `angle`, spin `omega`, and remaining fuel.

- **Network:** `7 → 2` linear layer, 16 parameters total.
- **Output 0:** base throttle for all three engines (`sigmoid`).
- **Output 1:** wanted lean angle (`tanh`, up to `0.5 rad`).
- **Motor mixer:** a small PD attitude loop turns the wanted lean into
  left/right engine thrust. It computes a wanted angular acceleration
  `alpha = 5.0 * (want_angle - angle) - 3.6 * omega`, converts that to an
  engine difference `D = I * alpha / (r * Tmax)`, clips `D` to what the current
  base throttle can deliver, and sets thrust to
  `[base, base + D/2, base - D/2]` for `[centre, left, right]`.

When the rocket tilts clockwise (positive angle) and the wanted lean is zero,
`D` is negative, so the **right** engine fires harder. That gives a
counter-clockwise torque and turns the rocket back. A left tilt fires the left
engine harder. This is the "fire the opposite side to correct it" behaviour.

The mixer is hand-written and fixed. The network learns the guidance policy —
what throttle and wanted lean to command at each state — entirely from its own
landing reward.

## How it learns from mistakes

Training uses **Augmented Random Search (ARS)**:

1. Start with random weights.
2. In each iteration, sample 16 random directions in weight space.
3. Fly both `theta + noise * direction` and `theta - noise * direction` on
   4 random drops each: `32 × 4 = 128` trial episodes per iteration.
4. Keep the 8 directions with the best reward and move the weights along
   `mean((reward_plus - reward_minus) * direction)`.
5. Check the current policy on 30 validation drops every 20 iterations and save
   the best checkpoint.

The reward for each step is:

```
r_t = 0.2 + 300 * (phi_new - phi_old) - 0.02 * (u_centre + u_left + u_right)
phi = 1 / (1 + (x/25)^2 + (y/30)^2 + (vx/3)^2 + (vy/4)^2 + (angle/0.3)^2 + (omega/0.6)^2)
```

`phi` is high near the pad, low, slow and upright, so progress toward a safe
landing earns reward. A soft landing adds `+500`; a crash subtracts `400`.
Hovering or burning fuel loses reward.

Default run: **180 iterations**, `16 directions`, `4 rollouts`, `top 8`,
`noise 0.05`, `step size 0.05`, about 23,040 training episodes. No teacher
actions are used in training.

## Results

Held-out test: 300 drops, seeds `50,000–50,299` (never used for training or
checkpoint selection).

| Pilot | Landed | Success | Mean score | Fuel used | Worst touchdown speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neural pilot (trial and error) | 298 / 300 | 99.3% | 92.49 | 15.2% | 1.55 m/s |
| Teacher controller (comparison only) | 300 / 300 | 100% | 93.33 | 9.9% | 1.56 m/s |
| Random pilot (baseline) | 0 / 300 | 0.0% | — | — | — |

- The 2 AI failures were **timeouts**, not crashes. There were no unsafe
  touchdowns on the test set.
- Worst AI touchdown values on landed drops: `1.55 m/s` downward (limit
  `2.5`), `0.55 m/s` sideways (limit `1.0`), `2.0°` tilt (limit `5.7°`).
- Extra unseen checks: `1,992 / 2,000` (99.6%) on seeds `100,000–101,999` and
  `1,989 / 2,000` (99.5%) on seeds `200,000–201,999`. All failures were
  timeouts too.
- Validation during training: `0%` at iteration 0 → `100%` by iteration 80;
  best validation reward `951.5` at iteration 180.

## 3D version: MuJoCo physics + PPO (`/3d`)

The 2D page stays at `/`. A separate 3D page at `/3d` runs a free-flying
rigid rocket in the **MuJoCo** physics engine and flies it with a **PPO**
pilot trained with Stable-Baselines3.

![TriThrust 3D dashboard](docs/3d.png)

### What the 3D AI learns

- **Physics:** MuJoCo rigid body with mass 900 kg, lunar gravity 1.62 m/s²,
  floor contact and friction, 20 ms control step, up to 900 steps (18 s).
- **Inputs (12):** x, y, height, three speeds, two body-up tilt terms, three
  spin rates, fuel.
- **Outputs (3):** main throttle command and wanted lean in x and y.
- **Motor mixer:** a fixed PD attitude loop turns the wanted lean into side-jet
  torque (Kp 4000, Kd 3000, max 1500 N·m, max lean 0.35 rad).
- **Network:** `12 → 64 → 64 → 3` tanh MLP, 5,187 parameters.
- **Safe landing:** within 3.5 m of pad centre, downward speed ≤ 1.5 m/s,
  horizontal speed ≤ 0.8 m/s, tilt ≤ 0.12 rad (6.9°).

### How the 3D AI is trained

1. **Teacher warm start.** A hand-written rule controller
   (`training/expert_3d.py`) flies 200 demo drops (130,661 steps) across
   difficulty 0.25–1.0. The actor copies its actions by supervised learning
   (2,500 Adam steps, final MSE 0.00035). This is behavior cloning.
2. **PPO fine-tuning.** PPO then flies the rocket on full-difficulty drops in
   8 parallel MuJoCo worlds and improves the policy from the landing reward
   (450,560 PPO steps, learning rate 8e-5, clip 0.1, target KL 0.02, 4 epochs).
   The best validation checkpoint (100% on 30 validation drops, mean reward
   1051.7) was saved at 81,920 PPO steps.
3. **Held-out test.** The saved checkpoint flies 300 new drops. A random-action
   pilot flies the same 300 drops. Seeds are separate: demos `800,000–800,199`,
   validation `20,000–20,029`, test `50,000–50,299`.

Why the warm start: PPO trained from random weights alone reached only 3% on
full-difficulty dev drops after 160k steps, and an adaptive-curriculum run
stalled around difficulty 0.35 after 700k steps. The teacher warm start gave
PPO a policy that already lands, so PPO could improve it. The teacher is not
used at test time and the web server never loads it.

The 3D reward per step (scaled by 0.01 for PPO) is:
`0.1 + 300·Δφ − 0.05·throttle − 0.03·pad_distance`, plus a graded pad bonus,
`+500` for a safe landing, `−400` for a crash, and `−450` for a timeout.
`φ` rises as the rocket gets close to the pad, slow, upright and low.

### 3D results

Held-out test: 300 full-difficulty drops, seeds `50,000–50,299`.

| Pilot | Landed | Success | 95% range | Mean score | Fuel used |
| --- | ---: | ---: | --- | ---: | ---: |
| PPO pilot (warm start + PPO) | 294 / 300 | 98.0% | 95.7%–99.1% | 87.76 | 13.3% |
| Random pilot | 0 / 300 | 0.0% | — | — | — |

- Test failures: 5 landed tilted, 1 timeout. No hard-impact crash on the pad.
- Worst PPO touchdown on landed drops: 0.59 m/s down, 0.40 m/s sideways,
  6.86° tilt (limits: 1.5 m/s, 0.8 m/s, 6.9°).
- **Future drops** (1,000 new full-difficulty seeds `70,000–70,999`):
  **983 / 1,000 = 98.3%**, 95% range **97.3%–98.9%**.
- Outcome probabilities on those 1,000 drops: landed 98.3%, landed tilted 1.6%,
  sideways impact 0.1%, missed pad 0%, too fast 0%, out of bounds 0%,
  timeout 0%.
- Success by start difficulty (200 drops each): 0.25 → 100%, 0.40 → 100%,
  0.55 → 100%, 0.70 → 100%, 0.85 → 99.5%, 1.00 → 97.0%.
- Fine-tuning note: stronger PPO settings (lr 2.5e-4, std 0.20) made the
  warm-started policy worse (100% → 57% dev), so the saved checkpoint comes
  from the gentle fine-tune. Validation success stayed 100% through 143k PPO
  steps and fell to 80–93% later; the trainer kept the best checkpoint.

Report the probabilities again at any time:

```bash
python training/evaluate_3d.py               # prints the probability report
python training/evaluate_3d.py --write-metrics  # also stores it in ppo3d_metrics.json
```

## Run it

```bash
cd rocket-landing
pip install -r requirements.txt
python training/train.py                 # 2D ARS: about 1–2 minutes
python training/train_ppo.py             # 3D MuJoCo + PPO: about 10 minutes on CPU
python app.py                            # http://127.0.0.1:5050  (2D at /, 3D at /3d)
```

Other commands:

```bash
python training/evaluate.py --episodes 200 --seed-start 70000
python training/evaluate_3d.py --write-metrics
python -m unittest discover -s tests -v  # 64 checks
```

Set `TRITHRUST_PORT` to change the web port. The dashboard lets you fly the
neural pilot, the teacher, and the random baseline on the same drop, change
playback speed, replay, and load a new drop.

## Project layout

```
app.py                         Flask server and landing API (2D + 3D)
simulation/physics.py          2D rocket physics and outcome rules
simulation/mujoco_lander.py    3D MuJoCo rocket environment and attitude mixer
training/expert.py             2D hand-coded teacher and random baseline
training/expert_3d.py          3D rule teacher used only for the demonstration warm start
training/policy.py             2D policy loader/actor (NumPy inference only)
training/ppo_policy.py         3D PPO actor export/loader (NumPy inference only)
training/train.py              2D ARS trial-and-error trainer
training/train_ppo.py          3D teacher warm start + PPO trainer (writes models/ppo3d_*)
training/evaluate.py           Evaluate the saved 2D pilot on fresh seeds
training/evaluate_3d.py        Probability report: test, future drops, outcomes, difficulty
training/report.py             Shared summary helpers
models/policy.json             2D trained network + motor mixer settings
models/metrics.json            2D training history and held-out results
models/ppo3d_policy.json       3D PPO actor network (12 → 64 → 64 → 3)
models/ppo3d_metrics.json      3D training history, results and probability report
models/ppo3d_best.zip          Best 3D PPO checkpoint (Stable-Baselines3)
web/                           Dashboard HTML, CSS, Canvas animation, JS (2D + 3D)
tests/                         64 automated checks
```

## Limits and honest notes

- **3D is not fully learned end-to-end.** The attitude mixer is hand-written,
  and the neural pilot starts from demonstrations by a rule-based teacher.
  PPO improves that policy, but the teacher gives it the initial skill. On its
  own, PPO from random weights did not learn a reliable full-difficulty landing
  in the runs tried.
- The 3D teacher lands 200/200 on its own test drops, so the small gap to 98.3%
  comes from the neural network approximation, not from the task limits. The
  remaining 3D failures are mostly tilted landings at the 6.9° limit.
- The 3D model does not model air drag, fuel mass loss, engine transients or
  detailed contact shape. It is a simulation, not flight hardware.

2D notes:

- This is a 2D, airless, rigid-body model with 0.05 s steps. It does not model
  3D motion, orbit, aerodynamics, or engine transients.
- The attitude mixer is hand-coded. The learned part is the guidance policy
  (thrust and lean command). A purely end-to-end learned controller would need
  more tuning and compute.
- The final policy is a small linear network (16 parameters). It beats the
  random baseline easily and lands 99.3% of held-out drops, but the teacher is
  still more fuel-efficient and never timed out.
- The saved checkpoint is the best validation checkpoint, not always the last
  iteration. ARS updates can be noisy; the trainer keeps the best reward.
- Seeds are separated: training uses random seeds, validation uses
  `20,000–20,029`, and the held-out test uses `50,000–50,299`. Extra unseen
  checks use separate ranges.

## LinkedIn blurb

> I built TriThrust: a small reinforcement-learning project where a 16-parameter
> neural network learns to land a three-engine rocket using only trial and error.
> It starts with random weights, crashes, reads a shaped reward, and figures out
> thrust and lean control through Augmented Random Search — no teacher actions in
> training. The final pilot lands 298 of 300 unseen drops (the other two time
> out), with no unsafe touchdowns. Python, NumPy, Flask, and a browser canvas
> demo are included.

3D version blurb:

> I built a 3D rocket lander where an AI learns to touch down safely. The rocket
> lives in the MuJoCo physics engine and has one main engine and four side jets.
> The AI reads 12 numbers (position, speed, tilt, spin, fuel) and outputs throttle
> and a wanted lean. A simple rule teacher flew 200 demo drops and the AI copied
> it (behavior cloning). PPO then improved the AI with its own landing reward.
> No hand-coded landing rules run at test time. On 300 unseen drops the PPO
> pilot landed safely 294 times (98.0%); random actions landed 0 times. On 1,000
> new future drops it landed 983 times (98.3%, 95% range 97.3%–98.9%). The app
> also has a working 2D version (ARS, 298 / 300) and a live 3D dashboard. Built
> with Python, MuJoCo, PyTorch, Stable-Baselines3 and Flask.
