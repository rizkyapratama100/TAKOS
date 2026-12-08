# Quadropus: four tentacles on a rolling square body (MuJoCo model)

Four copies of your 24-link tentacle (`baselink.stl`) are mounted at the middle of the four sides of a square
body that rolls on the floor. The wheels are simulated as frictionless contacts, as you suggested.

```
make_quadropus_xml.py   test_tentacle.xml -> quadropus.xml (the model generator; the original is never modified)
check_quadropus.py      pre-flight checks + open-loop gait scan
quadropus.xml           generated with the defaults (needs baselink.stl in the same folder)
quad.png                rest pose, iso and top camera
```

```bash
python make_quadropus_xml.py --xml test_tentacle.xml --out quadropus.xml
python check_quadropus.py --xml quadropus.xml                   # add --skip-gait to skip the 1-2 minute gait scan
python -m mujoco.viewer --mjcf=quadropus.xml                    # look at it (macOS: mjpython -m mujoco.viewer ...)
```

## Design (assumptions I made; every one is a flag)

| Choice | Default | Flag |
|---|---|---|
| Torso: square box, 0.20 x 0.20 x 0.08 m, 1.5 kg | | `--body-half`, `--body-half-height`, `--body-mass` |
| Arms at the middle of each side, pointing +x, +y, -x, -y (arm 1..4 counter-clockwise) | 4 arms | `--arms`, `--mount-angles` |
| Each arm bends in its OWN VERTICAL plane (up/down), like your original arm, so arms can push on the floor | | |
| 2 independently actuated segments per arm = 4 muscles per arm, 16 total | 2 | `--segments` |
| Arm roots and torso centre 5 cm above the floor (as in your crawler file) | 0.05 | `--root-height` |
| Wheels: 4 frictionless spheres under the torso | r = 2 cm | `--wheel-radius`, `--wheel-offset` |
| Friction: only the arms grip (sliding friction 1.0); floor, torso and wheels have zero friction | | `--arm-friction` |
| Arms do not collide with each other; arm links do not collide with the torso box | | `--arm-torso-collision` |
| Physical parameters of your tentacle: density 5000, muscle force 75 N | | `--density`, `--force`, `--joint-stiffness-scale` |

Why 2 segments: with one tendon pair per arm (as in your file) an arm has a single bend variable (how much it curls),
so it cannot make an S-shape. Muscles per arm: m0 proximal top, m1 proximal bottom, m2 distal top, m3 distal bottom.

Floor friction trick: MuJoCo uses the MAXIMUM of the two geoms' friction coefficients, so the floor is set to zero friction
and only the arm geoms carry friction.

Names follow the octopus convention of this toolkit: bodies `a<i>_link<k>`, hinges `a<i>_j<k>`, tendons `a<i>_t<j>`, muscles
`a<i>_m<j>`, tip sites `a<i>_tip`, `torso` with free joint `root`. Sensors: `body_quat`, `body_gyro`, `body_acc` (IMU),
`body_pos`, `body_vel` (simulation only), `a<i>_t<j>_len` (tendon length = servo spool position), `a<i>_tip_pos` (simulation only).

## What the checks showed (`check_quadropus.py`, default parameters)

| Check | Result |
|---|---|
| Structure | 4 arms, 16 muscles, 92 hinges, 25 sensors, 10.7 kg (arms 2.25 kg each, torso+wheels 1.7 kg); rests on the wheels at 5.0 cm, 0 deg tilt, no drift |
| Frictionless base | With arms lifted off the floor the whole system keeps 100 % of its momentum over 2 s. With arms on the floor it stops completely: the arms grip |
| Four arms identical | Tip position in each arm's own frame agrees to under 0.01 cm for every muscle; zero sideways (out-of-plane) motion |
| Speed | about 2,000 physics steps/s on one core with the arms on the floor (164 contacts), i.e. about 10 ms per 20 ms control step |
| Gait scan (36 hand-made sine gaits per model, 8 s each) | **Default 2.25 kg arms: best 1.1 cm in 8 s, effectively nothing moves.** With `--density 1000` (0.45 kg per arm): best 12 cm in 8 s with about 80 deg of unwanted rotation; best straight gait about 5 cm in 8 s |

**Read this.** With your file's density the four arms weigh 9 kg against a 1.7 kg body, and no simple gait moves it. With lighter
arms some gaits move it, slowly. This says nothing yet about what a learned policy can do, but it means the arm weight (and the
friction) is the most important parameter to get right: weigh your real arm and set `--density`, then re-run the check.

## Not done / not tested

- **Not run:** `--arms` other than 4, `--mount-angles`, `--segments 1`, `--arm-torso-collision`, `--timestep`, the live viewer.
- **Wheels are an approximation:** a frictionless base slides in every direction with no rolling resistance. Real wheels (e.g. a differential
  drive) cannot slide sideways; omni-wheels or ball casters would be closer to this model.
- **Arms can pass through the torso and (when curling hard) each other.**
- Torsional/rolling friction of the arm geoms is set to MuJoCo's small defaults (your file had 0.5 for both).
- Speed: roughly 10-15x slower per environment than the single reaching arm (about 2,000 vs 25,000+ steps/s), so training will take correspondingly longer.


---

# Training it to walk

```
quad_env.py        Gymnasium environment QuadropusEnv (16 muscle actions, direction command)
train_quad.py      PPO training (Stable-Baselines3), runs/<name>/
evaluate_quad.py   speed/drift/tilt per direction, video, top-down path plot, live viewer
quadropus_light2ms.xml   the model used for all runs below: python make_quadropus_xml.py --density 1000 --timestep 0.002 --out quadropus_light2ms.xml
```

```bash
# 0. build a model with a realistic arm weight (weigh your arm!) and a 2 ms timestep (same gait as 1 ms in my test, twice as fast)
python make_quadropus_xml.py --density 1000 --timestep 0.002 --out quadropus_light2ms.xml
# 1. smoke test, then the long run: the command is always "forward" (the torso +x direction)
python train_quad.py --xml quadropus_light2ms.xml --run-name smoke --timesteps 200000
python train_quad.py --xml quadropus_light2ms.xml --run-name walk_fwd --timesteps 3000000
tensorboard --logdir runs
# 2. evaluate
python evaluate_quad.py --run runs/walk_fwd --direction 0 --video walk.mp4 --plot paths.png
# 3. only when forward works: continue with commands from every direction (the observation size does not change)
python train_quad.py --xml quadropus_light2ms.xml --run-name walk_any --resume runs/walk_fwd --cmd-mode random --timesteps 5000000
python evaluate_quad.py --run runs/walk_any --direction 0 90 180 -90
```

**Task.** A direction is drawn relative to the current heading and then stays fixed in the world. The policy sees it rotated into the
body frame, so it must hold a straight heading. Reward: world speed along the direction (saturating at `--max-speed`, 5 cm/s) minus sideways
speed, yaw rate, tilt, command changes and effort. `--cmd-mode forward|cardinal|random`, `--resample-seconds N` for changing directions.

**Observation (44 numbers):** gravity direction, gyro, body velocity (x,y) in the body frame, the direction command, 16 normalised tendon lengths,
16 applied commands, gait clock. The body velocity needs wheel or visual odometry on the real robot (`--no-vel-obs` removes it).
**Actions (16):** change of each muscle command per 20 ms step (`--action-mode delta`, default) or the commands themselves (`absolute`).
**Robustness:** sensor noise (`--noise`), command delay (`--latency`), per-episode randomisation of arm and body mass, joint damping/stiffness/friction,
muscle force and arm-floor friction (`--no-randomize`), servo speed limit (`--servo-rpm`). Resume works as in the reach toolkit (`--resume`, `--resume-checkpoint`).

## What actually happened in my test runs (1 core, 1 environment, about 250-500 control steps/s)

| Run | What the policy learned | Verdict |
|---|---|---|
| 1. command defined in the body frame | Drove in circles: 146 cm "progress" while the body ended 79 cm from the start (turned 144 deg) | **Reward leak**, fixed: the command is now fixed in the world |
| 2. perfectly frictionless base (`--base-drag 0`), 200k steps | Coiled all four arms up, gave itself one push and **coasted at constant speed**: 2.7 m in 10 s, confirmed from the torso position | **Not walking.** A frictionless base never slows down, so one impulse is enough. Real wheels always have rolling resistance |
| 3. base drag 3 N s/m (new default), 250k steps | Straight line (heading change 0.3 deg, 0.1 cm/s sideways), 4.6 cm/s average, but speed falls from 10 cm/s to 0 within 7 s: **one big stroke, then it stops** (45 cm total). Commands change at 0.12 Hz | **Not yet a gait.** A local optimum; no repeated stroke was found in 250k steps |

Runs 2 and 3 used direct muscle control (`--action-mode delta`). Continuous walking was achieved with `--action-mode cpg`, next section.

**Drag is a guess.** `--base-drag 3` (about 0.02 rolling resistance at 20 cm/s for 3.5 kg) and `--base-yaw-drag 0.1` are my estimates. Measure how far your real
robot coasts and tune these, otherwise a policy tuned in simulation will over- or under-use momentum.


---

## Continuous walking: `--action-mode cpg`

Why direct control stalls: after one big coil-and-push the arms are curled and lifted, and "uncurl" earns no immediate reward, so PPO never learns the
return half of the stroke. In `cpg` mode the policy does not command muscles; it outputs the shape of an oscillator and an internal clock drives it:
per antagonist muscle pair an amplitude, a bias and a phase offset (8 pairs x 3) plus one global frequency (0.3-2 Hz), 25 outputs in all. Every cycle
therefore curls AND uncurls each arm by construction. The policy still sees the full observation and can change the parameters at any moment (steer, adapt).

```bash
python train_quad.py --xml quadropus_light2ms.xml --run-name walk_cpg --action-mode cpg --timesteps 250000     # about 15 min on one core
python evaluate_quad.py --run runs/walk_cpg --direction 0 --video walk.mp4 --plot paths.png
```
Options: `--cpg-fmin`, `--cpg-fmax` (gait frequency range), `--cpg-filter` (smoothing of parameter changes, 0.2).

**Result (250k steps, 1 core, about 14 minutes, forward command only):**

| Check | Result |
|---|---|
| Training curve | 1 cm/s at 60k steps, 4 cm/s at 140k, 6.5 cm/s at 250k, still rising |
| 10 s evaluation, 5 episodes | 8.8 cm/s along the command, 1.1 cm/s sideways, 2.8 deg heading change, max tilt 8.5 deg, no falls |
| **20 s episode** (trained on 10 s) | speed stays 6-9 cm/s in every 2 s window, 154 cm travelled: **no decay, it keeps walking** |
| Gait | repeating at 1.15 Hz; arms visibly curl and uncurl in turn; torso displacement equals the sensor progress |
| Robustness (8 episodes each) | randomised physics 8.7 cm/s, base drag halved 8.8, doubled 8.5; no falls |
| Physics sanity | joint speeds under 1.5 rad/s, body height 4.9-6.0 cm; but arms press into the floor up to 7 mm (earlier runs 1.3 mm) and lift the body about 1 cm |

**Not done / caveats**
- Trained with the command "forward" only. Other directions (`--cmd-mode random`, resume as above) are **not tried** in cpg mode.
- The policy gets body velocity as an input (wheel or visual odometry on the real robot); `--no-vel-obs` is untested for this mode.
- Speed saturates in the reward at 5 cm/s (`--max-speed`), and the policy already exceeds it; raise `--max-speed` to ask for faster walking.
- Speeds depend on my guesses for arm weight (density 1000), arm-floor friction (1.0) and base drag (3 N s/m); measure these on the real robot.
- `runs/qcpg/` in the download is this policy (copy the folder to `runs/` next to `quadropus_light2ms.xml`).
