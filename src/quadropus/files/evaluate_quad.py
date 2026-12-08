#!/usr/bin/env python3
"""Evaluate a trained quadropus walking policy.

  python evaluate_quad.py --run runs/walk_fwd                       # 4 episodes per direction (forward/back/left/right)
  python evaluate_quad.py --run runs/walk_fwd --direction 0         # only "go along the torso +x axis"
  python evaluate_quad.py --run runs/walk_any --direction 45 --video walk.mp4
  python evaluate_quad.py --run runs/walk_any --plot paths.png
  mjpython evaluate_quad.py --run runs/walk_any --direction 90 --viewer     # macOS: viewer needs mjpython

--seconds N       run each episode for N seconds instead of the 10 s of training (e.g. --seconds 60)
--forever         keep walking until you close the viewer window (needs --viewer; macOS: mjpython)
  mjpython evaluate_quad.py --run runs/walk_cpg --direction 0 --viewer --forever
--direction is in degrees relative to the body's heading at the start (0 = torso +x, 90 = torso +y, 180 = -x, -90 = -y);
it is then fixed in the world, so 'speed along' is real world progress in that direction.
Reported per direction: speed along the command, sideways drift, yaw rotation, tilt, falls, and the distance covered.
Evaluation uses the training noise; physics randomisation is off unless --randomize.
"""
import argparse
import json
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from quad_env import QuadropusEnv, config_to_env_kwargs


def load_run(run, checkpoint=None, xml=None):
    with open(os.path.join(run, "config.json")) as f:
        cfg = json.load(f)
    kw = config_to_env_kwargs(cfg)
    kw["xml_path"] = xml or os.path.join(run, "..", "..", cfg["xml_path"])
    if not os.path.exists(kw["xml_path"]):
        kw["xml_path"] = cfg["xml_path"]
    if checkpoint:
        mp = os.path.join(run, "checkpoints", f"ppo_{checkpoint}_steps.zip")
        npk = os.path.join(run, "checkpoints", f"ppo_vecnormalize_{checkpoint}_steps.pkl")
    else:
        mp, npk = os.path.join(run, "final_model.zip"), os.path.join(run, "vecnormalize.pkl")
    return cfg, kw, mp, npk


def make_policy(model_path, norm_path, env):
    model = PPO.load(model_path, device="cpu")
    vn = VecNormalize.load(norm_path, DummyVecEnv([lambda: env]))
    vn.training, vn.norm_reward = False, False
    return lambda obs: model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]


def rollout(env, act, seed, angle, frames=None, viewer=None, forever=False):
    obs, _ = env.reset(seed=seed)
    env.set_command(angle)
    obs = env.observe()                             # observation that contains the chosen command
    p0 = env.data.xpos[env.torso_id][:2].copy()
    yaw0 = env.data.qpos[3:7].copy()
    path, tilt, fell, k, done = [], 0.0, False, 0, False
    speeds_perp = []
    while not done:
        obs, r, term, trunc, info = env.step(act(obs))
        path.append(info["pos"])
        tilt = max(tilt, info["tilt_deg"])
        fell |= info["fell"]
        speeds_perp.append(info["speed_perp"])
        k += 1
        done = term or (trunc and not forever)       # --forever: ignore the time limit, stop only on a fall / window close
        if viewer is not None and not viewer.is_running():
            done = True
        if frames is not None and k % 2 == 0:
            frames.append(env.render())
        if viewer is not None:
            viewer.sync()
            time.sleep(env.dt)
    q = env.data.qpos[3:7]
    yaw = np.degrees(2 * np.arctan2(q[3], q[0])) - np.degrees(2 * np.arctan2(yaw0[3], yaw0[0]))
    yaw = (yaw + 180) % 360 - 180
    T = k * env.dt
    return dict(progress=info["progress"], speed=info["progress"] / T, perp=float(np.mean(speeds_perp)),
                yaw=yaw, tilt=tilt, fell=fell, path=np.array(path), disp=np.linalg.norm(env.data.xpos[env.torso_id][:2] - p0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", type=int, default=None)
    ap.add_argument("--xml", default=None)
    ap.add_argument("--direction", type=float, nargs="+", default=[0, 90, 180, -90], help="directions in degrees relative to the starting heading")
    ap.add_argument("--episodes", type=int, default=4, help="per direction")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--video", default=None, help="mp4 of the first episode (tracking camera)")
    ap.add_argument("--plot", default=None, help="png with top-down torso paths")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--seconds", type=float, default=None, help="episode length in seconds (default: the training value, 10 s)")
    ap.add_argument("--forever", action="store_true", help="no time limit: walk until the viewer window is closed (needs --viewer)")
    args = ap.parse_args()

    cfg, kw, mp, npk = load_run(args.run, args.checkpoint, args.xml)
    if kw.get("action_mode", "delta") != "cpg":
        print(f"NOTE: this run used --action-mode {kw.get('action_mode', 'delta')}. Direct muscle control tends to learn one stroke "
              "and then stop (one arm extended, the rest coiled). Retrain with --action-mode cpg (the default of train_quad.py) "
              "for continuous walking.\n")
    kw["randomize"] = args.randomize
    if args.forever and not args.viewer:
        ap.error("--forever needs --viewer (otherwise it would never stop); use --seconds N for a long headless run")
    if args.seconds:
        kw["episode_seconds"] = args.seconds
    kw["render_mode"] = "rgb_array" if args.video else None
    env = QuadropusEnv(**kw)
    act = make_policy(mp, npk, env)

    rows, frames, paths = {}, ([] if args.video else None), []
    viewer_ctx = None
    if args.viewer:
        import mujoco.viewer
        viewer_ctx = mujoco.viewer.launch_passive(env.model, env.data)
    for ang in args.direction:
        rs = []
        for e in range(args.episodes):
            r = rollout(env, act, args.seed + e, ang, frames if (frames is not None and not rows and e == 0) else None, viewer_ctx, args.forever)
            rs.append(r)
            paths.append((ang, r["path"]))
        rows[ang] = rs
    print(f"{'direction':>10} {'speed along':>12} {'sideways':>10} {'turned':>9} {'max tilt':>9} {'fell':>6} {'moved':>8}")
    for ang, rs in rows.items():
        print(f"{ang:>8.0f} d {100 * np.mean([r['speed'] for r in rs]):>9.2f} cm/s {100 * np.mean([r['perp'] for r in rs]):>7.2f} cm/s "
              f"{np.mean([abs(r['yaw']) for r in rs]):>7.1f} d {np.max([r['tilt'] for r in rs]):>7.1f} d "
              f"{100 * np.mean([r['fell'] for r in rs]):>4.0f} % {100 * np.mean([r['disp'] for r in rs]):>6.1f} cm")
    print(f"(episode length {env.max_steps * env.dt:.0f} s; speed saturates in the reward at {100 * env.max_speed:.1f} cm/s)")

    if args.video:
        import imageio
        imageio.mimsave(args.video, frames, fps=env.metadata["render_fps"] // 2)
        print("video ->", args.video)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        cols = {a: f"C{i}" for i, a in enumerate(args.direction)}
        for ang, p in paths:
            ax.plot(p[:, 0] - p[0, 0], p[:, 1] - p[0, 1], color=cols[ang], lw=1)
        ax.plot(0, 0, "ks")
        ax.set_aspect("equal"); ax.grid(True)
        ax.set_xlabel("world x (m)"); ax.set_ylabel("world y (m)")
        ax.set_title("torso paths (random start heading; colour = commanded body-frame direction)")
        for a, c in cols.items():
            ax.plot([], [], color=c, label=f"{a:.0f} deg")
        ax.legend()
        fig.savefig(args.plot, dpi=110)
        print("plot ->", args.plot)


if __name__ == "__main__":
    main()