#!/usr/bin/env python3
"""Train a PPO policy that makes the quadropus move in a commanded direction.

  python train_quad.py --xml quadropus_light2ms.xml --run-name smoke --timesteps 250000      # ~15 min on 1 core
  python train_quad.py --xml quadropus_light2ms.xml --run-name walk_fwd --timesteps 1000000
  # then continue with commands from all directions (the observation/action sizes do not change):
  python train_quad.py --xml quadropus_light2ms.xml --run-name walk_any --resume runs/walk_fwd --cmd-mode random --timesteps 2000000

Actions are oscillator parameters by default (--action-mode cpg): the arms curl and uncurl on every cycle, so the robot keeps
walking. Direct muscle control (--action-mode delta/absolute) tends to learn ONE stroke and then stand still.
  tensorboard --logdir runs

Outputs in runs/<run-name>/: config.json, final_model.zip, vecnormalize.pkl, checkpoints/
(every --checkpoint-every steps; ppo_<N>_steps.zip pairs with ppo_vecnormalize_<N>_steps.pkl).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from quad_env import DEFAULT_WEIGHTS, QuadropusEnv


class WalkStats(BaseCallback):
    """Logs progress along the command, speed, falls of finished episodes (console + TensorBoard)."""

    def __init__(self, episode_seconds):
        super().__init__()
        self.ep_s, self.prog, self.fell, self.t0, self.n_roll = episode_seconds, [], [], time.time(), 0

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and "progress" in info:
                self.prog.append(info["progress"])
                self.fell.append(float(info["fell"]))
        return True

    def _on_rollout_end(self):
        self.n_roll += 1
        if self.prog:
            p, f = float(np.mean(self.prog[-100:])), float(np.mean(self.fell[-100:]))
            self.logger.record("walk/progress_cm", 100 * p)
            self.logger.record("walk/speed_cm_s", 100 * p / self.ep_s)
            self.logger.record("walk/fell", f)
            if self.n_roll % 5 == 0:
                print(f"[{self.num_timesteps:>9d} steps | {time.time() - self.t0:6.0f}s] progress along command "
                      f"{100 * p:6.1f} cm/episode = {100 * p / self.ep_s:5.2f} cm/s   fell {100 * f:4.1f} %   "
                      f"(last {min(100, len(self.prog))} episodes)", flush=True)


def make_env_fn(kwargs, seed):
    def _f():
        env = QuadropusEnv(**kwargs)
        env.reset(seed=seed)
        return Monitor(env)
    return _f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", default="quadropus.xml")
    ap.add_argument("--run-name", default="walk_v1")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--timesteps", type=int, default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint-every", type=int, default=200_000)
    # environment
    ap.add_argument("--cmd-mode", choices=["forward", "cardinal", "random"], default="forward",
                    help="forward: always +x (start here); cardinal: +-x/+-y; random: any direction")
    ap.add_argument("--resample-seconds", type=float, default=None, help="draw a new direction every N seconds")
    ap.add_argument("--episode-seconds", type=float, default=10.0)
    ap.add_argument("--max-speed", type=float, default=0.05, help="m/s at which the speed reward saturates")
    ap.add_argument("--action-mode", choices=["cpg", "delta", "absolute"], default="cpg",
                    help="cpg (default): the policy outputs oscillator parameters -> a repeating curl/uncurl gait by "
                         "construction. delta/absolute = direct muscle control: in my tests these learn ONE big stroke "
                         "(one arm extended, the rest coiled) and then stand still")
    ap.add_argument("--cpg-fmin", type=float, default=0.3, help="lowest gait frequency in Hz (cpg mode)")
    ap.add_argument("--cpg-fmax", type=float, default=2.0, help="highest gait frequency in Hz (cpg mode)")
    ap.add_argument("--cpg-filter", type=float, default=0.2, help="smoothing of oscillator parameter changes (1 = none)")
    ap.add_argument("--delta-max", type=float, default=0.1)
    ap.add_argument("--servo-rpm", type=float, default=None)
    ap.add_argument("--spool-radius", type=float, default=0.010)
    ap.add_argument("--full-stroke", type=float, default=0.13)
    ap.add_argument("--noise", type=float, default=1.0, help="sensor noise scale (0 = off)")
    ap.add_argument("--latency", type=int, default=0, help="command delay in control steps")
    ap.add_argument("--phase-period", type=float, default=1.0, help="gait clock period in s")
    ap.add_argument("--base-drag", type=float, default=3.0,
                    help="wheel losses, N s/m on the body translation (0 = perfectly frictionless: the policy then coasts!)")
    ap.add_argument("--base-yaw-drag", type=float, default=0.1, help="N m s/rad on the body rotation")
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--no-vel-obs", action="store_true", help="do not observe body velocity (no odometry on the robot)")
    ap.add_argument("--weight", action="append", default=[], metavar="NAME=VALUE",
                    help=f"reward weight override, repeatable. names: {', '.join(DEFAULT_WEIGHTS)}")
    # PPO
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--net", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--resume", default=None, help="run directory to continue from (model AND observation statistics)")
    ap.add_argument("--resume-checkpoint", type=int, default=None, help="with --resume: use checkpoints/ppo_<N>_steps")
    args = ap.parse_args()

    weights = {k: float(v) for k, v in (w.split("=") for w in args.weight)}
    if args.action_mode != "cpg":
        print("WARNING: --action-mode %s usually ends in one stroke and then no more movement (one arm extended, the rest "
              "coiled). Use the default --action-mode cpg for continuous walking." % args.action_mode, flush=True)
    xml = os.path.abspath(args.xml)
    env_kwargs = dict(xml_path=xml, episode_seconds=args.episode_seconds, max_speed=args.max_speed,
                      cmd_mode=args.cmd_mode, resample_seconds=args.resample_seconds, action_mode=args.action_mode,
                      delta_max=args.delta_max, servo_rpm=args.servo_rpm, spool_radius=args.spool_radius,
                      full_stroke=args.full_stroke, noise=args.noise, latency=args.latency,
                      randomize=not args.no_randomize, vel_obs=not args.no_vel_obs, phase_period=args.phase_period,
                      base_drag=args.base_drag, base_yaw_drag=args.base_yaw_drag, cpg_fmin=args.cpg_fmin,
                      cpg_fmax=args.cpg_fmax, cpg_filter=args.cpg_filter, weights=weights or None)

    run_dir = os.path.join(args.runs_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    probe = QuadropusEnv(**env_kwargs)
    cfg = dict(env_kwargs, xml_path=os.path.basename(xml), n_muscles=probe.nu,
               obs_dim=int(probe.observation_space.shape[0]), control_dt=probe.dt,
               ten_rest=probe.ten_rest.tolist(), ten_span=probe.ten_span.tolist(), args=vars(args))
    print(f"physics {probe.model.opt.timestep * 1000:g} ms x {probe.frame_skip} per control step, {probe.nu} muscles, "
          f"observation {cfg['obs_dim']} numbers")
    probe.close()
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    VecCls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    venv = VecCls([make_env_fn(env_kwargs, args.seed + i) for i in range(args.n_envs)])
    if args.resume:
        if args.resume_checkpoint:
            ck = os.path.join(args.resume, "checkpoints")
            model_path = os.path.join(ck, f"ppo_{args.resume_checkpoint}_steps.zip")
            norm_path = os.path.join(ck, f"ppo_vecnormalize_{args.resume_checkpoint}_steps.pkl")
        else:
            model_path, norm_path = os.path.join(args.resume, "final_model.zip"), os.path.join(args.resume, "vecnormalize.pkl")
        venv = VecNormalize.load(norm_path, venv)
        venv.training, venv.norm_reward = True, True
        model = PPO.load(model_path, env=venv, device=args.device)
        print(f"resuming from {model_path} (already {model.num_timesteps} steps; --timesteps = ADDITIONAL steps)")
        reset_timesteps = False
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=args.gamma)
        try:
            from torch.utils.tensorboard import SummaryWriter  # noqa: F401
            tb = args.runs_dir
        except Exception:
            tb = None
            print("(tensorboard not installed: pip install tensorboard to get curves)")
        model = PPO("MlpPolicy", venv, learning_rate=args.lr, n_steps=args.n_steps, batch_size=args.batch_size,
                    n_epochs=10, gamma=args.gamma, gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent_coef,
                    policy_kwargs=dict(net_arch=dict(pi=args.net, vf=args.net), activation_fn=torch.nn.Tanh),
                    tensorboard_log=tb, device=args.device, seed=args.seed, verbose=0)
        reset_timesteps = True

    ckpt = CheckpointCallback(save_freq=max(args.checkpoint_every // args.n_envs, 1),
                              save_path=os.path.join(run_dir, "checkpoints"), name_prefix="ppo", save_vecnormalize=True)
    print(f"training {args.timesteps} steps, {args.n_envs} env(s), {args.n_steps * args.n_envs} steps per iteration "
          f"-> {run_dir}", flush=True)
    model.learn(total_timesteps=args.timesteps, callback=[WalkStats(args.episode_seconds), ckpt],
                tb_log_name=args.run_name, reset_num_timesteps=reset_timesteps, progress_bar=False)
    model.save(os.path.join(run_dir, "final_model.zip"))
    venv.save(os.path.join(run_dir, "vecnormalize.pkl"))
    print("saved", run_dir)


if __name__ == "__main__":
    main()