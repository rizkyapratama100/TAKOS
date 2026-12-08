#!/usr/bin/env python3
"""
Run a trained Stable-Baselines3 PPO policy in the Quadropus MuJoCo environment.

Keyboard controls (type in the terminal running this script):
    w : forward relative to the robot's current heading
    s : backward
    a : left
    d : right
    q : quit
    r : reset the environment

The policy is evaluated continuously at the environment control rate. Keyboard
input changes the commanded travel direction; it does not directly control the
muscles. The trained policy converts each observation into muscle actions.
"""

from __future__ import annotations

import argparse
import select
import sys
import termios
import tty
from pathlib import Path

import mujoco
import mujoco.viewer
from stable_baselines3 import PPO

from quad_env import QuadropusEnv


DIRECTIONS = {
    "w": 0.0,
    "d": 90.0,
    "s": 180.0,
    "a": -90.0,
}


def read_key() -> str | None:
    """Read one key if available; return immediately if there is no input."""
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if ready:
        return sys.stdin.read(1).lower()
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a trained PPO policy with live keyboard direction input."
    )
    parser.add_argument(
        "--policy",
        required=True,
        help="Path to the Stable-Baselines3 PPO checkpoint (for example policy.zip).",
    )
    parser.add_argument(
        "--xml",
        default="quadropus.xml",
        help="MuJoCo XML file (default: quadropus.xml).",
    )
    parser.add_argument(
        "--action-mode",
        choices=("cpg", "delta", "absolute"),
        default="cpg",
        help="Must match the action_mode used when training the policy (default: cpg).",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic policy actions (default: true).",
    )
    parser.add_argument(
        "--no-randomize",
        action="store_true",
        help="Disable environment physics randomization.",
    )
    return parser.parse_args()


def main() -> None:
    if not sys.stdin.isatty():
        raise RuntimeError(
            "Keyboard control needs an interactive terminal. Run this script "
            "directly in a terminal rather than piping input into it."
        )

    args = parse_args()
    xml_path = Path(args.xml).expanduser().resolve()
    policy_path = Path(args.policy).expanduser().resolve()

    if not xml_path.is_file():
        raise FileNotFoundError(f"MuJoCo XML not found: {xml_path}")
    if not policy_path.is_file() and not Path(str(policy_path) + ".zip").is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {policy_path}")

    # The policy's observation/action dimensions and preprocessing must match
    # the environment settings used during training.
    env = QuadropusEnv(
        xml_path=str(xml_path),
        action_mode=args.action_mode,
        cmd_mode="forward",
        randomize=not args.no_randomize,
        render_mode=None,
    )

    try:
        model = PPO.load(str(policy_path), device="auto")
        obs, _ = env.reset()
        env.set_command(0.0)

        old_settings = termios.tcgetattr(sys.stdin.fileno())
        print("\nQuadropus policy running.")
        print("Controls: w/a/s/d = direction, r = reset, q = quit")
        print("Keep this terminal focused to send keyboard input.\n")

        try:
            tty.setcbreak(sys.stdin.fileno())

            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                while viewer.is_running():
                    key = read_key()

                    if key == "q":
                        break
                    elif key == "r":
                        obs, _ = env.reset()
                        env.set_command(0.0)
                    elif key in DIRECTIONS:
                        env.set_command(DIRECTIONS[key])

                    # One policy inference per environment control step.
                    action, _state = model.predict(
                        obs, deterministic=args.deterministic
                    )
                    obs, reward, terminated, truncated, info = env.step(action)

                    # Sync the interactive viewer with the state advanced by env.step().
                    obs, reward, terminated, truncated, info = env.step(action)

                    viewer.sync()

                    if terminated:
                        print("The robot reached a terminal condition.")

                    if truncated:
                        print("The episode time limit was reached.")

        finally:
            termios.tcsetattr(
                sys.stdin.fileno(), termios.TCSADRAIN, old_settings
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
