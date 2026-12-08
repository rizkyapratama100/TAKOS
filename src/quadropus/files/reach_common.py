"""Pieces shared by the simulation environment and (later) the real robot runner.

Keeping the observation construction in ONE place guarantees the policy sees exactly the same kind of numbers
in simulation and on the Raspberry Pi. Only numpy is needed here, so this file also runs on the Pi.

Observation layout (8 + 2*n_muscles numbers; hardware-matched: only what the webcam and the servos provide)
    0:2    tip position  (x, z) relative to the arm root, divided by ARM_LENGTH        <- webcam
    2:4    target position (x, z) relative to the arm root, divided by ARM_LENGTH      <- webcam
    4:6    target - tip, divided by ARM_LENGTH                                         <- derived
    6:8    tip velocity (x, z), filtered, in m/s                                       <- derived from webcam
    8:8+n  tendon lengths, normalised: (length - rest) / span                          <- servo spool positions
    8+n:   commands actually applied to the servos (0..1)                              <- known to the controller
"""
import numpy as np

ARM_LENGTH = 0.46          # m, root to tip when straight (24 links); only used to scale observations


def obs_dim(n_muscles):
    return 8 + 2 * n_muscles


class TipVelocityFilter:
    """Exponentially smoothed finite-difference velocity of the tip as seen by the camera."""

    def __init__(self, dt, alpha=0.3):
        self.dt, self.alpha = dt, alpha
        self.prev, self.v = None, np.zeros(2)

    def reset(self, tip_xz):
        self.prev, self.v = np.asarray(tip_xz, float).copy(), np.zeros(2)

    def update(self, tip_xz):
        tip_xz = np.asarray(tip_xz, float)
        raw = (tip_xz - self.prev) / self.dt
        self.v = (1 - self.alpha) * self.v + self.alpha * raw
        self.prev = tip_xz.copy()
        return self.v.copy()


class SlewLimiter:
    """Servo speed limit: the command can change by at most `max_delta` per control step.

    max_delta = (rpm * 2*pi/60 * spool_radius * dt) / full_stroke
    (tendon speed = motor rad/s x spool radius; full_stroke = tendon travel for command 0 -> 1)
    """

    def __init__(self, rpm=None, spool_radius=0.010, full_stroke=0.13, dt=0.02):
        if rpm is None or rpm <= 0:
            self.max_delta = None
        else:
            self.max_delta = rpm * 2 * np.pi / 60.0 * spool_radius * dt / full_stroke

    def __call__(self, target, current):
        if self.max_delta is None:
            return np.asarray(target, float).copy()
        return np.asarray(current, float) + np.clip(np.asarray(target, float) - current, -self.max_delta, self.max_delta)


def make_observation(tip_xz, target_xz, tip_vel_xz, tendon_norm, u_applied):
    """All positions are relative to the arm root (x forward, z up), in metres."""
    tip = np.asarray(tip_xz, float) / ARM_LENGTH
    tgt = np.asarray(target_xz, float) / ARM_LENGTH
    obs = np.concatenate([tip, tgt, tgt - tip, np.asarray(tip_vel_xz, float),
                          np.asarray(tendon_norm, float), np.asarray(u_applied, float)])
    return obs.astype(np.float32)


def action_to_command(action):
    """Policy output in [-1, 1] -> servo/muscle command in [0, 1]."""
    return (np.clip(np.asarray(action, float), -1.0, 1.0) + 1.0) * 0.5
