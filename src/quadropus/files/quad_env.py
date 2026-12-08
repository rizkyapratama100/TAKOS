"""Gymnasium environment for a MuJoCo quadropus.

The commanded travel direction is sampled relative to the torso heading and then
held fixed in world coordinates. The policy observes that direction in body
coordinates.

Action modes:
  delta:   incremental changes to actuator commands (nu actions)
  absolute: direct actuator commands (nu actions)
  cpg:     oscillator parameters (3 per antagonist pair plus frequency)

For continuous locomotion, train a NEW policy with action_mode="cpg". A policy
trained with delta/absolute actions is not compatible with the CPG action space.
"""
import gymnasium as gym
import numpy as np
import mujoco
from gymnasium import spaces

from reach_common import SlewLimiter

DEFAULT_WEIGHTS = dict(
    vel=10.0,
    lateral=3.0,
    yaw=0.3,
    tilt=2.0,
    action_rate=0.05,
    energy=0.02,
    fall=5.0,
)
CMD_MODES = ("forward", "cardinal", "random")


class QuadropusEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self, xml_path="quadropus.xml", control_dt=0.02, episode_seconds=10.0,
        max_speed=0.05, cmd_mode="random", resample_seconds=None,
        action_mode="cpg", delta_max=0.1, servo_rpm=None,
        spool_radius=0.010, full_stroke=0.13, noise=1.0, latency=0,
        randomize=True, vel_obs=True, phase_period=1.0,
        tilt_limit_deg=45.0, base_drag=3.0, base_yaw_drag=0.1,
        cpg_fmin=0.3, cpg_fmax=2.0, cpg_filter=0.2,
        cpg_min_amplitude=0.20, weights=None, render_mode=None,
        render_size=(480, 640),
    ):
        super().__init__()
        if cmd_mode not in CMD_MODES:
            raise ValueError(f"cmd_mode must be one of {CMD_MODES}")
        if action_mode not in ("delta", "absolute", "cpg"):
            raise ValueError("action_mode must be 'delta', 'absolute', or 'cpg'")
        if control_dt <= 0 or episode_seconds <= 0 or max_speed <= 0:
            raise ValueError("control_dt, episode_seconds, and max_speed must be positive")
        if not (0.0 <= cpg_min_amplitude <= 1.0):
            raise ValueError("cpg_min_amplitude must be between 0 and 1")
        if not (0.0 < cpg_filter <= 1.0):
            raise ValueError("cpg_filter must be in (0, 1]")
        if cpg_fmin <= 0 or cpg_fmax < cpg_fmin:
            raise ValueError("CPG frequencies must satisfy 0 < cpg_fmin <= cpg_fmax")

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.nu = m.nu
        if self.nu == 0 or self.nu % 2:
            raise ValueError(f"Expected a positive even number of paired actuators; model has nu={self.nu}")
        self.dt = float(control_dt)
        self.frame_skip = max(1, int(round(control_dt / m.opt.timestep)))
        self.max_steps = int(round(episode_seconds / control_dt))
        self.max_speed, self.cmd_mode = float(max_speed), cmd_mode
        self.resample_steps = int(round(resample_seconds / control_dt)) if resample_seconds else None
        self.action_mode = action_mode
        self.delta_max = np.asarray(delta_max, dtype=np.float32)
        if self.delta_max.ndim > 0 and self.delta_max.shape not in ((self.nu,),):
            raise ValueError(f"delta_max must be a scalar or shape ({self.nu},), got {self.delta_max.shape}")
        self.cpg_fmin, self.cpg_fmax = float(cpg_fmin), float(cpg_fmax)
        self.cpg_filter = float(cpg_filter)
        self.cpg_min_amplitude = float(cpg_min_amplitude)
        self.noise, self.latency, self.randomize = float(noise), int(latency), bool(randomize)
        if self.latency < 0:
            raise ValueError("latency cannot be negative")
        self.vel_obs, self.phase_period = bool(vel_obs), float(phase_period)
        self.tilt_limit = np.radians(tilt_limit_deg)
        self.w = dict(DEFAULT_WEIGHTS)
        for k, v in (weights or {}).items():
            if k not in self.w:
                raise KeyError(f"unknown reward weight '{k}', choose from {list(self.w)}")
            self.w[k] = float(v)
        self.render_mode, self.render_size, self._renderer = render_mode, render_size, None
        self.slew = SlewLimiter(servo_rpm, spool_radius, full_stroke, self.dt)

        # Translational and yaw damping model rolling losses.
        if m.njnt == 0 or m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("The first MuJoCo joint must be the torso free joint")
        m.dof_damping[0:3] = base_drag
        m.dof_damping[3:6] = base_yaw_drag
        self.torso_id = m.body("torso").id
        self.arm_bodies = [i for i in range(m.nbody) if "_link" in m.body(i).name]
        self.arm_geoms = np.where(m.geom_contype == 2)[0]
        self._sd = {n: (m.sensor(n).adr[0], m.sensor(n).dim[0])
                    for n in ("body_gyro", "body_vel")}

        d0 = mujoco.MjData(m)
        mujoco.mj_forward(m, d0)
        self.ten_rest = d0.ten_length.copy()
        self.ten_span = m.actuator_lengthrange[:, 1] - m.actuator_lengthrange[:, 0]
        self.ten_span = np.where(np.abs(self.ten_span) < 1e-8, 1.0, self.ten_span)

        self._nom = dict(
            mass=m.body_mass.copy(), inertia=m.body_inertia.copy(),
            damping=m.dof_damping.copy(), stiff=m.jnt_stiffness.copy(),
            floss=m.dof_frictionloss.copy(), gain=m.actuator_gainprm.copy(),
            bias=m.actuator_biasprm.copy(), fric=m.geom_friction.copy(),
        )

        # Resting pose with zero commands, computed once and reused by reset().
        mujoco.mj_resetData(m, d0)
        for _ in range(int(2.0 / m.opt.timestep)):
            mujoco.mj_step(m, d0)
        self._qpos0, self._act0 = d0.qpos.copy(), d0.act.copy()

        self.n_pairs = self.nu // 2
        n_obs = 3 + 3 + (2 if self.vel_obs else 0) + 2 + 2 * self.nu + 2
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        n_act = 3 * self.n_pairs + 1 if action_mode == "cpg" else self.nu
        self.action_space = spaces.Box(-1.0, 1.0, (n_act,), np.float32)
        self.cpg_raw = np.zeros(n_act, dtype=np.float32)
        self.theta = 0.0
        self.u_applied = np.zeros(self.nu, dtype=np.float32)
        self.u_prev = np.zeros(self.nu, dtype=np.float32)
        self.cmd_world = np.array([1.0, 0.0])
        self.step_count, self.progress = 0, 0.0

    def _randomise_physics(self):
        m, n, rng = self.model, self._nom, self.np_random
        m.body_mass[:], m.body_inertia[:] = n["mass"], n["inertia"]
        k_arm, k_torso = rng.uniform(0.85, 1.15), rng.uniform(0.8, 1.2)
        for b, k in [(b, k_arm) for b in self.arm_bodies] + [(self.torso_id, k_torso)]:
            m.body_mass[b] = n["mass"][b] * k
            m.body_inertia[b] = n["inertia"][b] * k
        m.dof_damping[:] = n["damping"] * rng.uniform(0.7, 1.3)
        m.jnt_stiffness[:] = n["stiff"] * rng.uniform(0.7, 1.3)
        m.dof_frictionloss[:] = n["floss"] * rng.uniform(0.5, 1.5)
        m.geom_friction[:] = n["fric"]
        self.model.geom_friction[self.arm_geoms, 0] = (
            n["fric"][self.arm_geoms, 0] * rng.uniform(0.6, 1.4)
        )
        f = rng.uniform(0.85, 1.15, size=m.nu)
        m.actuator_gainprm[:], m.actuator_biasprm[:] = n["gain"], n["bias"]
        m.actuator_gainprm[:, 2] = n["gain"][:, 2] * f
        m.actuator_biasprm[:, 2] = n["bias"][:, 2] * f

    def _restore_physics(self):
        m, n = self.model, self._nom
        m.body_mass[:], m.body_inertia[:], m.dof_damping[:] = n["mass"], n["inertia"], n["damping"]
        m.jnt_stiffness[:], m.dof_frictionloss[:] = n["stiff"], n["floss"]
        m.geom_friction[:] = n["fric"]
        m.actuator_gainprm[:], m.actuator_biasprm[:] = n["gain"], n["bias"]

    def _heading(self):
        R = self.data.xmat[self.torso_id].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _set_cmd_angle(self, ang):
        h = self._heading() + ang
        self.cmd_world = np.array([np.cos(h), np.sin(h)])

    def _new_command(self):
        if self.cmd_mode == "forward":
            ang = 0.0
        elif self.cmd_mode == "cardinal":
            ang = self.np_random.integers(4) * np.pi / 2
        else:
            ang = self.np_random.uniform(0, 2 * np.pi)
        self._set_cmd_angle(ang)

    def set_command(self, angle_deg):
        """Set direction relative to current heading; 0 is torso +x, 90 is torso +y."""
        self._set_cmd_angle(np.radians(angle_deg))

    def observe(self):
        R, grav, gyro, vel_b, _ = self._body_state()
        return self._obs(R, grav, gyro, vel_b)

    def _physics(self, u):
        self.data.ctrl[:] = u
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

    def _body_state(self):
        d = self.data
        R = d.xmat[self.torso_id].reshape(3, 3)
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        a, _ = self._sd["body_gyro"]
        gyro = d.sensordata[a:a + 3].copy()
        a, _ = self._sd["body_vel"]
        vel_w = d.sensordata[a:a + 3].copy()
        return R, grav, gyro, R.T @ vel_w, vel_w

    def _obs(self, R, grav, gyro, vel_b):
        rng, s = self.np_random, self.noise
        o = [
            grav + rng.normal(0, 0.02 * s, 3),
            gyro + self.gyro_bias + rng.normal(0, 0.03 * s, 3),
        ]
        if self.vel_obs:
            o.append((vel_b[:2] + rng.normal(0, 0.003 * s, 2)) / self.max_speed)
        o.append(R[:2, :2].T @ self.cmd_world)
        ten = (self.data.ten_length - self.ten_rest) / self.ten_span
        o.append(ten + rng.normal(0, 0.01 * s, self.nu))
        o.append(self.u_applied)
        ph = self.theta if self.action_mode == "cpg" else (
            2 * np.pi * self.step_count * self.dt / self.phase_period
        )
        o.append([np.sin(ph), np.cos(ph)])
        return np.concatenate(o).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self.randomize:
            self._randomise_physics()
        else:
            self._restore_physics()
        d = self.data
        d.qpos[:] = self._qpos0
        d.act[:] = self._act0
        yaw = self.np_random.uniform(-np.pi, np.pi)
        d.qpos[0:2] = 0.0
        d.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.u_applied = np.zeros(self.nu, dtype=np.float32)
        self.u_prev = np.zeros(self.nu, dtype=np.float32)
        self._cmd_buf = [np.zeros(self.nu, dtype=np.float32) for _ in range(self.latency + 1)]
        self.gyro_bias = self.np_random.normal(0, 0.02 * self.noise, 3)
        for _ in range(10):
            self._physics(self.u_applied)
        self._new_command()
        self.cpg_raw = np.zeros(self.action_space.shape[0], dtype=np.float32)
        self.theta = float(self.np_random.uniform(0, 2 * np.pi))
        self.step_count, self.progress = 0, 0.0
        self._x0 = self.data.xpos[self.torso_id].copy()
        return self.observe(), {"cmd_world": self.cmd_world.copy()}

    def _cpg_commands(self, action):
        # Smooth policy parameter changes, but ALWAYS advance the oscillator phase.
        self.cpg_raw += self.cpg_filter * (action - self.cpg_raw)
        p, n = self.cpg_raw, self.n_pairs
        freq = self.cpg_fmin + 0.5 * (float(p[-1]) + 1.0) * (self.cpg_fmax - self.cpg_fmin)

        # Critical fix: update self.theta itself. The old code assigned a typo
        # (self.thfeta), leaving self.theta frozen and the gait non-periodic.
        self.theta = (self.theta + 2.0 * np.pi * freq * self.dt) % (2.0 * np.pi)

        # Keep some minimum oscillation so the policy cannot completely turn off
        # the gait by setting all amplitudes to zero.
        amp = self.cpg_min_amplitude + (1.0 - self.cpg_min_amplitude) * (
            0.5 * (p[:n] + 1.0)
        )
        bias = 0.5 * p[n:2 * n]
        phase_offset = np.pi * p[2 * n:3 * n]
        s_pair = np.clip(
            bias + amp * np.sin(self.theta + phase_offset), -1.0, 1.0
        )
        u_cmd = np.empty(self.nu, dtype=np.float32)
        u_cmd[0::2] = 0.5 + 0.5 * s_pair
        u_cmd[1::2] = 0.5 - 0.5 * s_pair
        return u_cmd, freq

    def step(self, action):
        a = np.asarray(action, dtype=np.float32)
        if a.shape != self.action_space.shape:
            raise ValueError(
                f"Policy action has shape {a.shape}; environment expects "
                f"{self.action_space.shape}. Check that training and inference use "
                f"the same action_mode and environment configuration."
            )
        a = np.clip(np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)

        if self.action_mode == "cpg":
            u_cmd, cpg_freq = self._cpg_commands(a)
        elif self.action_mode == "delta":
            u_cmd = np.clip(self.u_applied + a * self.delta_max, 0.0, 1.0)
            cpg_freq = None
        else:
            u_cmd = (a + 1.0) * 0.5
            cpg_freq = None

        self.u_prev = self.u_applied.copy()
        self.u_applied = np.asarray(self.slew(u_cmd, self.u_applied), dtype=np.float32)
        self._cmd_buf.append(self.u_applied.copy())
        self._cmd_buf = self._cmd_buf[-(self.latency + 1):]
        self._physics(self._cmd_buf[0])
        self.step_count += 1

        if self.resample_steps and self.step_count % self.resample_steps == 0:
            self._new_command()

        R, grav, gyro, vel_b, vel_w = self._body_state()
        v_par = float(vel_w[:2] @ self.cmd_world)
        v_perp = float(abs(vel_w[0] * self.cmd_world[1] - vel_w[1] * self.cmd_world[0]))
        tilt = float(np.arccos(np.clip(-grav[2], -1.0, 1.0)))
        self.progress += v_par * self.dt

        w, vm = self.w, self.max_speed
        reward = (
            w["vel"] * np.clip(v_par / vm, -1.0, 1.0)
            - w["lateral"] * min(v_perp / vm, 1.0)
            - w["yaw"] * min(abs(float(gyro[2])), 2.0)
            - w["tilt"] * tilt
            - w["action_rate"] * float(np.sum((self.u_applied - self.u_prev) ** 2))
            - w["energy"] * float(np.mean(self.u_applied ** 2))
        )

        fell = tilt > self.tilt_limit
        bad = not (
            np.all(np.isfinite(self.data.qpos))
            and np.all(np.isfinite(self.data.qvel))
            and np.all(np.isfinite(self.data.ctrl))
        )
        if fell:
            reward -= w["fall"]
        terminated = bool(fell or bad)
        truncated = self.step_count >= self.max_steps
        info = {
            "progress": self.progress,
            "speed_par": v_par,
            "speed_perp": v_perp,
            "tilt_deg": float(np.degrees(tilt)),
            "fell": bool(fell),
            "yaw_rate": float(gyro[2]),
            "pos": self.data.xpos[self.torso_id][:2].copy(),
            "cmd_world": self.cmd_world.copy(),
            "heading_deg": float(np.degrees(self._heading())),
            "cpg_frequency": cpg_freq,
            "cpg_phase": float(self.theta),
        }
        if bad:
            mujoco.mj_resetData(self.model, self.data)
            return np.zeros(self.observation_space.shape, np.float32), -10.0, True, truncated, info
        return self._obs(R, grav, gyro, vel_b), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, *self.render_size)
            self._cam = mujoco.MjvCamera()
            self._cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self._cam.trackbodyid = self.torso_id
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 1.8, 135, -35
        self._renderer.update_scene(self.data, camera=self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def config_to_env_kwargs(cfg):
    keys = [
        "control_dt", "episode_seconds", "max_speed", "cmd_mode",
        "resample_seconds", "action_mode", "delta_max", "servo_rpm",
        "spool_radius", "full_stroke", "noise", "latency", "randomize",
        "vel_obs", "phase_period", "tilt_limit_deg", "base_drag",
        "base_yaw_drag", "cpg_fmin", "cpg_fmax", "cpg_filter",
        "cpg_min_amplitude", "weights",
    ]
    return {k: cfg[k] for k in keys if k in cfg}
