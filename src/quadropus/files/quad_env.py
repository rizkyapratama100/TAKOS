"""Gymnasium environment: the quadropus rolls/pushes itself across the floor in a commanded direction.

Task: every episode (or every --resample-seconds) a desired travel direction is drawn RELATIVE TO THE CURRENT HEADING
(0 deg = where the torso +x axis points now) and then stays FIXED IN THE WORLD. The policy sees it rotated into the body
frame (cx, cy), so if the body turns the command swings away from +x and the policy has to steer back (hold heading).
The reward is the WORLD speed along that direction (capped at max_speed), minus sideways speed, spinning, tilt and effort;
driving in circles therefore earns nothing.

Actions: action_mode "delta" (default) changes each of the 16 muscle commands by up to delta_max per control step (like
    winding a servo); "absolute" sets the 16 commands ([-1, 1] -> [0, 1]);
    "cpg" (use this for a continuous, repeating gait) = oscillator parameters, 3 per antagonist muscle pair (amplitude,
    bias, phase offset) plus one global frequency = 25 outputs. An internal phase clock drives every pair as
        s_pair = clip(bias + amplitude * sin(phase + phase_offset), -1, 1);  top = 0.5 + 0.5 s,  bottom = 0.5 - 0.5 s
    so the arms curl AND uncurl on every cycle by construction, and the policy only learns amplitudes, timing between the
    arms and the frequency (and may change them at any moment, i.e. it can still steer and react).
Observation (hardware-matched except where marked):
    gravity direction in the body frame (3)         <- IMU
    gyro (3)                                         <- IMU
    body velocity in the body frame, x y (2)         <- NEEDS wheel/visual odometry on hardware (--no-vel-obs removes it)
    direction command in the body frame (2)
    tendon lengths, normalised (n_muscles)           <- servo spool positions
    applied muscle commands (n_muscles)
    gait clock sin, cos (2)
"""
import gymnasium as gym
import numpy as np
import mujoco
from gymnasium import spaces

from reach_common import SlewLimiter

DEFAULT_WEIGHTS = dict(
    vel=10.0,         # + clip(speed along the command / max_speed, -1, 1)
    lateral=3.0,      # - min(sideways speed / max_speed, 1)
    yaw=0.3,          # - min(|yaw rate| rad/s, 2): do not spin
    tilt=2.0,         # - tilt angle in rad
    action_rate=0.05,  # - |change of applied commands|^2
    energy=0.02,      # - mean command^2
    fall=5.0,         # one-off penalty when the body tips over
)
CMD_MODES = ("forward", "cardinal", "random")


class QuadropusEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, xml_path="quadropus.xml", control_dt=0.02, episode_seconds=10.0, max_speed=0.05,
                 cmd_mode="forward", resample_seconds=None, action_mode="delta", delta_max=0.1,
                 servo_rpm=None, spool_radius=0.010, full_stroke=0.13, noise=1.0, latency=0,
                 randomize=True, vel_obs=True, phase_period=1.0, tilt_limit_deg=45.0,
                 base_drag=3.0, base_yaw_drag=0.1, cpg_fmin=0.3, cpg_fmax=2.0, cpg_filter=0.2, weights=None, render_mode=None, render_size=(480, 640)):
        super().__init__()
        assert cmd_mode in CMD_MODES and action_mode in ("delta", "absolute", "cpg")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.nu = m.nu
        self.dt = control_dt
        self.frame_skip = max(1, int(round(control_dt / m.opt.timestep)))
        self.max_steps = int(round(episode_seconds / control_dt))
        self.max_speed, self.cmd_mode = max_speed, cmd_mode
        self.resample_steps = int(round(resample_seconds / control_dt)) if resample_seconds else None
        self.action_mode, self.delta_max = action_mode, delta_max
        self.cpg_fmin, self.cpg_fmax, self.cpg_filter = cpg_fmin, cpg_fmax, cpg_filter
        self.noise, self.latency, self.randomize = noise, int(latency), randomize
        self.vel_obs, self.phase_period = vel_obs, phase_period
        self.tilt_limit = np.radians(tilt_limit_deg)
        self.w = dict(DEFAULT_WEIGHTS)
        for k, v in (weights or {}).items():
            if k not in self.w:
                raise KeyError(f"unknown reward weight '{k}', choose from {list(self.w)}")
            self.w[k] = float(v)
        self.render_mode, self.render_size, self._renderer = render_mode, render_size, None
        self.slew = SlewLimiter(servo_rpm, spool_radius, full_stroke, self.dt)

        # Wheel losses (rolling resistance, motor drag). WITHOUT this a perfectly frictionless base keeps its momentum
        # forever and the policy learns to give itself one push and coast. Free joint dofs 0-2 = x y z, 3-5 = rotation.
        assert m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
        m.dof_damping[0:3] = base_drag            # N s/m   (about 0.02 rolling resistance at 20 cm/s for 3.5 kg)
        m.dof_damping[3:6] = base_yaw_drag        # N m s/rad
        self.torso_id = m.body("torso").id
        self.arm_bodies = [i for i in range(m.nbody) if "_link" in m.body(i).name]
        self.arm_geoms = np.where(m.geom_contype == 2)[0]
        self._sd = {n: (m.sensor(n).adr[0], m.sensor(n).dim[0]) for n in ("body_gyro", "body_vel")}

        d0 = mujoco.MjData(m)
        mujoco.mj_forward(m, d0)
        self.ten_rest = d0.ten_length.copy()
        self.ten_span = m.actuator_lengthrange[:, 1] - m.actuator_lengthrange[:, 0]

        self._nom = dict(mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), damping=m.dof_damping.copy(),
                         stiff=m.jnt_stiffness.copy(), floss=m.dof_frictionloss.copy(),
                         gain=m.actuator_gainprm.copy(), bias=m.actuator_biasprm.copy(), fric=m.geom_friction.copy())

        # resting pose with zero commands, computed once and reused by every reset
        mujoco.mj_resetData(m, d0)
        for _ in range(int(2.0 / m.opt.timestep)):
            mujoco.mj_step(m, d0)
        self._qpos0, self._act0 = d0.qpos.copy(), d0.act.copy()

        n_obs = 3 + 3 + (2 if vel_obs else 0) + 2 + 2 * self.nu + 2
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        assert self.nu % 2 == 0, "muscles must come in top/bottom pairs"
        self.n_pairs = self.nu // 2
        n_act = 3 * self.n_pairs + 1 if action_mode == "cpg" else self.nu
        self.action_space = spaces.Box(-1.0, 1.0, (n_act,), np.float32)
        self.cpg_raw, self.theta = np.zeros(n_act), 0.0
        self.u_applied = np.zeros(self.nu)
        self.u_prev = np.zeros(self.nu)
        self.cmd_world = np.array([1.0, 0.0])
        self.step_count, self.progress = 0, 0.0

    # ------------------------------------------------------------------------------------------ helpers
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
        m.geom_friction[self.arm_geoms, 0] = n["fric"][self.arm_geoms, 0] * rng.uniform(0.6, 1.4)
        f = rng.uniform(0.85, 1.15, size=m.nu)
        m.actuator_gainprm[:], m.actuator_biasprm[:] = n["gain"], n["bias"]
        m.actuator_gainprm[:, 2] = n["gain"][:, 2] * f
        m.actuator_biasprm[:, 2] = n["bias"][:, 2] * f

    def _restore_physics(self):
        m, n = self.model, self._nom
        m.body_mass[:], m.body_inertia[:], m.dof_damping[:] = n["mass"], n["inertia"], n["damping"]
        m.jnt_stiffness[:], m.dof_frictionloss[:], m.geom_friction[:] = n["stiff"], n["floss"], n["fric"]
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
        """Direction relative to the CURRENT heading (0 = torso +x, 90 = torso +y), then fixed in the world."""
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
        o = [grav + rng.normal(0, 0.02 * s, 3), gyro + self.gyro_bias + rng.normal(0, 0.03 * s, 3)]
        if self.vel_obs:
            o.append((vel_b[:2] + rng.normal(0, 0.003 * s, 2)) / self.max_speed)
        o.append(R[:2, :2].T @ self.cmd_world)       # command seen from the body
        ten = (self.data.ten_length - self.ten_rest) / self.ten_span
        o.append(ten + rng.normal(0, 0.01 * s, self.nu))
        o.append(self.u_applied)
        ph = self.theta if self.action_mode == "cpg" else 2 * np.pi * self.step_count * self.dt / self.phase_period
        o.append([np.sin(ph), np.cos(ph)])
        return np.concatenate(o).astype(np.float32)

    # ------------------------------------------------------------------------------------------ gym API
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
        self.u_applied, self.u_prev = np.zeros(self.nu), np.zeros(self.nu)
        self._cmd_buf = [np.zeros(self.nu)] * (self.latency + 1)
        self.gyro_bias = self.np_random.normal(0, 0.02 * self.noise, 3)
        for _ in range(10):                       # let the (randomised) arms settle onto the floor
            self._physics(self.u_applied)
        self._new_command()
        self.cpg_raw = np.zeros(self.action_space.shape[0])
        self.theta = float(self.np_random.uniform(0, 2 * np.pi))
        self.step_count, self.progress = 0, 0.0
        self._x0 = self.data.xpos[self.torso_id].copy()
        return self.observe(), {"cmd_world": self.cmd_world.copy()}

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        if self.action_mode == "cpg":
            self.cpg_raw += self.cpg_filter * (a - self.cpg_raw)        # smooth parameter changes
            p, n = self.cpg_raw, self.n_pairs
            freq = self.cpg_fmin + 0.5 * (p[-1] + 1.0) * (self.cpg_fmax - self.cpg_fmin)
            self.theta = (self.theta + 2 * np.pi * freq * self.dt) % (2 * np.pi)
            amp, bias, off = 0.5 * (p[:n] + 1.0), 0.5 * p[n:2 * n], np.pi * p[2 * n:3 * n]
            s_pair = np.clip(bias + amp * np.sin(self.theta + off), -1.0, 1.0)
            u_cmd = np.empty(self.nu)
            u_cmd[0::2], u_cmd[1::2] = 0.5 + 0.5 * s_pair, 0.5 - 0.5 * s_pair
        elif self.action_mode == "delta":
            u_cmd = np.clip(self.u_applied + a * self.delta_max, 0.0, 1.0)
        else:
            u_cmd = (a + 1.0) * 0.5
        self.u_prev = self.u_applied.copy()
        self.u_applied = self.slew(u_cmd, self.u_applied)
        self._cmd_buf.append(self.u_applied.copy())
        self._cmd_buf = self._cmd_buf[-(self.latency + 1):]
        self._physics(self._cmd_buf[0])
        self.step_count += 1
        if self.resample_steps and self.step_count % self.resample_steps == 0:
            self._new_command()

        R, grav, gyro, vel_b, vel_w = self._body_state()
        v_par = float(vel_w[:2] @ self.cmd_world)
        v_perp = float(abs(vel_w[0] * self.cmd_world[1] - vel_w[1] * self.cmd_world[0]))
        tilt = float(np.arccos(np.clip(-grav[2], -1, 1)))
        self.progress += v_par * self.dt

        w, vm = self.w, self.max_speed
        reward = (w["vel"] * np.clip(v_par / vm, -1, 1)
                  - w["lateral"] * min(v_perp / vm, 1.0)
                  - w["yaw"] * min(abs(gyro[2]), 2.0)
                  - w["tilt"] * tilt
                  - w["action_rate"] * float(np.sum((self.u_applied - self.u_prev) ** 2))
                  - w["energy"] * float(np.mean(self.u_applied ** 2)))
        fell = tilt > self.tilt_limit
        bad = not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
        if fell:
            reward -= w["fall"]
        terminated = bool(fell or bad)
        truncated = self.step_count >= self.max_steps
        info = {"progress": self.progress, "speed_par": v_par, "speed_perp": v_perp, "tilt_deg": np.degrees(tilt),
                "fell": bool(fell), "yaw_rate": float(gyro[2]), "pos": self.data.xpos[self.torso_id][:2].copy(),
                "cmd_world": self.cmd_world.copy(), "heading_deg": float(np.degrees(self._heading()))}
        if bad:
            mujoco.mj_resetData(self.model, self.data)
            return np.zeros(self.observation_space.shape, np.float32), -10.0, True, truncated, info
        return self._obs(R, grav, gyro, vel_b), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------------------------------ rendering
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
    keys = ["control_dt", "episode_seconds", "max_speed", "cmd_mode", "resample_seconds", "action_mode", "delta_max",
            "servo_rpm", "spool_radius", "full_stroke", "noise", "latency", "randomize", "vel_obs", "phase_period",
            "tilt_limit_deg", "base_drag", "base_yaw_drag", "cpg_fmin", "cpg_fmax", "cpg_filter", "weights"]
    return {k: cfg[k] for k in keys if k in cfg}
