#!/usr/bin/env python3
"""Pre-flight checks for quadropus.xml.  Run before building any training on it.

  python check_quadropus.py --xml quadropus.xml            # all checks (the gait scan takes a minute or two)
  python check_quadropus.py --xml quadropus.xml --skip-gait
  python check_quadropus.py --xml quadropus.xml --png quad.png     # also renders rest/actuated pictures

1. structure: counts, masses, sensors, torso rests on the wheels (height, tilt)
2. frictionless base: with the arms NOT touching the floor the whole system keeps its momentum (should be ~100 %);
   with the arms on the floor they drag (shows the arms do grip)
3. all four arms respond identically (tip position in each arm's own mount frame, each muscle alone)
4. simulation speed
5. open-loop gait scan: sine-wave muscle commands; does ANY simple gait move the body? (like gait_test.py for the crawler)
"""
import argparse
import itertools
import time

import mujoco
import numpy as np


def settle(m, d, seconds=3.0):
    mujoco.mj_resetData(m, d)
    d.ctrl[:] = 0
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)


def yaw_of(quat):
    w, x, y, z = quat
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", default="quadropus.xml")
    ap.add_argument("--skip-gait", action="store_true")
    ap.add_argument("--gait-seconds", type=float, default=8.0)
    ap.add_argument("--png", default=None)
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.xml)
    d = mujoco.MjData(m)
    torso = m.body("torso").id
    n_arms = sum(1 for i in range(m.nbody) if m.body(i).name.endswith("_mount"))
    per_arm = m.nu // n_arms

    print("== 1. structure ==")
    arm_mass = [m.body_subtreemass[m.body(f"a{i}_mount").id] for i in range(1, n_arms + 1)]
    print(f"arms {n_arms}, muscles {m.nu} ({per_arm} per arm), hinge joints {m.njnt - 1}, sensors {m.nsensor}, "
          f"timestep {m.opt.timestep * 1000:g} ms")
    print(f"mass: total {m.body_mass.sum():.2f} kg = torso+wheels {m.body_subtreemass[torso] - sum(arm_mass):.2f} + arms {arm_mass[0]:.2f} each")
    settle(m, d, 3.0)
    q = d.xquat[torso]
    tilt = np.degrees(2 * np.arcsin(np.clip(np.hypot(q[1], q[2]), 0, 1)))
    print(f"after 3 s at rest: torso height {d.xpos[torso][2]:.3f} m, tilt {tilt:.2f} deg, "
          f"|drift| {np.linalg.norm(d.xpos[torso][:2]) * 100:.2f} cm, contacts {d.ncon}, finite {bool(np.all(np.isfinite(d.qpos)))}")

    print("\n== 2. frictionless base (momentum test, initial speed 0.30 m/s along x) ==")
    for label, arms_collide in (("arms lifted off the floor", False), ("arms on the floor", True)):
        m2 = mujoco.MjModel.from_xml_path(args.xml)
        d2 = mujoco.MjData(m2)
        if not arms_collide:      # arm geoms stop colliding with the floor (test only)
            arm_geoms = [g for g in range(m2.ngeom) if m2.geom_contype[g] == 2]
            m2.geom_contype[arm_geoms] = 0
        settle(m2, d2, 1.5 if arms_collide else 0.2)
        # give the WHOLE system 0.3 m/s along x (all free-joint + arm dofs share the base velocity)
        d2.qvel[0] = 0.30
        mujoco.mj_forward(m2, d2)
        mujoco.mj_subtreeVel(m2, d2)
        p0 = d2.subtree_linvel[0][0]
        for _ in range(2000):
            mujoco.mj_step(m2, d2)
        mujoco.mj_subtreeVel(m2, d2)
        p1 = d2.subtree_linvel[0][0]
        print(f"  {label:26s}: centre-of-mass speed {p0:.3f} -> {p1:.3f} m/s after 2 s  ({100 * p1 / max(p0, 1e-9):.0f} % kept)")
    print("  (expect ~100 % with arms lifted = the base really is frictionless; clearly less with arms down = the arms grip)")

    print("\n== 3. are the four arms identical? (each muscle alone at full command, 2 s) ==")
    names = [m.actuator(i).name for i in range(m.nu)]
    worst, worst_out = 0.0, 0.0
    for j in range(per_arm):
        tips_local = []
        for a in range(1, n_arms + 1):
            settle(m, d, 1.0)
            d.ctrl[:] = 0
            d.ctrl[m.actuator(f"a{a}_m{j}").id] = 1.0
            for _ in range(2000):
                mujoco.mj_step(m, d)
            mujoco.mj_kinematics(m, d)
            mount = m.body(f"a{a}_mount").id
            R = d.xmat[mount].reshape(3, 3)
            tips_local.append(R.T @ (d.site_xpos[m.site(f"a{a}_tip").id] - d.xpos[mount]))
        tips_local = np.array(tips_local)
        spread = np.max(np.linalg.norm(tips_local - tips_local[0], axis=1))
        out_of_plane = np.max(np.abs(tips_local[:, 1]))
        worst, worst_out = max(worst, spread), max(worst_out, out_of_plane)
        t0 = tips_local[0]
        print(f"  m{j}: tip in arm frame (forward, sideways, up) = ({t0[0]:+.3f}, {t0[1]:+.3f}, {t0[2]:+.3f}) m   "
              f"arm-to-arm spread {spread * 100:.2f} cm")
    print(f"  worst arm-to-arm spread {worst * 100:.2f} cm; worst out-of-plane (sideways) motion {worst_out * 100:.2f} cm")

    print("\n== 4. speed ==")
    settle(m, d, 1.0)
    t = time.time()
    for _ in range(3000):
        d.ctrl[:] = np.random.rand(m.nu)
        mujoco.mj_step(m, d)
    sps = 3000 / (time.time() - t)
    print(f"  {sps:,.0f} physics steps/s on one core = {sps * m.opt.timestep:.1f}x real time "
          f"(a 20 ms control step costs about {20 / sps * 1000:.0f} ms)")

    if args.png:
        import imageio
        r = mujoco.Renderer(m, 540, 720)
        settle(m, d, 2.0)
        imgs = []
        for cam in ("iso", "top"):
            r.update_scene(d, camera=cam)
            imgs.append(r.render())
        imageio.imwrite(args.png, np.concatenate(imgs, axis=1))
        print("  picture ->", args.png)

    if args.skip_gait:
        return
    print(f"\n== 5. open-loop gait scan ({args.gait_seconds:.0f} s each) ==")
    dt_ctrl = 0.02
    steps_per = int(dt_ctrl / m.opt.timestep)

    def u_arm(phase, psi, amp=1.0):
        """proximal (m0 top, m1 bottom) and distal (m2, m3) antagonist pairs driven by sine waves"""
        s_p, s_d = np.sin(phase), np.sin(phase + psi)
        out = [0.5 + 0.5 * amp * s_p, 0.5 - 0.5 * amp * s_p]
        if per_arm >= 4:
            out += [0.5 + 0.5 * amp * s_d, 0.5 - 0.5 * amp * s_d]
        return out

    patterns = {
        "arms 1+3 alternate (x axis)": lambda a: {1: 0.0, 3: np.pi}.get(a),
        "arms 2+4 alternate (y axis)": lambda a: {2: 0.0, 4: np.pi}.get(a),
        "all four, 90 deg apart": lambda a: (a - 1) * np.pi / 2,
    }
    results = []
    for (pname, pf), freq, psi_deg in itertools.product(patterns.items(), (0.5, 1.0, 2.0), (0, 90, 180, 270)):
        settle(m, d, 2.0)
        p0, yaw0 = d.xpos[torso][:2].copy(), yaw_of(d.xquat[torso])
        n = int(args.gait_seconds / dt_ctrl)
        for k in range(n):
            ph = 2 * np.pi * freq * k * dt_ctrl
            u = np.zeros(m.nu)
            for a in range(1, n_arms + 1):
                off = pf(a)
                if off is None:
                    continue
                u[(a - 1) * per_arm:a * per_arm] = u_arm(ph + off, np.radians(psi_deg))
            d.ctrl[:] = u
            for _ in range(steps_per):
                mujoco.mj_step(m, d)
        dp = d.xpos[torso][:2] - p0
        dyaw = (yaw_of(d.xquat[torso]) - yaw0 + 180) % 360 - 180
        ok = np.all(np.isfinite(d.qpos))
        results.append((np.linalg.norm(dp), dp, dyaw, pname, freq, psi_deg, ok))
    results.sort(key=lambda r: -r[0])
    print("  best gaits (displacement of the torso over the run):")
    for dist, dp, dyaw, pname, freq, psi, ok in results[:6]:
        print(f"    {dist * 100:6.1f} cm  (dx {dp[0] * 100:+6.1f}, dy {dp[1] * 100:+6.1f})  turn {dyaw:+6.1f} deg   "
              f"{pname}, {freq} Hz, distal phase {psi} deg" + ("" if ok else "  [UNSTABLE]"))
    best = results[0][0]
    print(f"  best speed {best / args.gait_seconds * 100:.1f} cm/s.  "
          + ("A hand-made gait moves the body: learning has something to build on."
             if best > 0.10 else
             "NOTHING moved the body more than 10 cm: with these parameters the arms are probably too heavy/weak "
             "for the friction. Try make_quadropus_xml.py --density 1500 (lighter arms) or --arm-friction 2."))


if __name__ == "__main__":
    main()
