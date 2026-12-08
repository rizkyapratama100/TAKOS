#!/usr/bin/env python3
"""Build the 'quadropus' from your original tentacle XML (the original is never modified).

A square central body ("torso") rolls on the floor (wheels are simulated as frictionless contacts). Four copies of
your 24-link tentacle are mounted at the middle of each side, pointing outwards (+x, +y, -x, -y). Every arm bends in
its own VERTICAL plane (up/down, like the original arm), so the arms can push against the floor with friction
and drive the frictionless body along.

        arm 2 (+y)
           |
 arm 3 ----[torso]---- arm 1 (+x, "front")
           |
        arm 4 (-y)

Tendons: as in make_reach_xml.py, --segments S gives each arm 2*S tendons/muscles. (With one segment the arm has
a single bend variable; with 2 it can make an S-shape, which a push-and-reset stroke needs.)
Muscles per arm j=0..2S-1: seg0 top, seg0 bottom, seg1 top, seg1 bottom (proximal segment first).

Names (same convention as the octopus XML of this toolkit)
  bodies a<i>_link<k>, hinges a<i>_j<k>, tendon sites a<i>_s<k>_<1..4>, tendons a<i>_t<j>, muscles a<i>_m<j>,
  tip sites a<i>_tip, torso body 'torso' with free joint 'root'.
  sensors: body_quat, body_gyro, body_acc (IMU in the torso), body_pos / body_vel (simulation only),
           a<i>_t<j>_len (tendon length = servo spool position), a<i>_tip_pos (simulation only)

Floor friction trick: MuJoCo uses the MAXIMUM of the two geoms' friction coefficients, so the floor has zero friction,
the torso/wheels have zero friction (frictionless base = wheels), and ONLY the arm geoms carry friction (--arm-friction).

Usage
  python make_quadropus_xml.py --xml test_tentacle.xml --out quadropus.xml
"""
import argparse
import copy
import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

SEG_COLORS = ["0.95 0.30 0.30 1", "0.30 0.55 0.95 1", "0.95 0.75 0.20 1", "0.45 0.85 0.45 1"]
ARM_RGBA = ["0.85 0.35 0.35 1", "0.35 0.65 0.85 1", "0.85 0.7 0.3 1", "0.45 0.8 0.5 1"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", default="test_tentacle.xml", help="original single-tentacle XML")
    ap.add_argument("--out", default="quadropus.xml")
    ap.add_argument("--arms", type=int, default=4)
    ap.add_argument("--mount-angles", type=float, nargs="+", default=None,
                    help="arm directions in degrees, counter-clockwise from +x (default: evenly spaced from 0)")
    ap.add_argument("--segments", type=int, default=2, help="independently actuated segments per arm")
    ap.add_argument("--body-half", type=float, default=0.10, help="half side length of the square torso (m); "
                    "arms are mounted on the side faces at this distance from the centre")
    ap.add_argument("--body-half-height", type=float, default=0.04, help="half height of the torso box (m)")
    ap.add_argument("--body-mass", type=float, default=1.5, help="torso mass in kg (electronics, battery, wheels)")
    ap.add_argument("--root-height", type=float, default=0.05, help="height of the arm roots / torso centre above the floor")
    ap.add_argument("--wheel-radius", type=float, default=0.02)
    ap.add_argument("--wheel-offset", type=float, default=0.06, help="wheels sit at (+-offset, +-offset) under the torso")
    ap.add_argument("--arm-friction", type=float, default=1.0, help="sliding friction of the arm geoms against the floor")
    ap.add_argument("--density", type=float, default=None,
                    help="override arm density in kg/m3 (original file: 5000 -> 2.25 kg PER ARM, 9 kg for four!)")
    ap.add_argument("--force", type=float, default=None, help="override peak muscle force in N (original 75)")
    ap.add_argument("--joint-stiffness-scale", type=float, default=1.0)
    ap.add_argument("--arm-torso-collision", action="store_true",
                    help="let arm links collide with the torso box (off by default: arms can then curl through the body)")
    ap.add_argument("--timestep", type=float, default=None, help="override the simulation timestep (s); original 0.001")
    args = ap.parse_args()

    tree = ET.parse(args.xml)
    root = tree.getroot()
    root.set("model", "quadropus")
    if args.timestep:
        root.find("option").set("timestep", str(args.timestep))
    
    # ----------------------------------------------------------------- defaults: arm geoms carry the friction
    gd = root.find("default").find("geom")
    if args.density is not None:
        gd.set("density", str(args.density))
    gd.set("friction", f"{args.arm_friction:g} 0.005 0.0001")
    gd.set("contype", "2")
    gd.set("conaffinity", "4" if args.arm_torso_collision else "0")
    # collision bits: ground listens to 2 (arm) | 4 (torso) | 8 (wheels). arm-arm and arm-wheel never collide.

    wb = root.find("worldbody")
    ground = [g for g in wb.findall("geom") if g.get("name") == "ground"][0]
    ground.set("contype", "0")
    ground.set("conaffinity", "14")
    ground.set("condim", "1")
    ground.set("friction", "0 0 0")

    # ----------------------------------------------------------------- take the arm out of the original base
    old_base = [b for b in wb.findall("body") if b.get("name") == "crawl_base"][0]
    arm_proto = old_base.find("body")                      # link1 and everything below it
    wb.remove(old_base)
    n_links = sum(1 for _ in arm_proto.iter("body"))
    last = arm_proto
    while last.find("body") is not None:
        last = last.find("body")
    mesh_name = last.find("geom").get("mesh")
    scale = [float(m.get("scale").split()[0]) for m in root.find("asset").findall("mesh") if m.get("name") == mesh_name][0]
    tip_z = 45.951153 * scale

    old_t = root.find("tendon")
    proto_t = old_t.findall("spatial")[0]
    width, floss = proto_t.get("width", "0.0007"), proto_t.get("frictionloss", "0.1")
    force = args.force if args.force is not None else float(root.find("actuator").findall("muscle")[0].get("force", "75"))
    root.remove(old_t)
    root.remove(root.find("actuator"))

    # ----------------------------------------------------------------- torso, wheels, arms
    z0, b, hz = args.root_height, args.body_half, args.body_half_height
    torso = ET.SubElement(wb, "body", name="torso", pos=f"0 0 {z0}")
    ET.SubElement(torso, "freejoint", name="root")
    ET.SubElement(torso, "geom", name="torso_geom", type="box", size=f"{b} {b} {hz}", mass=str(args.body_mass),
                  contype="4", conaffinity="0", condim="1", friction="0 0 0", rgba="0.25 0.25 0.3 1")
    wz = args.wheel_radius - z0
    k = 0
    for sx in (1, -1):
        for sy in (1, -1):
            k += 1
            ET.SubElement(torso, "geom", name=f"wheel{k}", type="sphere", size=str(args.wheel_radius),
                          pos=f"{sx * args.wheel_offset} {sy * args.wheel_offset} {wz}", mass="0.05",
                          contype="8", conaffinity="0", condim="1", friction="0 0 0", rgba="0.1 0.1 0.1 1")
    ET.SubElement(torso, "site", name="imu", pos="0 0 0", size="0.006", rgba="1 1 0 1")

    A = args.arms
    angles = args.mount_angles or [360.0 * i / A for i in range(A)]
    assert len(angles) == A
    ends_per_arm = [round(n_links * (s + 1) / args.segments) for s in range(args.segments)]

    def rename(elem, prefix):
        for e in elem.iter():
            if e.get("name"):
                e.set("name", prefix + e.get("name"))

    for i, ang in enumerate(angles, start=1):
        th = math.radians(ang)
        mount = ET.SubElement(torso, "body", name=f"a{i}_mount",
                              pos=f"{b * math.cos(th):.6f} {b * math.sin(th):.6f} 0",
                              quat=f"{math.cos(th / 2):.9f} 0 0 {math.sin(th / 2):.9f}")
        arm = copy.deepcopy(arm_proto)
        rename(arm, f"a{i}_")
        for g in arm.iter("geom"):
            g.set("rgba", ARM_RGBA[(i - 1) % 4])
        # tip site on the last link
        a_last = arm
        while a_last.find("body") is not None:
            a_last = a_last.find("body")
        ET.SubElement(a_last, "site", name=f"a{i}_tip", pos=f"0 0 {tip_z:.9f}", size="0.004", rgba="1 0.2 0.2 1")
        mount.append(arm)

    if args.joint_stiffness_scale != 1.0:
        for j in root.iter("joint"):
            if j.get("stiffness") is not None:
                j.set("stiffness", f"{float(j.get('stiffness')) * args.joint_stiffness_scale:.9f}")

    # ----------------------------------------------------------------- tendons and muscles for every arm
    tendons = ET.SubElement(root, "tendon")
    actuators = ET.SubElement(root, "actuator")
    for i in range(1, A + 1):
        for s, end in enumerate(ends_per_arm):
            for side, (sa, sb) in (("top", (1, 2)), ("bot", (3, 4))):
                j = 2 * s + (0 if side == "top" else 1)
                t = ET.SubElement(tendons, "spatial", name=f"a{i}_t{j}", width=width, frictionloss=floss,
                                  rgba=SEG_COLORS[s % 4])
                for link in range(1, end + 1):
                    ET.SubElement(t, "site", site=f"a{i}_s{link}_{sa}")
                    ET.SubElement(t, "site", site=f"a{i}_s{link}_{sb}")
                ET.SubElement(actuators, "muscle", name=f"a{i}_m{j}", tendon=f"a{i}_t{j}", ctrllimited="true",
                              ctrlrange="0 1", force=f"{force:g}", lengthrange="0.01 1.0")

    # ----------------------------------------------------------------- sensors, cameras, excludes
    sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "framequat", name="body_quat", objtype="site", objname="imu")
    ET.SubElement(sensor, "gyro", name="body_gyro", site="imu")
    ET.SubElement(sensor, "accelerometer", name="body_acc", site="imu")
    ET.SubElement(sensor, "framepos", name="body_pos", objtype="site", objname="imu")
    ET.SubElement(sensor, "framelinvel", name="body_vel", objtype="site", objname="imu")
    for i in range(1, A + 1):
        for j in range(2 * args.segments):
            ET.SubElement(sensor, "tendonpos", name=f"a{i}_t{j}_len", tendon=f"a{i}_t{j}")
        ET.SubElement(sensor, "framepos", name=f"a{i}_tip_pos", objtype="site", objname=f"a{i}_tip")

    contact = ET.SubElement(root, "contact")
    for i in range(1, A + 1):
        ET.SubElement(contact, "exclude", body1="torso", body2=f"a{i}_link1")

    ET.SubElement(wb, "camera", name="iso", pos="1.05 -1.05 0.95", xyaxes="0.707 0.707 0 -0.35 0.35 0.87", fovy="45")
    ET.SubElement(wb, "camera", name="top", pos="0 0 1.9", xyaxes="1 0 0 0 1 0", fovy="45")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="1280", offheight="720")

    # ----------------------------------------------------------------- muscle length ranges from joint limits
    fd, tmp = tempfile.mkstemp(suffix=".xml", dir=os.path.dirname(os.path.abspath(args.out)) or ".")
    os.close(fd)
    ET.indent(tree, space="  ")
    tree.write(tmp, encoding="utf-8")
    m = mujoco.MjModel.from_xml_path(tmp)
    os.remove(tmp)
    d = mujoco.MjData(m)
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    lens = []
    for sign in (+1, -1):
        mujoco.mj_resetData(m, d)
        for j in hinges:
            d.qpos[m.jnt_qposadr[j]] = sign * m.jnt_range[j, 1]
        mujoco.mj_forward(m, d)
        lens.append(d.ten_length.copy())
    lo, hi = np.minimum(*lens), np.maximum(*lens)
    for idx, mu in enumerate(actuators.findall("muscle")):
        mu.set("lengthrange", f"{lo[idx]:.6f} {hi[idx]:.6f}")

    ET.indent(tree, space="  ")
    tree.write(args.out, encoding="utf-8")
    mm = mujoco.MjModel.from_xml_path(args.out)
    print(f"wrote {args.out}: {A} arms x {n_links} links, {args.segments} segment(s) per arm -> {mm.nu} muscles, "
          f"{len(hinges)} hinge joints, total mass {mm.body_mass.sum():.2f} kg, timestep {mm.opt.timestep * 1000:g} ms")
    print(f"  arm angles (deg, ccw from +x): {angles}; arm roots {b:.2f} m from the centre at height {z0:.2f} m")


if __name__ == "__main__":
    main()
