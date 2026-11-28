"""Scripted bolt_to_tray expert for the public Reality Check engine (privileged part and fixture poses + IK).

Run with the engine's venv: PYTHONPATH=reality-check-practice/engine MUJOCO_GL=egl python training/sim_expert.py --seeds 0-9
"""
import argparse

import mujoco
import numpy as np
from rc_engine.schema import JointDelta

FINGER_BELOW_TIP = 0.075  # grasp height: gripperframe site sits this far above the finger contact
MIN_TCP_Z = 0.105  # lower and the fingertips press on the table
CARRY_Z = 0.35
PAD_REACH = 0.1145  # pad bottoms below the gripperframe site, fingers open
WASHER_PAD_Z = 0.0015
MAX_STEP = 0.05
TCP_STEP = 0.012  # m per 50 ms step
YAW_STEP = 0.04  # rad per step


def _rz(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Expert:
    def __init__(self, env):
        self.env, self.m = env, env.model
        self.scratch = mujoco.MjData(self.m)
        self.jacp, self.jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        self.pads = [self.m.geom(n).id for n in ("gripper/left_pad1", "gripper/right_pad1")]

    def pad_bottom(self):
        d = self.env.data
        return min(d.geom_xpos[g][2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ self.m.geom_size[g] for g in self.pads)

    def ik(self, q0, pos, rot, iters=30):
        d, q = self.scratch, np.array(q0, dtype=float)
        d.qpos[:] = self.env.data.qpos
        for _ in range(iters):
            d.qpos[:6] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            cur_p, cur_r = d.site_xpos[self.env.tip], d.site_xmat[self.env.tip].reshape(3, 3)
            e = np.concatenate([pos - cur_p, 0.5 * sum(np.cross(cur_r[:, i], rot[:, i]) for i in range(3))])
            if np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) < 5e-3:
                break
            mujoco.mj_jacSite(self.m, d, self.jacp, self.jacr, self.env.tip)
            j = np.vstack([self.jacp[:, :6], self.jacr[:, :6]])
            q += j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), e)
        return q

    def plan(self):
        """Waypoints (tcp_pos, yaw, gripper, hold_steps) for the current episode."""
        env = self.env
        name = env.task.parts[0].name
        pos, rot = env.part_pose(name)
        part = env._parts[name].part
        if part.shape == "bolt":
            bp = env.bolt_points(name)
            axis = bp["axis"]
            if abs(axis[2]) > 0.95:  # standing on its head: grip the shank 3 cm below the tip
                grasp = bp["tip"] - np.array([0, 0, 0.03])
                yaw = 0.0
            else:  # lying or leaning: grip mid-shank, fingers across the shank
                grasp = 0.5 * (bp["under_head"] + bp["tip"])
                yaw = np.arctan2(axis[1], axis[0])  # site y (closing) perpendicular to the axis
        else:  # washer: pads on the table either side of it, kept there while they close
            grasp, yaw = pos.copy(), 0.0
            grasp_tcp = np.array([grasp[0], grasp[1], PAD_REACH + WASHER_PAD_Z])
            return self._pick_place(grasp_tcp, yaw, press=True)
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
        grasp_tcp = grasp + np.array([0, 0, FINGER_BELOW_TIP])
        grasp_tcp[2] = max(grasp_tcp[2], MIN_TCP_Z)
        return self._pick_place(grasp_tcp, yaw)

    def _pick_place(self, grasp_tcp, yaw, press=False):
        env = self.env
        tray = env.seats["tray"]
        above = np.array([grasp_tcp[0], grasp_tcp[1], grasp_tcp[2] + 0.15])
        lift = np.array([grasp_tcp[0], grasp_tcp[1], CARRY_Z])
        over = np.array([tray.xy[0], tray.xy[1], CARRY_Z])
        drop = np.array([tray.xy[0], tray.xy[1], tray.top_z + 0.2])
        # carry the gripper's x (a lying bolt's axis) along the tray's long side, the nearer way round
        long_side = tray.yaw + np.pi / 2
        dyaw = yaw + ((long_side - yaw + np.pi / 2) % np.pi - np.pi / 2)
        return [
            (above, yaw, 1.0, 0, False), (grasp_tcp, yaw, 1.0, 5, False), (grasp_tcp, yaw, 0.0, 18, press),
            (lift, yaw, 0.0, 0, False), (over, dyaw, 0.0, 0, False), (drop, dyaw, 0.0, 3, False),
            (drop, dyaw, 1.0, 30, False),
        ]

    def run(self, seed, record=None, max_steps=1200):
        env = self.env
        obs = env.reset(seed)
        r0 = env.data.site_xmat[env.tip].reshape(3, 3).copy()
        q_des = np.array(env.target)
        tcp = env.data.site_xpos[env.tip].copy()
        grip, steps, res, cur_yaw = 1.0, 0, None, 0.0
        for goal, yaw, g, hold, press in self.plan():
            n = max(1, int(np.ceil(np.linalg.norm(goal - tcp) / TCP_STEP)), int(np.ceil(abs(yaw - cur_yaw) / YAW_STEP)))
            path = [tcp + (goal - tcp) * (i + 1) / n for i in range(n)] + [goal] * hold
            yaws = [cur_yaw + (yaw - cur_yaw) * min(i + 1, n) / n for i in range(len(path))]
            for i, p in enumerate(path):
                rot = _rz(yaws[i]) @ r0
                if press and i >= n:  # hold the pads' bottoms just above the table as the fingers swing up
                    p = goal.copy()
                    p[2] = env.data.site_xpos[env.tip][2] - (self.pad_bottom() - WASHER_PAD_Z)
                q_des = self.ik(q_des, p, rot)
                delta = np.clip(q_des - env.target, -MAX_STEP, MAX_STEP)
                if i >= n:
                    grip = g
                act = _joint_delta(delta, grip)
                if record is not None:
                    record.append({"obs": obs, "gripper": grip})
                res = env.step(act)
                if record is not None:
                    record[-1]["target"] = np.array(env.target)
                obs, steps = res.obs, steps + 1
                if res.done or steps >= max_steps:
                    return res, steps
            tcp, cur_yaw = goal, yaw
        for _ in range(30):  # let the part settle and the hold count up
            act = _joint_delta(np.zeros(6), 1.0)
            if record is not None:
                record.append({"obs": obs, "gripper": 1.0})
            res = env.step(act)
            if record is not None:
                record[-1]["target"] = np.array(env.target)
            obs, steps = res.obs, steps + 1
            if res.done:
                break
        return res, steps


def _joint_delta(values, gripper):
    return JointDelta(values=[float(v) for v in values], gripper=float(gripper))


if __name__ == "__main__":
    from rc_engine.tasks import make_env

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,2,4,6")
    seeds = [int(x) for x in ap.parse_args().seeds.split(",")]
    env = make_env("bolt_to_tray")
    ex = Expert(env)
    ok = 0
    for seed in seeds:
        res, steps = ex.run(seed)
        ok += bool(res.success)
        print(seed, "success" if res.success else "fail", steps, round(res.score, 3), flush=True)
    print(f"{ok}/{len(seeds)} succeeded")
