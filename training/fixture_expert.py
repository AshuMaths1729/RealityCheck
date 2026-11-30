"""Scripted expert for the fixture tasks (bolts into holes, nuts into hex pockets, parts into the tray).

Privileged part and fixture poses + IK, on the current public engine. Every goal is pick -> measure the
part in the hand -> place, so the place pose follows the grasp actually made. Parts that start standing
or on edge are knocked flat first. With `miss`, the first bolt is stood beside its bore on purpose and then
picked up again and inserted: recovery demos for the state a policy most often leaves it in.

    PYTHONPATH=reality-check-practice/engine MUJOCO_GL=egl python training/fixture_expert.py --task bolt_and_nut_to_fixture --seeds 0-9
"""
import argparse
import math

import mujoco
import numpy as np
from rc_engine.schema import JointDelta
import safety
from safety import safe_delta

safety.MAX_SPEED = 0.25  # the expert's own flange speed cap, well under the 0.6 m/s stop

MAX_STEP = 0.05
TCP_STEP = 0.012  # m per 50 ms step
ROT_STEP = 0.04  # rad per step
CARRY_Z = 0.30
MIN_TCP_Z = 0.105
FINGER_BELOW_TIP = 0.075
PAD_REACH = 0.1145
CLOSED_PAD_REACH = 0.138  # pad bottoms below the site, fingers closed
WASHER_PAD_Z = 0.0015
INSERT_DEPTH = 0.008  # bolt tip below the hole's top face at release
RELEASE_GAP = 0.004  # nut underside above the block top at release
SETTLE_STEPS = 30
TOOL_HEADINGS = (180, 225, 135, 270, 90)  # deg, world frame


def _rz(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _axis_angle(r):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, r.flatten())
    if q[0] < 0:
        q = -q
    angle = 2 * math.acos(min(1.0, q[0]))
    s = math.sqrt(max(1e-12, 1 - q[0] ** 2))
    return q[1:] / s, angle


def _rot(axis, angle):
    q = np.array([math.cos(angle / 2), *(np.sin(angle / 2) * np.asarray(axis))])
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, q)
    return r.reshape(3, 3)


def _wrap(a, period):
    return (a + period / 2) % period - period / 2


class Failed(Exception):
    pass


class Expert:
    def __init__(self, env):
        self.env, self.m = env, env.model
        self.scratch = mujoco.MjData(self.m)
        self.jacp, self.jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        self.pads = [self.m.geom(n).id for n in ("gripper/left_pad1", "gripper/right_pad1")]

    # ------------------------------------------------------------ kinematics
    def ik(self, q0, pos, rot, iters=40):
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

    def fk_error(self, q, pos, rot):
        d = self.scratch
        d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, d)
        return np.linalg.norm(d.site_xpos[self.env.tip] - pos) + 0.1 * np.linalg.norm(
            d.site_xmat[self.env.tip].reshape(3, 3) - rot)

    def pad_bottom(self):
        d = self.env.data
        return min(d.geom_xpos[g][2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ self.m.geom_size[g] for g in self.pads)

    def site(self):
        d = self.env.data
        return d.site_xpos[self.env.tip].copy(), d.site_xmat[self.env.tip].reshape(3, 3).copy()

    # ------------------------------------------------------------ motion
    def step(self, delta, grip):
        env = self.env
        if self.record is not None:
            self.record.append({"obs": self.obs, "gripper": grip})
        res = env.step(JointDelta(values=[float(v) for v in delta], gripper=float(grip)))
        if self.record is not None:
            self.record[-1]["target"] = np.array(env.target)
        self.obs, self.res, self.steps = res.obs, res, self.steps + 1
        if res.done or self.steps >= self.max_steps:
            raise StopIteration

    def move(self, pos, rot=None, grip=None, hold=0, step=TCP_STEP, press=False):
        """Straight line to `pos`, turning to `rot`, then `hold` steps there with the gripper at `grip`."""
        rot = self.rot if rot is None else rot
        grip = self.grip if grip is None else grip
        axis, angle = _axis_angle(rot @ self.rot.T)
        n = max(1, int(np.ceil(np.linalg.norm(pos - self.tcp) / step)), int(np.ceil(angle / ROT_STEP)))
        p0, r0 = self.tcp, self.rot
        for i in range(n + hold):
            f = min(i + 1, n) / n
            p, r = p0 + (pos - p0) * f, _rot(axis, angle * f) @ r0
            if press and i >= n:  # hold the pad bottoms just above the table as the fingers swing in
                p = pos.copy()
                p[2] = self.env.data.site_xpos[self.env.tip][2] - (self.pad_bottom() - WASHER_PAD_Z)
            self.q = self.ik(self.q, p, r)
            if i >= n:
                self.grip = grip
            delta = np.clip(self.q - self.env.target, -MAX_STEP, MAX_STEP)
            self.step(safe_delta(np.array(self.env.target), delta, MAX_STEP), self.grip)
        self.tcp, self.rot = pos, rot
        for _ in range(SETTLE_STEPS):  # let the arm catch up with its target before the next segment
            if np.linalg.norm(self.env.data.site_xpos[self.env.tip] - p) < 0.006 and not press:
                break
            delta = np.clip(self.q - self.env.target, -MAX_STEP, MAX_STEP)
            self.step(safe_delta(np.array(self.env.target), delta, MAX_STEP), self.grip)

    def lift(self, z=CARRY_Z, rot=None):
        self.move(np.array([self.tcp[0], self.tcp[1], z]), rot)

    def in_hand(self, name):
        """The part's pose in the gripperframe site's frame: (rotation, position)."""
        ps, rs = self.site()
        pp, rp = self.env.part_pose(name)
        return rs.T @ rp, rs.T @ (pp - ps)

    def held(self, name):
        pp, _ = self.env.part_pose(name)
        return pp[2] > 0.06

    # ------------------------------------------------------------ skills
    def top_down(self, yaw):
        return _rz(yaw) @ self.r0

    def knock_over(self, name):
        """Push a standing bolt or an on-edge nut over with the closed gripper, toward the robot base."""
        env = self.env
        pos, rot = env.part_pose(name)
        part = env._parts[name].part
        top = pos[2] * 2
        away = -pos[:2] / np.linalg.norm(pos[:2])
        if part.shape == "bolt":
            bp = env.bolt_points(name)
            top = max(bp["tip"][2], bp["head"][2]) + 0.005
            lean = bp["axis"][:2]  # tip -> head: pushing the raised tip that way lays the bolt down
            if np.linalg.norm(lean) > 0.2:
                away = lean / np.linalg.norm(lean)
        if part.shape == "nut":  # push along the axis, which lies along the table
            ax = rot[:, 2][:2] / (np.linalg.norm(rot[:, 2][:2]) + 1e-9)
            away = ax if ax @ away >= 0 else -ax
        yaw = _wrap(math.atan2(away[1], away[0]) + math.pi / 2, math.pi)  # fingers across the push
        z = top - 0.010 + CLOSED_PAD_REACH
        start = np.array([*(pos[:2] - 0.06 * away), z])
        self.move(np.array([*start[:2], max(CARRY_Z, z)]), self.top_down(yaw), grip=0.0, hold=10)
        self.move(start)
        self.move(np.array([*(pos[:2] + 0.05 * away), z]), step=0.008)
        self.lift()
        self.wait(20)

    def lay_down(self, name):
        """A bolt leaning head-down on the fixture: lift it, set its head on the table clear of the fixture and
        let go, so it falls over and lies flat."""
        bp = self.env.bolt_points(name)
        away = bp["axis"][:2] / np.linalg.norm(bp["axis"][:2])
        self.pick(name, 0.3)
        hold_h = self.tcp[2] - self.env.bolt_points(name)["head"][2]
        spot = bp["head"][:2] + 0.06 * away
        self.move(np.array([*spot, CARRY_Z]))
        self.move(np.array([*spot, max(MIN_TCP_Z, hold_h + 0.02)]), step=0.008, hold=3)
        self.release(10)
        self.lift()
        self.wait(25)

    def wait(self, n):
        for _ in range(n):
            self.step(np.zeros(6), self.grip)

    def pick(self, name, grasp_point=None):
        env = self.env
        pos, rot = env.part_pose(name)
        part = env._parts[name].part
        press = False
        if part.shape == "bolt":
            bp = env.bolt_points(name)
            axis = bp["axis"]
            if abs(axis[2]) > 0.95:  # standing on its head
                grasp, yaw = bp["tip"] - np.array([0, 0, 0.03]), 0.0
            else:
                t = grasp_point if grasp_point is not None else 0.5
                grasp = bp["tip"] + t * (bp["under_head"] - bp["tip"])
                yaw = math.atan2(axis[1], axis[0])
            yaw = _wrap(yaw, math.pi)
            tcp = grasp + np.array([0, 0, FINGER_BELOW_TIP])
            tcp[2] = max(tcp[2], MIN_TCP_Z)
            if grasp[2] < 0.03:  # lying: pads skim the table as they close
                tcp[2], press = PAD_REACH + WASHER_PAD_Z, True
        elif part.shape == "nut":
            bx = rot[:, 0]
            yaw = _wrap(math.atan2(bx[1], bx[0]) - math.pi / 2, math.pi / 3)  # pads on two flats
            tcp = np.array([pos[0], pos[1], PAD_REACH + WASHER_PAD_Z])
            press = True
        else:  # washer
            yaw = 0.0
            tcp = np.array([pos[0], pos[1], PAD_REACH + WASHER_PAD_Z])
            press = True
        r = self.top_down(yaw)
        self.move(np.array([tcp[0], tcp[1], max(tcp[2] + 0.15, self.tcp[2])]), r, grip=1.0, hold=12)
        self.move(np.array([tcp[0], tcp[1], tcp[2] + 0.15]))
        self.move(tcp, hold=5)
        self.move(tcp, grip=0.0, hold=25, press=press)
        self.lift()
        if not self.held(name):
            raise Failed(f"{name} not held")

    def release(self, hold=15):
        self.move(self.tcp, grip=1.0, hold=hold)

    def place_tray(self, name, seat):
        part = self.env._parts[name].part
        over = np.array([seat.xy[0], seat.xy[1], CARRY_Z])
        yaw = math.atan2(self.rot[1, 0], self.rot[0, 0])
        long_side = seat.yaw + math.pi / 2
        r = _rz(_wrap(long_side - yaw, math.pi)) @ self.rot if part.shape == "bolt" else self.rot
        self.move(over, r)
        self.move(np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.2]), hold=3)
        self.release(30)
        self.lift()

    def place_hole(self, name, seat):
        """Turn the held bolt head-up with the tool horizontal, pointing away from the base, and drop it in."""
        miss, self.miss = self.miss, 0.0
        rph, tip_off = self._bolt_in_hand(name)
        a = rph[:, 0]  # head direction in the site frame
        b = np.array([0.0, 0.0, 1.0]) - a[2] * a  # the approach, square to the bolt axis
        b /= np.linalg.norm(b)
        local = np.column_stack([a, b, np.cross(a, b)])
        target_tip = np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.04])
        if miss:
            ang, d = self.rng.uniform(0, 2 * math.pi), self.rng.uniform(0.4, 1.0) * miss
            target_tip[:2] += d * np.array([math.cos(ang), math.sin(ang)])
        best = None
        for deg in TOOL_HEADINGS:  # the tool's horizontal heading; pointing toward +x leaves the safety box
            u = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
            r = np.column_stack([[0, 0, 1.0], u, np.cross([0, 0, 1.0], u)]) @ local.T
            above = target_tip - r @ tip_off
            q = self.ik(self.q, above, r, iters=200)
            margin = safety.box_margin(safety.joint_origins(q)) - 10 * self.fk_error(q, above, r)
            if best is None or margin > best[0]:
                best = (margin, u, r, above)
            if margin > 0.10:
                break
        if best[0] < safety.BOX_MARGIN:
            raise Failed("no safe pose over the hole")
        _, u, r, above = best
        self.move(np.array([self.tcp[0], self.tcp[1], max(above[2], CARRY_Z)]), r)
        self.move(np.array([above[0], above[1], max(above[2], CARRY_Z)]))
        self.move(above, hold=3)
        for _ in range(2):  # the bolt slips in the grip while turning: re-measure, stand it upright over the bore
            rph, tip_off = self._bolt_in_hand(name)
            a = rph[:, 0]
            b = np.array([0.0, 0.0, 1.0]) - a[2] * a
            b /= np.linalg.norm(b)
            r = np.column_stack([[0, 0, 1.0], u, np.cross([0, 0, 1.0], u)]) @ np.column_stack([a, b, np.cross(a, b)]).T
            self.move(target_tip - r @ tip_off, r, hold=4)
        above = self.tcp
        length = self.env._parts[name].part.length
        depth = min(0.035, max(INSERT_DEPTH, length - 0.018 - 0.0135 - 0.006))  # pads stay clear of the top face
        down = above - np.array([0, 0, 0.037 if miss else 0.04 + depth])  # a miss stands the tip on the block top
        self.move(down, step=0.005, hold=3)
        self.release(15)
        self.move(self.tcp + np.array([0, 0, 0.10]))
        self.move(self.tcp - 0.10 * u * np.array([1, 1, 0]))
        self.lift(rot=self.top_down(0.0))
        if miss:
            self.wait(SETTLE_STEPS)
            self.recover_from = len(self.record) if self.record is not None else self.steps
            raise Failed("missed the bore on purpose")

    def _bolt_in_hand(self, name):
        rph, _ = self.in_hand(name)
        bp = self.env.bolt_points(name)
        ps, rs = self.site()
        return rph, rs.T @ (bp["tip"] - ps)

    def place_pocket(self, name, seat):
        env = self.env
        part = env._parts[name].part
        pp, rp = env.part_pose(name)
        nut_yaw = math.atan2(rp[1, 0], rp[0, 0])
        dyaw = _wrap(seat.flat_normal_yaw - nut_yaw, math.pi / 3)
        r = _rz(dyaw) @ self.rot
        rph, off = self.in_hand(name)
        target = np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.04 + 0.5 * part.thickness])
        above = target - r @ off
        self.move(np.array([above[0], above[1], max(above[2], CARRY_Z)]), r)
        self.move(above, hold=3)
        pp, _ = env.part_pose(name)
        above = self.tcp + np.array([seat.xy[0] - pp[0], seat.xy[1] - pp[1], 0.0])
        self.move(above, hold=3)
        bottom = env.part_pose(name)[0][2] - 0.5 * part.thickness
        drop = min(bottom - (seat.top_z + RELEASE_GAP), self.pad_bottom() - (seat.top_z + 0.003))
        self.move(above - np.array([0, 0, max(0.0, drop)]), step=0.005, hold=3)
        self.release(15)
        self.lift()

    # ------------------------------------------------------------ episode
    def order(self):
        goals = list(self.env.task.goals)
        text = self.env.episode.instruction.lower()

        def first_mention(g):
            kind = self.env._parts[g.part].part.shape
            i = text.find(kind)
            return i if i >= 0 else 999
        return sorted(goals, key=first_mention)

    def run(self, seed, record=None, max_steps=1200, options=None, miss=0.0):
        """miss > 0: stand the first bolt up to `miss` m beside its bore, then recover (see the module docstring)."""
        env = self.env
        self.record, self.max_steps, self.steps, self.res = record, max_steps, 0, None
        self.rng, self.miss, self.recover_from = np.random.default_rng(seed), miss, 0
        self.obs = env.reset(seed, options)
        self.tcp, self.rot = self.site()
        self.r0 = self.rot.copy()
        self.q, self.grip = np.array(env.target), 1.0
        try:
            for goal in self.order():
                for attempt in range(3):
                    try:
                        self.do_goal(goal)
                        break
                    except Failed:
                        if attempt == 2:
                            raise
                        self.release(5)
                        self.lift()
                        self.wait(15)
            self.move(self.tcp, grip=1.0, hold=0)
            while True:
                self.wait(1)
        except (StopIteration, Failed) as exc:
            self.error = str(exc) if isinstance(exc, Failed) else ""
        return self.res, self.steps

    def do_goal(self, goal):
                env = self.env
                seat = env.seats[goal.seat]
                part = env._parts[goal.part].part
                _, rot = env.part_pose(goal.part)
                if seat.kind != "tray":
                    axis = env.bolt_points(goal.part)["axis"] if part.shape == "bolt" else None
                    if axis is not None and axis[2] < -0.95:
                        self.knock_over(goal.part)
                    elif axis is not None and axis[2] < -0.5:
                        self.lay_down(goal.part)
                    if part.shape == "nut" and abs(rot[2, 2]) < 0.5:
                        self.knock_over(goal.part)
                grasp_point = None
                if part.shape == "bolt" and seat.kind == "hole_vertical":
                    grasp_point = 1.0 - 0.018 / part.length  # near the head, clear of the hole
                    grasp_point = max(0.5, (part.length - 0.018) / part.length)
                self.pick(goal.part, grasp_point)
                {"tray": self.place_tray, "hole_vertical": self.place_hole,
                 "hex_pocket": self.place_pocket}[seat.kind](goal.part, seat)


if __name__ == "__main__":
    from rc_engine.tasks import make_env

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--miss", type=float, default=0.0)
    args = ap.parse_args()
    lo, _, hi = args.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    env = make_env(args.task)
    env.render = args.render
    ex = Expert(env)
    ok = 0
    for seed in seeds:
        res, steps = ex.run(seed, miss=args.miss)
        ev = env.last_eval
        ok += bool(res.success)
        stop = env.protective_stop
        print(seed, "success" if res.success else "fail", steps, round(res.score, 2), ex.error,
              [round(env.goal_quality(g)[0], 2) for g in env.task.goals], stop or "", flush=True)
    print(f"{ok}/{len(seeds)} succeeded")
