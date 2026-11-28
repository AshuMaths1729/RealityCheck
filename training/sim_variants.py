"""Extra training tasks built from the public fixture task: other bolt, nut and washer sizes into their
matching holes, hex pockets or the tray, on the same public engine, fixture, parts and scene variation.

These are our own training scenes. They are not the hidden tasks, which we do not know.
"""
import copy
import json
import random
from pathlib import Path

from rc_engine.tasks.tabletop import TASK_DIR, TableTask

BOLTS = {"m16": "bolt_m16x50", "m24": "bolt_m24x70", "m30": "bolt_m30x100"}
NUTS = {"m24": "nut_m24", "m30": "nut_m30", "m36": "nut_m36"}
BOLT_SLOT = {"xy": [0.7, -0.15], "jitter": [0.045, 0.028], "yaw_deg": 0, "yaw_jitter_deg": 30}
DECOY_SLOT = {"xy": [0.7, -0.37], "jitter": [0.045, 0.028], "yaw_deg": 0, "yaw_jitter_deg": 30}
NUT_SLOT = {"xy": [0.89, -0.05], "jitter": [0.03, 0.04], "yaw_deg": 0, "yaw_jitter_deg": 30}
WASHERS = [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}]
SMALL_NUTS = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}]


def _base():
    return json.loads((TASK_DIR / "bolt_and_nut_to_fixture.json").read_text())


def _bolt_words(size, decoy):
    rel = "smaller" if int(size[1:]) < int(decoy[1:]) else "larger"
    return [f"the {rel} bolt", f"the {size.upper()} bolt", f"the {'shorter' if rel == 'smaller' else 'longer'} bolt"]


def _task(task_id, parts, goals, decoys, instructions, clutter):
    doc = _base()
    doc.update(task_id=task_id, wire_id="", parts=parts, goals=goals, decoys=decoys, instructions=instructions,
               clutter=clutter, spawn_swap=bool(decoys), ordered=False)
    for k in ("description", "notes"):
        doc.pop(k, None)
    return TableTask.from_json(doc, default_visibility="public")


def bolt_and_nut(b, d, n):
    parts = [{"id": "bolt", "part": BOLTS[b], "spawn": {**BOLT_SLOT, "pose": {"lying": 7, "leaning": 3}}},
             {"id": "decoy", "part": BOLTS[d], "spawn": dict(DECOY_SLOT)},
             {"id": "nut", "part": NUTS[n], "spawn": {**NUT_SLOT, "pose": {"lying": 7, "on_edge": 3}}}]
    ins = []
    for w in _bolt_words(b, d):
        ins += [f"Insert {w} into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
                f"Seat {w} in its matching hole and the nut in its matching hex pocket.",
                f"Put the nut in its matching hex pocket and {w} in its matching hole."]
    return _task(f"var_bolt_{b}_nut_{n}", parts, [{"part": "bolt", "seat": f"bore_{b}"}, {"part": "nut", "seat": f"hex_{n}"}],
                 [{"part": "decoy", "not_in": [f"bore_{s}" for s in BOLTS]}], ins, WASHERS)


def bolt_only(b, d):
    parts = [{"id": "bolt", "part": BOLTS[b], "spawn": {**BOLT_SLOT, "pose": {"lying": 7, "leaning": 3}}},
             {"id": "decoy", "part": BOLTS[d], "spawn": dict(DECOY_SLOT)}]
    ins = []
    for w in _bolt_words(b, d):
        ins += [f"Insert {w} into the hole that matches its size.", f"Stand {w} upright in its matching hole.",
                f"Put {w} in the hole that fits it."]
    return _task(f"var_bolt_{b}_vs_{d}", parts, [{"part": "bolt", "seat": f"bore_{b}"}],
                 [{"part": "decoy", "not_in": [f"bore_{s}" for s in BOLTS]}], ins, WASHERS)


def nut_only(n):
    parts = [{"id": "nut", "part": NUTS[n], "spawn": {**BOLT_SLOT, "pose": {"lying": 7, "on_edge": 3}}}]
    ins = ["Seat the nut in the hex pocket that matches its size.", "Put the nut in its matching hex pocket.",
           f"Place the {n.upper()} nut flat in its hex pocket."]
    return _task(f"var_nut_{n}", parts, [{"part": "nut", "seat": f"hex_{n}"}], [], ins, WASHERS)


def to_tray(kind, size):
    part = {"bolt": BOLTS, "nut": NUTS}.get(kind, {}).get(size, "washer_m33")
    pose = {"lying": 7, "on_edge": 3} if kind == "nut" else {"lying": 1}
    parts = [{"id": kind, "part": part, "spawn": {**BOLT_SLOT, "pose": pose}}]
    ins = [f"Put the {kind} in the tray.", f"Pick up the {kind} and drop it into the fixture's tray.",
           f"Place the {kind} in the tray on the fixture."]
    return _task(f"var_tray_{kind}_{size}", parts, [{"part": kind, "seat": "tray"}], [],
                 ins, SMALL_NUTS if kind != "nut" else WASHERS)


def all_variants():
    out = []
    for b in BOLTS:
        for n in NUTS:
            d = random.Random(b + n).choice([s for s in BOLTS if s != b])
            out.append(bolt_and_nut(b, d, n))
        for d in BOLTS:
            if d != b:
                out.append(bolt_only(b, d))
    out += [nut_only(n) for n in NUTS]
    out += [to_tray("nut", n) for n in NUTS] + [to_tray("bolt", b) for b in ("m16", "m24")] + [to_tray("washer", "m33")]
    return out


if __name__ == "__main__":
    for t in all_variants():
        print(t.task_id, [g.part + "->" + g.seat for g in t.goals], t.instructions[0] if t.instructions else "")
