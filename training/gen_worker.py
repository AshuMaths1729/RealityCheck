"""One fixture-expert episode per call, run in a worker process (modal_gen_fixture.gen_shard)."""
import pickle
from pathlib import Path

import numpy as np

_cache = {}


def make_env(task_id, public):
    from rc_engine.tasks import make_env as make
    from rc_engine.tasks.tabletop import TabletopEnv
    from sim_variants import all_variants

    if task_id == public:
        return make(public)
    return TabletopEnv(next(t for t in all_variants() if t.task_id == task_id))


RECOVER = "@recover"  # task-id suffix: the expert misses the bore once on purpose, then recovers
MISS = 0.03


def gen_one(task_id, seed, public, out, views, gripper_scale):
    from fixture_expert import Expert
    from modal_gen_sim import _jpeg

    base = task_id.removesuffix(RECOVER)
    recover = base != task_id
    if base not in _cache:
        env = make_env(base, public)
        _cache[base] = (env, Expert(env))
    env, expert = _cache[base]
    rec: list[dict] = []
    res, steps = expert.run(seed, record=rec, miss=MISS if recover else 0.0)
    ok = bool(res.success) and not env.protective_stop
    result = {"task": task_id, "seed": seed, "success": ok, "steps": steps, "error": expert.error,
              "stop": env.protective_stop}
    if ok:
        rec = rec[expert.recover_from:steps]  # recovery demos start at the bolt standing beside its bore
        ep = {
            "task": task_id,
            "seed": seed,
            "instruction": env.episode.instruction,
            "images": {v: [_jpeg(r["obs"].images[v]) for r in rec] for v in views},
            "state": np.array([[*r["obs"].joint_pos, r["obs"].gripper] for r in rec], np.float32),
            "velocity": np.array([r["obs"].joint_vel for r in rec], np.float32),
            "action": np.array([[*r["target"], r["gripper"] * gripper_scale] for r in rec], np.float32),
        }
        path = Path(out) / f"seed_{seed:07d}.pkl"
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(ep))
        tmp.rename(path)
    return result
