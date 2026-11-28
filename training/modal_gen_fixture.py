"""Fixture-task and variant demonstrations from the scripted fixture expert, plus the existing bolt_to_tray
demos, as one LeRobot dataset.

    modal run training/modal_gen_fixture.py::generate --public 600 --per-variant 40 --per-shard 10
    modal run training/modal_gen_fixture.py::build

Same format as modal_gen_sim.py: three 640x360 views, 7-D state (gripper measured, 1.0 open) and absolute
7-D joint-target actions (gripper command scaled to the dataset's 0.8 open).
"""
import json
import os
import pickle
import shutil
from pathlib import Path

import modal

from modal_gen_sim import ENGINE, GRIPPER_SCALE, HERE, RAW as TRAY_RAW, VIEWS, VOL, _features, _jpeg, lerobot_image

POLICY = Path(os.environ.get("RC_POLICY_DIR", HERE.parent.parent / "reality-check-policy"))
ROOT = Path("/vol")
RAW = ROOT / "sim_raw" / "fixture_v2"
OUT = ROOT / "datasets" / "rc_sim_expert_v2"
PARTS = ROOT / "datasets" / "rc_sim_expert_v2_parts"
REPO_ID = "ashuMaths/rc-sim-expert-v2"  # local dataset id; not pushed
SEED0 = 200_000  # clear of the practice seeds and of the v1 demos
PUBLIC = "bolt_and_nut_to_fixture"

NVIDIA_EGL = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'
# EGL on the NVIDIA driver: ~0.02 s per rendered step on an L4, about 40x faster than Mesa on CPU
sim_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libglvnd0", "libgles2")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0")
    .run_commands("mkdir -p /usr/share/glvnd/egl_vendor.d",
                  f"echo '{NVIDIA_EGL}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    .env({"MUJOCO_GL": "egl", "PYTHONPATH": "/root/engine:/root/training",
          "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"})
    .add_local_dir(ENGINE / "rc_engine", "/root/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_file(HERE / "fixture_expert.py", "/root/training/fixture_expert.py")
    .add_local_file(HERE / "sim_variants.py", "/root/training/sim_variants.py")
    .add_local_file(POLICY / "policy" / "safety.py", "/root/training/safety.py")
    .add_local_file(HERE / "modal_gen_sim.py", "/root/training/modal_gen_sim.py")
)
lerobot_image = lerobot_image.add_local_file(HERE / "modal_gen_sim.py", "/root/modal_gen_sim.py")
app = modal.App("rc-sim-gen-v2")


def _env(task_id):
    from rc_engine.tasks import make_env
    from rc_engine.tasks.tabletop import TabletopEnv
    from sim_variants import all_variants

    if task_id == PUBLIC:
        return make_env(PUBLIC)
    return TabletopEnv(next(t for t in all_variants() if t.task_id == task_id))


@app.function(image=sim_image, volumes={"/vol": VOL}, gpu="L4", cpu=4, memory=16384, timeout=6 * 3600, max_containers=40)
def gen_shard(task_id: str, seeds: list[int]) -> list[dict]:
    import numpy as np
    from fixture_expert import Expert

    env = _env(task_id)
    expert = Expert(env)
    out = RAW / task_id
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        path = out / f"seed_{seed:07d}.pkl"
        if path.exists():
            results.append({"task": task_id, "seed": seed, "success": True})
            continue
        rec: list[dict] = []
        res, steps = expert.run(seed, record=rec)
        ok = bool(res.success) and not env.protective_stop
        results.append({"task": task_id, "seed": seed, "success": ok, "steps": steps, "error": expert.error,
                        "stop": env.protective_stop})
        if not ok:
            continue
        rec = rec[:steps]
        ep = {
            "task": task_id,
            "seed": seed,
            "instruction": env.episode.instruction,
            "images": {v: [_jpeg(r["obs"].images[v]) for r in rec] for v in VIEWS},
            "state": np.array([[*r["obs"].joint_pos, r["obs"].gripper] for r in rec], np.float32),
            "velocity": np.array([r["obs"].joint_vel for r in rec], np.float32),
            "action": np.array([[*r["target"], r["gripper"] * GRIPPER_SCALE] for r in rec], np.float32),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(ep))
        tmp.rename(path)
        VOL.commit()
    return results


@app.function(image=sim_image)
def variant_ids() -> list[str]:
    from sim_variants import all_variants

    return [t.task_id for t in all_variants()]


@app.local_entrypoint()
def generate(public: int = 500, per_variant: int = 30, per_shard: int = 3, only: str = ""):
    jobs = {PUBLIC: public, **{t: per_variant for t in variant_ids.remote()}}
    blocks = {task_id: SEED0 + 10_000 * k for k, task_id in enumerate(jobs)}  # fixed per task, so reruns reuse demos
    if only:
        jobs = {k: v for k, v in jobs.items() if k in only.split(",")}
    shards = []
    for task_id, n in jobs.items():
        base = blocks[task_id]
        shards += [(task_id, list(range(base + i, base + min(i + per_shard, n)))) for i in range(0, n, per_shard)]
    stats: dict[str, list[int]] = {}
    for res in gen_shard.starmap(shards, return_exceptions=True):
        if isinstance(res, Exception):
            print("shard failed:", repr(res)[:300], flush=True)
            continue
        for r in res:
            s = stats.setdefault(r["task"], [0, 0])
            s[0] += r["success"]
            s[1] += 1
    for task_id, (ok, n) in sorted(stats.items()):
        print(f"{task_id}: {ok}/{n}")
    print("total:", sum(s[0] for s in stats.values()), "/", sum(s[1] for s in stats.values()))


@app.function(image=lerobot_image, volumes={"/vol": VOL}, cpu=16, memory=65536, timeout=4 * 3600)
def build_part(part: int, paths: list[str]):
    import io

    import numpy as np
    from PIL import Image
    from lerobot.datasets import LeRobotDataset

    VOL.reload()
    tmp = Path(f"/tmp/part_{part:03d}")
    ds = LeRobotDataset.create(f"{REPO_ID}-part{part:03d}", fps=20, features=_features(), root=tmp,
                               robot_type="ur12e_robotiq_2f140", image_writer_threads=16)
    for p in paths:
        ep = pickle.loads(Path(p).read_bytes())
        for t in range(len(ep["state"])):
            frame = {"observation.state": ep["state"][t], "observation.velocity": ep["velocity"][t],
                     "action": ep["action"][t], "task": ep["instruction"]}
            for v in VIEWS:
                frame[f"observation.images.{v}"] = np.asarray(Image.open(io.BytesIO(ep["images"][v][t])).convert("RGB"))
            ds.add_frame(frame)
        ds.save_episode()
    ds.finalize()
    dst = PARTS / tmp.name
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(tmp, dst)
    VOL.commit()
    return str(dst)


@app.function(image=lerobot_image, volumes={"/vol": VOL}, cpu=16, memory=65536, timeout=8 * 3600)
def build(holdout_frac: float = 0.04, n_parts: int = 40, tray_episodes: int = 1100):
    """New demos (minus a per-task holdout) plus `tray_episodes` of the v1 bolt_to_tray demos, in one dataset."""
    import random

    from lerobot.datasets import LeRobotDataset, recompute_stats
    from lerobot.datasets.aggregate import aggregate_datasets

    VOL.reload()
    train, held = [], {}
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        files = sorted(str(f) for f in d.glob("seed_*.pkl"))
        k = max(1, int(len(files) * holdout_frac)) if len(files) > 4 else 0
        train += files[:len(files) - k]
        held[d.name] = [Path(f).name for f in files[len(files) - k:]]
    tray_held = set(json.loads((TRAY_RAW.parent / "bolt_to_tray_v1_holdout.json").read_text()))
    tray = sorted(str(f) for f in TRAY_RAW.glob("seed_*.pkl") if f.name not in tray_held)[:tray_episodes]
    train += tray
    random.Random(0).shuffle(train)
    chunks = [train[i::n_parts] for i in range(n_parts)]
    roots = [Path(r) for r in build_part.starmap(list(enumerate(chunks)))]
    VOL.reload()
    tmp = Path("/tmp/agg")
    aggregate_datasets([f"{REPO_ID}-part{i:03d}" for i in range(n_parts)], REPO_ID, roots=roots, aggr_root=tmp)
    ds = LeRobotDataset(REPO_ID, root=tmp)
    recompute_stats(ds, relative_action=True, relative_exclude_joints=["gripper"], chunk_size=50, num_workers=8)
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(tmp, OUT)
    (RAW / "holdout.json").write_text(json.dumps(held))
    print(f"{len(train)} episodes ({len(tray)} bolt_to_tray), {ds.meta.total_frames} frames")
    VOL.commit()
