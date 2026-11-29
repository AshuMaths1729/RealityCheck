"""Fixture-task and variant demonstrations from the scripted fixture expert, plus the existing bolt_to_tray
demos, as one LeRobot dataset.

    modal run training/modal_gen_fixture.py::generate --public 600 --per-variant 40 --per-shard 20
    modal run training/modal_gen_fixture.py::build

`--recover N` / `--recover-variants N` add `<task>@recover` demos for the public task / each bolt-into-bore
variant: the expert stands the bolt beside its bore once, then picks it up again and inserts it.

Same format as modal_gen_sim.py: three 640x360 views, 7-D state (gripper measured, 1.0 open) and absolute
7-D joint-target actions (gripper command scaled to the dataset's 0.8 open).
"""
import json
import os
import pickle
import shutil
from pathlib import Path

import modal

from modal_gen_sim import ENGINE, GRIPPER_SCALE, HERE, RAW as TRAY_RAW, VIEWS, VOL, _features, lerobot_image

POLICY = Path(os.environ.get("RC_POLICY_DIR", HERE.parent.parent / "reality-check-policy"))
ROOT = Path("/vol")
RAW = ROOT / "sim_raw" / "fixture_v2"
DATASET = "rc_sim_expert_v2"  # /vol/datasets/<name>; also the local LeRobot repo id ashuMaths/<name with ->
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
    .add_local_file(HERE / "gen_worker.py", "/root/training/gen_worker.py")
)
lerobot_image = lerobot_image.add_local_file(HERE / "modal_gen_sim.py", "/root/modal_gen_sim.py")
app = modal.App("rc-sim-gen-v2")


WORKERS = 4  # episodes in parallel per GPU


def _repo_id(name):
    return "ashuMaths/" + name.replace("_", "-")


@app.function(image=sim_image, volumes={"/vol": VOL}, gpu=["L4", "A10G", "L40S", "T4"], cpu=2 * WORKERS, memory=8192 * WORKERS,
              timeout=6 * 3600, max_containers=8)  # the workspace allows 10 GPUs in total
def gen_shard(task_id: str, seeds: list[int]) -> list[dict]:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from gen_worker import gen_one

    out = RAW / task_id
    out.mkdir(parents=True, exist_ok=True)
    results = [{"task": task_id, "seed": s, "success": True} for s in seeds if (out / f"seed_{s:07d}.pkl").exists()]
    todo = [s for s in seeds if not (out / f"seed_{s:07d}.pkl").exists()]
    with ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(gen_one, task_id, s, PUBLIC, str(out), VIEWS, GRIPPER_SCALE) for s in todo]
        for f in as_completed(futs):
            results.append(f.result())
            VOL.commit()
    return results


@app.function(image=sim_image)
def variant_ids() -> list[str]:
    from sim_variants import all_variants

    return [t.task_id for t in all_variants()]


@app.local_entrypoint()
def generate(public: int = 500, per_variant: int = 30, per_shard: int = 3, only: str = "", recover: int = 0,
             recover_variants: int = 0):
    variants = variant_ids.remote()
    jobs = {PUBLIC: public, **{t: per_variant for t in variants}}
    # appended after the original tasks, so their seed blocks stay put
    jobs[f"{PUBLIC}@recover"] = recover
    jobs.update({f"{t}@recover": recover_variants for t in variants if t.startswith("var_bolt_")})
    blocks = {task_id: SEED0 + 10_000 * k for k, task_id in enumerate(jobs)}  # fixed per task, so reruns reuse demos
    if only:
        jobs = {k: v for k, v in jobs.items() if k in only.split(",")}
    shards = []
    for task_id, n in jobs.items():
        base = blocks[task_id]
        if not n:
            continue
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
def build_part(part: int, paths: list[str], name: str = DATASET):
    import io

    import numpy as np
    from PIL import Image
    from lerobot.datasets import LeRobotDataset

    VOL.reload()
    tmp = Path(f"/tmp/part_{part:03d}")
    ds = LeRobotDataset.create(f"{_repo_id(name)}-part{part:03d}", fps=20, features=_features(), root=tmp,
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
    dst = ROOT / "datasets" / f"{name}_parts" / tmp.name
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(tmp, dst)
    VOL.commit()
    return str(dst)


@app.function(image=lerobot_image, volumes={"/vol": VOL}, cpu=16, memory=65536, timeout=8 * 3600)
def build(holdout_frac: float = 0.04, n_parts: int = 80, tray_episodes: int = 1100, tray_repeat: int = 2,
          name: str = DATASET):
    """New demos (minus a per-task holdout) plus `tray_episodes` v1 bolt_to_tray demos, each `tray_repeat` times
    (they are ~4x shorter than fixture demos, so this keeps bolt_to_tray at about a fifth of the frames)."""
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
    train += tray * tray_repeat
    random.Random(0).shuffle(train)
    chunks = [train[i::n_parts] for i in range(n_parts)]
    roots = [Path(r) for r in build_part.starmap([(i, c, name) for i, c in enumerate(chunks)])]
    VOL.reload()
    tmp = Path("/tmp/agg")
    repo_id = _repo_id(name)
    aggregate_datasets([f"{repo_id}-part{i:03d}" for i in range(n_parts)], repo_id, roots=roots, aggr_root=tmp)
    ds = LeRobotDataset(repo_id, root=tmp)
    recompute_stats(ds, relative_action=True, relative_exclude_joints=["gripper"], chunk_size=50, num_workers=8)
    out = ROOT / "datasets" / name
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(tmp, out)
    (RAW / f"holdout_{name}.json").write_text(json.dumps(held))  # per dataset: a later build must not rewrite an earlier split
    print(f"{len(train)} episodes ({len(tray)} bolt_to_tray), {ds.meta.total_frames} frames")
    VOL.commit()
