"""bolt_to_tray demonstrations from the scripted expert on the current public engine, as a LeRobot dataset.

    modal run training/modal_gen_sim.py::generate --n-shards 100 --per-shard 12
    modal run training/modal_gen_sim.py::build

The dataset matches w3joe/reality-check-dataset: the same three 640x360 views, 7-D state and absolute
7-D joint-target actions. Like the dataset, the measured gripper state is 1.0 when open and the gripper
command tops out at 0.8.
"""
import io
import json
import pickle
import shutil
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "reality-check-practice" / "engine"
VOL = modal.Volume.from_name("rc-train", create_if_missing=True)
ROOT = Path("/vol")
RAW = ROOT / "sim_raw" / "bolt_to_tray_v1"
OUT = ROOT / "datasets" / "rc_sim_expert_v1"
REAL = ROOT / "datasets" / "rc_real_rel50"
REPO_ID = "ashuMaths/rc-sim-expert-v1"  # local dataset id; not pushed
GRIPPER_SCALE = 0.8
SEED0 = 100_000  # clear of the practice seeds
VIEWS = ("wrist", "left", "right")

sim_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libegl-mesa0", "libgl1-mesa-dri", "libgles2", "libglvnd0")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0")
    .env({"MUJOCO_GL": "egl", "PYTHONPATH": "/root/engine:/root/training"})
    .add_local_dir(ENGINE / "rc_engine", "/root/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_file(HERE / "sim_expert.py", "/root/training/sim_expert.py")
)
lerobot_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install("lerobot[dataset]==0.7.0")
)
app = modal.App("rc-sim-gen")


def _jpeg(img) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


@app.function(image=sim_image, volumes={"/vol": VOL}, cpu=2, memory=8192, timeout=4 * 3600)
def gen_shard(seeds: list[int]) -> list[dict]:
    import numpy as np
    from rc_engine.tasks import make_env
    from sim_expert import Expert

    env = make_env("bolt_to_tray")
    expert = Expert(env)
    RAW.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        path = RAW / f"seed_{seed:07d}.pkl"
        if path.exists():
            results.append({"seed": seed, "success": True})
            continue
        rec: list[dict] = []
        res, steps = expert.run(seed, record=rec)
        results.append({"seed": seed, "success": bool(res.success), "steps": steps})
        if not res.success:
            continue
        ep = {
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


@app.local_entrypoint()
def generate(n_shards: int = 100, per_shard: int = 12):
    shards = [[SEED0 + s * per_shard + i for i in range(per_shard)] for s in range(n_shards)]
    ok = total = 0
    for res in gen_shard.map(shards, return_exceptions=True):
        if isinstance(res, Exception):
            print("shard failed:", repr(res)[:300], flush=True)
            continue
        total += len(res)
        ok += sum(r["success"] for r in res)
        print(f"{ok}/{total} successful", flush=True)


PARTS = ROOT / "datasets" / "rc_sim_expert_v1_parts"


def _features() -> dict:
    info = json.loads((REAL / "meta" / "info.json").read_text())
    feats = {}
    for key in ("observation.state", "observation.velocity", "action", *(f"observation.images.{v}" for v in VIEWS)):
        f = info["features"][key]
        feats[key] = {"dtype": f["dtype"], "shape": tuple(f["shape"]), "names": f["names"]}
    return feats


@app.function(image=lerobot_image, volumes={"/vol": VOL}, cpu=16, memory=65536, timeout=4 * 3600)
def build_part(part: int, names: list[str]):
    """Episodes `names` into their own LeRobot dataset (built on local disk, then copied to the volume)."""
    import numpy as np
    from PIL import Image
    from lerobot.datasets import LeRobotDataset

    VOL.reload()
    tmp = Path(f"/tmp/part_{part:03d}")
    ds = LeRobotDataset.create(f"{REPO_ID}-part{part:03d}", fps=20, features=_features(), root=tmp,
                               robot_type="ur12e_robotiq_2f140", image_writer_threads=16)
    for name in names:
        ep = pickle.loads((RAW / name).read_bytes())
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
    print(f"part {part}: {len(names)} episodes", flush=True)
    return str(dst)


@app.function(image=lerobot_image, volumes={"/vol": VOL}, cpu=16, memory=65536, timeout=8 * 3600)
def build(holdout: int = 50, n_parts: int = 20):
    """Every successful episode except the last `holdout` (kept for offline evaluation) into one LeRobot dataset."""
    from lerobot.datasets import LeRobotDataset, recompute_stats
    from lerobot.datasets.aggregate import aggregate_datasets

    VOL.reload()
    files = sorted(f.name for f in RAW.glob("seed_*.pkl"))
    train_files, held = files[:-holdout], files[-holdout:]
    (RAW.parent / "bolt_to_tray_v1_holdout.json").write_text(json.dumps(held))
    VOL.commit()
    chunks = [train_files[i::n_parts] for i in range(n_parts)]
    roots = [Path(r) for r in build_part.starmap(list(enumerate(chunks)))]
    VOL.reload()
    tmp = Path("/tmp/agg")
    aggregate_datasets([f"{REPO_ID}-part{i:03d}" for i in range(n_parts)], REPO_ID, roots=roots, aggr_root=tmp)
    ds = LeRobotDataset(REPO_ID, root=tmp)
    recompute_stats(ds, relative_action=True, relative_exclude_joints=["gripper"], chunk_size=50, num_workers=8)
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(tmp, OUT)
    print(f"{len(train_files)} episodes, {ds.meta.total_frames} frames; held out {len(held)}")
    VOL.commit()
