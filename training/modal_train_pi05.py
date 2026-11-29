"""Fine-tune lerobot/pi05_base on Reality Check data on a Modal B200, with rolling uploads to HF.

    modal run training/modal_train_pi05.py::prep
    modal run --detach training/modal_train_pi05.py::train --run-name pi05_v1 --steps 10000
    HF_TOKEN=... modal run --detach training/modal_train_pi05.py::watch --run-name pi05_v1 --hf-repo USER/reality-check-pi05
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

VOL = modal.Volume.from_name("rc-train", create_if_missing=True)
ROOT = Path("/vol")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install("lerobot[pi,dataset,training]==0.7.0", "huggingface_hub")
    .env({"HF_HOME": "/vol/hf", "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
)
app = modal.App("rc-pi05-train", image=image)
HF_SECRETS = [modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else []

DATASET = "w3joe/reality-check-dataset"
DATA_ROOT = ROOT / "datasets" / "rc_real_rel50"
TOKENIZER_DIR = ROOT / "models" / "paligemma_tokenizer"
# google/paligemma-3b-pt-224 is gated; this public repo redistributes its tokenizer under the Gemma terms.
TOKENIZER_SRC = "tomandethan-rc/rc-policy"
CHUNK = 50
ACTION_NAMES = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint", "gripper_opening",
]
RENAME_MAP = {
    "observation.images.left": "observation.images.base_0_rgb",
    "observation.images.wrist": "observation.images.left_wrist_0_rgb",
    "observation.images.right": "observation.images.right_wrist_0_rgb",
}


@app.function(volumes={"/vol": VOL}, timeout=3 * 3600, cpu=16, memory=65536, secrets=HF_SECRETS)
def prep():
    """Local copy of the dataset with relative-action stats, plus the PaliGemma tokenizer and Gemma licence files."""
    from huggingface_hub import snapshot_download
    from lerobot.datasets import LeRobotDataset, recompute_stats

    src = snapshot_download(TOKENIZER_SRC, allow_patterns=["paligemma_tokenizer/*", "GEMMA_*.html"])
    shutil.copytree(Path(src) / "paligemma_tokenizer", TOKENIZER_DIR, dirs_exist_ok=True)
    for f in Path(src).glob("GEMMA_*.html"):
        shutil.copy(f, ROOT / "models" / f.name)
    if not (DATA_ROOT / "meta" / "info.json").exists():
        snapshot_download(DATASET, repo_type="dataset", revision="v3.0", local_dir=DATA_ROOT)
    ds = LeRobotDataset(DATASET, root=DATA_ROOT)
    recompute_stats(ds, relative_action=True, relative_exclude_joints=["gripper"], chunk_size=CHUNK, num_workers=8)
    print(json.dumps(json.loads((DATA_ROOT / "meta" / "stats.json").read_text())["action"], indent=None)[:1500])
    VOL.commit()


@app.function(volumes={"/vol": VOL}, timeout=3 * 3600, cpu=16, memory=65536,
              secrets=[modal.Secret.from_name("hf-sim-data")])
def prep_extra(dataset_repo: str, name: str):
    """Local copy of another LeRobot v3 dataset under /vol/datasets/NAME with relative-action stats (HF_TOKEN from hf-sim-data)."""
    from huggingface_hub import snapshot_download
    from lerobot.datasets import LeRobotDataset, recompute_stats

    root = ROOT / "datasets" / name
    if not (root / "meta" / "info.json").exists():
        snapshot_download(dataset_repo, repo_type="dataset", local_dir=root)
    ds = LeRobotDataset(dataset_repo, root=root)
    recompute_stats(ds, relative_action=True, relative_exclude_joints=["gripper"], chunk_size=CHUNK, num_workers=8)
    print(ds.meta.total_episodes, "episodes", ds.meta.total_frames, "frames")
    print(json.dumps(json.loads((root / "meta" / "stats.json").read_text())["action"], indent=None)[:1500])
    VOL.commit()


BASE_DIR = ROOT / "models" / "pi05_base"


def _local_base() -> str:
    """pi05_base with its tokenizer step pointed at the ungated PaliGemma tokenizer copy (the original repo is gated)."""
    from huggingface_hub import snapshot_download

    if not (BASE_DIR / "model.safetensors").exists():
        snapshot_download("lerobot/pi05_base", local_dir=BASE_DIR)
    for f in BASE_DIR.glob("policy_*processor*.json"):
        cfg = json.loads(f.read_text())
        for st in cfg.get("steps", []):
            if "tokenizer_name" in st.get("config", {}):
                st["config"]["tokenizer_name"] = str(TOKENIZER_DIR)
        f.write_text(json.dumps(cfg, indent=2))
    VOL.commit()
    return str(BASE_DIR)


@app.function(gpu=os.environ.get("RC_GPU", "B200"), volumes={"/vol": VOL}, timeout=12 * 3600, cpu=16, memory=131072)
def train(run_name: str = "pi05_v1", steps: int = 0, batch_size: int = 32, resume: bool = False,
          init: str = "lerobot/pi05_base", dataset_root: str = "", dataset_repo: str = DATASET,
          save_freq: int = 2500):
    if not dataset_root:
        if dataset_repo != DATASET:
            raise SystemExit("--dataset-root is required with a non-default --dataset-repo")
        dataset_root = str(DATA_ROOT)
    out = ROOT / "runs" / run_name
    if init == "lerobot/pi05_base":
        init = _local_base()
    if resume:
        # --steps extends a finished run; the LR schedule is stretched to the new end. Without it the saved target stays.
        cmd = ["lerobot-train", f"--config_path={out}/checkpoints/last/pretrained_model/train_config.json", "--resume=true"]
        if steps:
            cmd += [f"--steps={steps}", f"--scheduler.num_decay_steps={steps}"]  # resume reads the saved scheduler, not the policy preset
    else:
        steps = steps or 10000
        cmd = [
            "lerobot-train",
            f"--policy.path={init}",
            "--policy.push_to_hub=false",
            "--policy.device=cuda",
            "--policy.dtype=float32",
            "--policy.gradient_checkpointing=true",
            "--policy.use_relative_actions=true",
            '--policy.relative_exclude_joints=["gripper"]',
            f"--policy.action_feature_names={json.dumps(ACTION_NAMES)}",
            f"--policy.chunk_size={CHUNK}",
            f"--policy.n_action_steps={CHUNK}",
            f"--policy.text_tokenizer_name={TOKENIZER_DIR}",
            '--policy.normalization_mapping={"VISUAL": "IDENTITY", "STATE": "QUANTILES", "ACTION": "QUANTILES"}',
            "--policy.optimizer_lr=2.5e-5",
            "--policy.scheduler_warmup_steps=1000",
            f"--policy.scheduler_decay_steps={steps}",
            "--policy.scheduler_decay_lr=2.5e-6",
            "--accelerator.mixed_precision=bf16",
            f"--dataset.repo_id={dataset_repo}",
            f"--dataset.root={dataset_root}",
            f"--rename_map={json.dumps(RENAME_MAP)}",
            f"--batch_size={batch_size}",
            "--num_workers=12",
            f"--steps={steps}",
            f"--save_freq={save_freq}",
            "--log_freq=50",
            f"--output_dir={out}",
            f"--job_name={run_name}",
        ]
        if (out / "checkpoints").exists():
            raise SystemExit(f"{out} already has checkpoints: pass --resume or use a new --run-name")
        shutil.rmtree(out, ignore_errors=True)
    print(" ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    while proc.poll() is None:
        time.sleep(60)
        VOL.commit()
    VOL.commit()
    if proc.returncode:
        raise RuntimeError(f"lerobot-train exited {proc.returncode}")


def _checkpoint_complete(path: Path) -> bool:
    """LeRobot writes the processors after the weights; require every processor and its state files."""
    if not all((path / f).exists() for f in ("config.json", "model.safetensors",
                                             "policy_preprocessor.json", "policy_postprocessor.json")):
        return False
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        try:
            steps = json.loads((path / name).read_text()).get("steps", [])
        except json.JSONDecodeError:
            return False
        if any(st.get("state_file") and not (path / st["state_file"]).exists() for st in steps):
            return False
    return True


def _build_snapshot(run_name: str, step: str) -> Path:
    """pi05/ (bf16 weights, processors, tokenizer), paligemma_tokenizer/, Gemma licence files and a README."""
    import torch
    from safetensors.torch import load_file, save_file

    src = ROOT / "runs" / run_name / "checkpoints" / step / "pretrained_model"
    dst = Path("/tmp/export") / run_name
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst / "pi05", ignore=shutil.ignore_patterns("train_config.json", "model.safetensors"))
    tensors = load_file(str(src / "model.safetensors"))
    save_file({k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous() for k, v in tensors.items()},
              str(dst / "pi05" / "model.safetensors"), metadata={"format": "pt"})
    shutil.copytree(TOKENIZER_DIR, dst / "paligemma_tokenizer")
    for f in (ROOT / "models").glob("GEMMA_*.html"):
        shutil.copy(f, dst / f.name)
    (dst / "NOTICE").write_text(
        "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms.\n"
    )
    (dst / "README.md").write_text(
        "---\nlicense: gemma\nlibrary_name: lerobot\nbase_model: lerobot/pi05_base\n"
        "datasets:\n- w3joe/reality-check-dataset\ntags:\n- robotics\n- reality-check\n- pi05\n---\n"
        "# Reality Check pi0.5 policy\n\n"
        f"Checkpoint: run `{run_name}`, step {int(step)}.\n\n"
        "- `pi05/`: lerobot/pi05_base fine-tuned with LeRobot 0.7.0 on w3joe/reality-check-dataset (MIT): relative "
        "joint actions (gripper absolute), chunk 50, batch 32, bf16 autocast. Weights stored in bf16.\n"
        "- `paligemma_tokenizer/`: the PaliGemma tokenizer (google/paligemma-3b-pt-224).\n\n"
        "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms; use is "
        "subject to the Gemma Prohibited Use Policy (ai.google.dev/gemma/prohibited_use_policy).\n"
    )
    return dst


@app.function(volumes={"/vol": VOL}, timeout=24 * 3600, cpu=4, memory=65536, secrets=HF_SECRETS)
def watch(run_name: str = "pi05_v1", hf_repo: str = "", final_step: int = 10000, poll_s: int = 120):
    """Rolling upload: each new complete checkpoint becomes an HF commit tagged `<run>-step-<N>`; tags are the ledger."""
    os.environ["HF_HOME"] = "/tmp/hf"  # keep hub caches and xet logs off the volume so VOL.reload() works
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(hf_repo, repo_type="model", private=False, exist_ok=True)
    prefix = f"{run_name}-step-"
    while True:
        done = {t.name[len(prefix):] for t in api.list_repo_refs(hf_repo).tags if t.name.startswith(prefix)}
        latest = max((int(s) for s in done), default=-1)
        VOL.reload()
        ckpt_dir = ROOT / "runs" / run_name / "checkpoints"
        steps = sorted(p.name for p in ckpt_dir.iterdir() if p.name.isdigit()) if ckpt_dir.exists() else []
        for step in steps:
            # Each upload moves main; only newer steps go up so main never rolls back to older weights.
            if int(step) <= latest or not _checkpoint_complete(ckpt_dir / step / "pretrained_model"):
                continue
            time.sleep(30)
            VOL.reload()
            if not _checkpoint_complete(ckpt_dir / step / "pretrained_model"):
                continue
            dst = _build_snapshot(run_name, step)
            info = api.upload_folder(repo_id=hf_repo, folder_path=str(dst),
                                     commit_message=f"{run_name} step {int(step)}", delete_patterns=["pi05/*"])
            api.create_tag(hf_repo, tag=f"{prefix}{step}", revision=info.oid, exist_ok=True)
            latest = int(step)
            print(f"uploaded step {step} -> {hf_repo}@{info.oid}", flush=True)
        if latest >= final_step:
            return
        time.sleep(poll_s)
