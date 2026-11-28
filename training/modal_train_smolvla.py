"""Fine-tune lerobot/smolvla_base on w3joe/reality-check-dataset on a Modal GPU.

    modal run --detach training/modal_train_smolvla.py::train --run-name smolvla_v1 --steps 20000
    HF_TOKEN=... modal run --detach training/modal_train_smolvla.py::watch --run-name smolvla_v1 --hf-repo USER/reality-check-smolvla
    HF_TOKEN=... modal run training/modal_train_smolvla.py::export --run-name smolvla_v1 --hf-repo USER/reality-check-smolvla
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import modal

APP_NAME = "rc-smolvla-train"
VOL = modal.Volume.from_name("rc-train", create_if_missing=True)
ROOT = Path("/vol")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install("lerobot[smolvla,dataset]==0.7.0", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
)
app = modal.App(APP_NAME, image=image)

RENAME_MAP = {
    "observation.images.wrist": "observation.images.camera1",
    "observation.images.left": "observation.images.camera2",
    "observation.images.right": "observation.images.camera3",
}
VLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


@app.function(gpu=os.environ.get("RC_GPU", "L40S"), volumes={"/vol": VOL}, timeout=12 * 3600, cpu=16, memory=65536)
def train(run_name: str = "smolvla_v1", steps: int = 20000, batch_size: int = 64, resume: bool = False):
    out = ROOT / "runs" / run_name
    if resume:
        cmd = ["lerobot-train", f"--config_path={out}/checkpoints/last/pretrained_model/train_config.json", "--resume=true"]
    else:
        cmd = [
            "lerobot-train",
            "--policy.path=lerobot/smolvla_base",
            "--policy.push_to_hub=false",
            "--policy.device=cuda",
            "--dataset.repo_id=w3joe/reality-check-dataset",
            "--dataset.revision=v3.0",
            f"--rename_map={json.dumps(RENAME_MAP)}",
            f"--batch_size={batch_size}",
            f"--steps={steps}",
            "--save_freq=5000",
            "--log_freq=100",
            "--num_workers=12",
            f"--output_dir={out}",
            f"--job_name={run_name}",
        ]
    print(" ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    while proc.poll() is None:
        try:
            proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            VOL.commit()
    VOL.commit()
    if proc.returncode:
        raise SystemExit(proc.returncode)


HF_SECRETS = [modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else []


def _build_snapshot(run_name: str, checkpoint: str) -> Path:
    os.environ["HF_HOME"] = "/tmp/hf"  # keep hub caches and xet logs off the volume so VOL.reload() works
    from huggingface_hub import snapshot_download

    src = ROOT / "runs" / run_name / "checkpoints" / checkpoint / "pretrained_model"
    dst = ROOT / "export" / run_name
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst / "policy", ignore=shutil.ignore_patterns("train_config.json"))
    # SmolVLM2 config, tokenizer and processor only: the VLM weights are inside policy/model.safetensors.
    snapshot_download(
        VLM_ID,
        local_dir=dst / "smolvlm2",
        allow_patterns=["*.json", "*.txt", "*.jinja", "*.model", "LICENSE*", "README.md"],
    )
    shutil.copy(
        snapshot_download("lerobot/smolvla_base", allow_patterns=["README.md"]) + "/README.md",
        dst / "policy" / "SMOLVLA_BASE_README.md",
    )
    step = (ROOT / "runs" / run_name / "checkpoints" / checkpoint).resolve().name
    (dst / "README.md").write_text(
        "---\nlicense: apache-2.0\nlibrary_name: lerobot\nbase_model: lerobot/smolvla_base\n"
        "datasets:\n- w3joe/reality-check-dataset\n---\n"
        "# Reality Check SmolVLA policy\n\n"
        f"Checkpoint: run `{run_name}`, step {step}.\n\n"
        "`policy/`: lerobot/smolvla_base (Apache-2.0) fine-tuned on w3joe/reality-check-dataset (MIT).\n"
        f"`smolvlm2/`: config, tokenizer and processor files of {VLM_ID} (Apache-2.0).\n"
    )
    VOL.commit()
    return dst


def _upload(dst: Path, hf_repo: str, run_name: str, step: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(hf_repo, repo_type="model", private=False, exist_ok=True)
    info = api.upload_folder(
        repo_id=hf_repo, folder_path=str(dst), commit_message=f"{run_name} step {step}", delete_patterns=["policy/*"]
    )
    api.create_tag(hf_repo, tag=f"{run_name}-step-{step}", revision=info.oid, exist_ok=True)
    return info.oid


@app.function(volumes={"/vol": VOL}, timeout=3600, secrets=HF_SECRETS)
def export(run_name: str = "smolvla_v1", hf_repo: str = "", checkpoint: str = "last"):
    dst = _build_snapshot(run_name, checkpoint)
    for p in sorted(dst.rglob("*")):
        if p.is_file():
            print(p.relative_to(dst), p.stat().st_size)
    if hf_repo:
        step = (ROOT / "runs" / run_name / "checkpoints" / checkpoint).resolve().name
        print("uploaded", _upload(dst, hf_repo, run_name, step), flush=True)


REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
)


def _checkpoint_complete(path: Path) -> bool:
    """LeRobot writes the processors after the weights; require every processor and its state files."""
    if not all((path / f).exists() for f in REQUIRED_FILES):
        return False
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        try:
            steps = json.loads((path / name).read_text()).get("steps", [])
        except json.JSONDecodeError:
            return False
        if any(st.get("state_file") and not (path / st["state_file"]).exists() for st in steps):
            return False
    return True


@app.function(volumes={"/vol": VOL}, timeout=24 * 3600, secrets=HF_SECRETS)
def watch(run_name: str = "smolvla_v1", hf_repo: str = "", final_step: int = 20000, poll_s: int = 120):
    """Rolling upload: push every new checkpoint of a run to hf_repo as a new commit, tagged by step.

    The tags on hf_repo are the upload ledger: steps at or below the newest tagged step are skipped.
    """
    import time

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(hf_repo, repo_type="model", private=False, exist_ok=True)
    prefix = f"{run_name}-step-"
    while True:
        done = {t.name[len(prefix):] for t in api.list_repo_refs(hf_repo).tags if t.name.startswith(prefix)}
        VOL.reload()
        ckpt_dir = ROOT / "runs" / run_name / "checkpoints"
        steps = sorted(p.name for p in ckpt_dir.iterdir() if p.name.isdigit()) if ckpt_dir.exists() else []
        latest = max((int(s) for s in done), default=-1)
        for step in steps:
            # Each upload moves main; only newer steps go up so main never rolls back to older weights.
            if int(step) <= latest or not _checkpoint_complete(ckpt_dir / step / "pretrained_model"):
                continue
            time.sleep(30)  # let the trainer finish writing, then look again
            VOL.reload()
            if not _checkpoint_complete(ckpt_dir / step / "pretrained_model"):
                continue
            oid = _upload(_build_snapshot(run_name, step), hf_repo, run_name, step)
            done.add(step)
            latest = int(step)
            print(f"uploaded step {step} -> {hf_repo}@{oid}", flush=True)
        if any(int(s) >= final_step for s in done):
            return
        time.sleep(poll_s)
