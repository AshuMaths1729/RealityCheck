"""Upload a LeRobot dataset from the rc-train volume to a private HF dataset repo.

    HF_TOKEN=... modal run training/modal_push_dataset.py --src datasets/rc_sim_expert_v2 --repo ashuMaths/rc-sim-expert-v2
"""
import os
from pathlib import Path

import modal

VOL = modal.Volume.from_name("rc-train")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]>=0.34")
app = modal.App("rc-push-dataset")


@app.function(image=image, volumes={"/vol": VOL}, cpu=8, memory=16384, timeout=6 * 3600,
              secrets=[modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else [])
def push(src: str, repo: str, private: bool = True):
    from huggingface_hub import HfApi

    if not Path(f"/vol/{src}/meta/info.json").exists():
        raise SystemExit(f"/vol/{src} is not a LeRobot dataset root (no meta/info.json)")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    if api.dataset_info(repo).private != private:  # create_repo leaves an existing repo's visibility unchanged
        raise SystemExit(f"{repo} exists with private={not private}; change its visibility on the Hub first")
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=f"/vol/{src}",
                      delete_patterns=["data/**", "videos/**", "meta/**"])  # drop shards a rebuild removed
    print(f"https://huggingface.co/datasets/{repo}", api.dataset_info(repo).sha)


@app.local_entrypoint()
def main(src: str = "datasets/rc_sim_expert_v2", repo: str = "ashuMaths/rc-sim-expert-v2", public: bool = False):
    push.remote(src, repo, private=not public)
