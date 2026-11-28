"""Offline comparison of SmolVLA checkpoints on dataset frames (action error, gripper error, GPU latency).

    modal run training/modal_eval_smolvla.py --run-name smolvla_v1 --steps 005000,010000 --samples 300
"""
import json
from pathlib import Path

import modal

VOL = modal.Volume.from_name("rc-train", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install("lerobot[smolvla,dataset]==0.7.0", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
)
app = modal.App("rc-smolvla-eval", image=image)
CAMS = {"wrist": "camera1", "left": "camera2", "right": "camera3"}
CHUNK = 16


@app.function(gpu="H100", volumes={"/vol": VOL}, timeout=3600)
def evaluate(run_name: str = "smolvla_v1", steps: str = "005000,010000", samples: int = 300, seed: int = 0):
    import time

    import numpy as np
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    ds = LeRobotDataset(
        "w3joe/reality-check-dataset", revision="v3.0", delta_timestamps={"action": [i / 20 for i in range(CHUNK)]}
    )
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(samples, len(ds)), replace=False)
    items = [ds[int(i)] for i in idx]
    print("image shape", tuple(items[0]["observation.images.wrist"].shape), flush=True)

    results = {}
    for step in steps.split(","):
        path = Path(f"/vol/runs/{run_name}/checkpoints/{step}/pretrained_model")
        policy = SmolVLAPolicy.from_pretrained(str(path)).to("cuda").eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path),
                                             preprocessor_overrides={"device_processor": {"device": "cuda"}})
        joint_err, grip_err, first_err, lat = [], [], [], []
        for it in items:
            frame = {"observation.state": it["observation.state"], "task": it["task"]}
            for view, cam in CAMS.items():
                frame[f"observation.images.{cam}"] = it[f"observation.images.{view}"]
            torch.cuda.synchronize(); t = time.perf_counter()
            with torch.inference_mode():
                pred = post(policy.predict_action_chunk(pre(frame)))
            torch.cuda.synchronize(); lat.append(time.perf_counter() - t)
            pred = pred.reshape(-1, pred.shape[-1])[:CHUNK].float().cpu().numpy()
            gt = it["action"][:CHUNK].numpy()
            valid = ~it["action_is_pad"][:CHUNK].numpy()
            joint_err.append(np.abs(pred[valid, :6] - gt[valid, :6]).mean())
            first_err.append(np.abs(pred[0, :6] - gt[0, :6]).mean())
            grip_err.append(np.abs(pred[valid, 6] - gt[valid, 6]).mean())
        results[step] = {
            "joint_mae_rad": float(np.mean(joint_err)),
            "first_action_joint_mae_rad": float(np.mean(first_err)),
            "gripper_mae": float(np.mean(grip_err)),
            "latency_ms_p50": float(np.median(lat[1:]) * 1000),
            "latency_ms_first": float(lat[0] * 1000),
        }
        print(step, json.dumps(results[step]), flush=True)
    gt_all = np.stack([it["action"][0].numpy() for it in items])
    st_all = np.stack([it["observation.state"].numpy() for it in items])
    print("hold-still baseline joint_mae_rad", float(np.abs(gt_all[:, :6] - st_all[:, :6]).mean()))
    print("dataset gripper action range", float(gt_all[:, 6].min()), float(gt_all[:, 6].max()),
          "state gripper range", float(st_all[:, 6].min()), float(st_all[:, 6].max()))
    return results
