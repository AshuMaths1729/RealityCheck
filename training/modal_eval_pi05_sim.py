"""Offline action error of π0.5 checkpoints on held-out simulator demos (PinkyyyC/reality-check-sim-mixed, private).

    modal run training/modal_eval_pi05_sim.py --revisions pi05_v1-step-005000,pi05_sim_v1-step-002500

Needs Modal Secret `hf-sim-data` (HF_TOKEN that can read the dataset). Episodes 90+ are the sim demos.
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .pip_install("lerobot[pi,dataset]==0.7.0", "huggingface_hub")
    .env({"HF_HOME": "/tmp/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
)
app = modal.App("rc-pi05-eval-sim")
DATASET = "PinkyyyC/reality-check-sim-mixed"
CAMERAS = {"left": "observation.images.base_0_rgb", "wrist": "observation.images.left_wrist_0_rgb",
           "right": "observation.images.right_wrist_0_rgb"}
CHUNK = 16


@app.function(image=image, gpu="L40S", timeout=3 * 3600, cpu=8, memory=65536, secrets=[modal.Secret.from_name("hf-sim-data")])
def evaluate(hf_repo: str = "ashuMaths/reality-check-pi05", revisions: str = "pi05_v1-step-005000", n_episodes: int = 20,
             n_frames: int = 200):
    import os

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    meta = LeRobotDatasetMetadata(DATASET)
    episodes = [int(e) for e in np.linspace(90, meta.total_episodes - 1, n_episodes)]
    ds = LeRobotDataset(DATASET, episodes=episodes, delta_timestamps={"action": [i / meta.fps for i in range(CHUNK)]})
    idx = np.random.default_rng(0).choice(len(ds), size=min(n_frames, len(ds)), replace=False)
    samples = [ds[int(i)] for i in idx]
    print(f"{len(samples)} frames from sim episodes {episodes}")

    def report(name, preds):
        j, g, j0 = [], [], []
        for s, p in zip(samples, preds):
            valid = ~s["action_is_pad"].numpy()
            gt = s["action"].numpy()[valid]
            p = p[: len(gt)]
            j.append(np.abs(p[:, :6] - gt[:, :6]).mean())
            j0.append(np.abs(p[0, :6] - gt[0, :6]).mean())
            g.append(np.abs(p[:, 6] - gt[:, 6]).mean())
        print(f"{name:32s} joint MAE {np.mean(j):.4f} rad | first-action {np.mean(j0):.4f} rad | gripper MAE {np.mean(g):.3f}")

    hold = [np.repeat(np.concatenate([s["observation.state"].numpy()[:6], [0.8]])[None], CHUNK, 0) for s in samples]
    report("hold still (gripper open)", hold)

    device = "cuda"
    for rev in [r for r in revisions.split(",") if r]:
        root = snapshot_download(hf_repo, revision=rev, token=False)
        pdir, tok = os.path.join(root, "pi05"), os.path.join(root, "paligemma_tokenizer")
        cfg = PreTrainedConfig.from_pretrained(pdir)
        cfg.device, cfg.text_tokenizer_name, cfg.compile_model = device, tok, False
        policy = PI05Policy.from_pretrained(pdir, config=cfg).to(device).eval()
        pre, post = make_pre_post_processors(cfg, pretrained_path=pdir, preprocessor_overrides={
            "device_processor": {"device": device}, "tokenizer_processor": {"tokenizer_name": tok}})
        preds = []
        for s in samples:
            frame = {"observation.state": s["observation.state"].float(), "task": s["task"]}
            for view, key in CAMERAS.items():
                frame[key] = s[f"observation.images.{view}"].float()
            with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
                a = policy.predict_action_chunk(pre(frame))
            preds.append(post(a.float()).reshape(-1, a.shape[-1])[:CHUNK].float().cpu().numpy())
        report(rev, preds)
        del policy
        torch.cuda.empty_cache()
