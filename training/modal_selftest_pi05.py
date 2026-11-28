"""Self-test the π0.5 policy repo against an HF snapshot on a Modal GPU, and time act().

    modal run training/modal_selftest_pi05.py --policy-repo ../reality-check-policy --hf-repo USER/reality-check-pi05 --revision TAG
"""
from pathlib import Path

import modal

POLICY = Path(__file__).resolve().parents[2] / "reality-check-policy" if modal.is_local() else Path("/root/policy")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .pip_install("lerobot[pi]==0.7.0", "huggingface_hub")
    .env({"HF_HOME": "/tmp/hf", "PYTHONPATH": "/root/policy:/root/policy/rc_sdk"})
    .add_local_dir(POLICY, "/root/policy", ignore=["**/__pycache__", ".git"])
)
app = modal.App("rc-pi05-selftest")


@app.function(image=image, gpu="L40S", timeout=3600, cpu=8, memory=65536)
def selftest(hf_repo: str, revision: str = "main"):
    import base64
    import io
    import subprocess
    import sys
    import time

    import numpy as np
    from huggingface_hub import snapshot_download
    from PIL import Image

    snap = snapshot_download(hf_repo, revision=revision)
    out = subprocess.run([sys.executable, "scripts/selftest.py", "--weights", snap], cwd="/root/policy",
                         capture_output=True, text=True)
    print(out.stdout[-4000:], out.stderr[-3000:])

    import os
    os.environ["RC_WEIGHTS_DIR"] = snap
    sys.path.insert(0, "/root/policy")
    from policy.pi05_rc import Pi05RealityCheck

    pol = Pi05RealityCheck()
    pol.load()
    buf = io.BytesIO()
    Image.fromarray(np.full((360, 640, 3), 128, np.uint8)).save(buf, format="JPEG")
    img = base64.b64encode(buf.getvalue()).decode()
    obs = {"episode_id": "t", "instruction": "Put the bolt in the tray.", "images": {v: img for v in ("wrist", "left", "right")},
           "proprio": {"joint_pos": [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307], "gripper": 1.0}}
    times = []
    for i in range(6):
        obs["step"] = i * 16
        t = time.perf_counter()
        r = pol.act(obs)
        times.append(time.perf_counter() - t)
    print("act seconds:", [round(t, 3) for t in times], "chunk", len(r["actions"]), r["actions"][0])
