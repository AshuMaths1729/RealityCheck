"""Play the public tasks with the π0.5 policy on a Modal GPU: public engine, policy server and practice runner in one container.

    modal run training/modal_practice_pi05.py --hf-repo USER/reality-check-pi05 --revision TAG [--seeds 0-3]

RC_POLICY_DIR picks another policy checkout (default ../reality-check-policy).

Like `rc_runner.practice` against servers you start yourself, this skips the judged image, mounts and checks.
"""
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/root")
POLICY = Path(os.environ.get("RC_POLICY_DIR", HERE.parent / "reality-check-policy")) if modal.is_local() else Path("/root/policy")
BUNDLE = HERE / "reality-check-practice" if modal.is_local() else Path("/root/bundle")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "curl", "libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("lerobot[pi]==0.7.0", "huggingface_hub", "uv")
    .env({"HF_HOME": "/tmp/hf", "NVIDIA_DRIVER_CAPABILITIES": "all"})
    .add_local_dir(BUNDLE / "engine", "/root/bundle/engine", copy=True, ignore=["**/__pycache__", ".venv"])
    .add_local_dir(BUNDLE / "runner", "/root/bundle/runner", copy=True, ignore=["**/__pycache__", ".venv"])
    .add_local_dir(BUNDLE / "checks", "/root/bundle/checks", copy=True, ignore=["**/__pycache__", ".venv"])
    .run_commands("cd /root/bundle/engine && uv sync --frozen --no-dev", "cd /root/bundle/runner && uv sync --frozen --no-dev")
    .add_local_dir(POLICY, "/root/policy", ignore=["**/__pycache__", ".git"])
)
app = modal.App("rc-pi05-practice")
VOL = modal.Volume.from_name("rc-train")


@app.function(image=image, gpu="L40S", timeout=4 * 3600, cpu=8, memory=65536, volumes={"/vol": VOL})
def practice(hf_repo: str, revision: str = "main", seeds: str = "0-3", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture",
             journal: str = ""):
    """journal: write the runner's episode journals (with camera frames) to /vol/journals/<journal>."""
    import os
    import subprocess
    import sys

    from huggingface_hub import snapshot_download

    if journal:  # the runner restarts episode numbering: start from an empty directory
        import shutil
        if "/" in journal or journal in (".", ".."):
            raise SystemExit(f"--journal must be a plain directory name, got {journal!r}")
        shutil.rmtree(f"/vol/journals/{journal}", ignore_errors=True)
    snap = snapshot_download(hf_repo, revision=revision)
    engine_env = dict(os.environ, RC_ENGINE_HOST="127.0.0.1", RC_ENGINE_PORT="8090", RC_EMBODIMENT="ur12e_robotiq_2f140",
                      PATH=f"/root/bundle/engine/.venv/bin:{os.environ['PATH']}")
    engine = subprocess.Popen(["sh", "docker-entrypoint.sh"], cwd="/root/bundle/engine", env=engine_env)
    policy_env = dict(os.environ, RC_WEIGHTS_DIR=snap, PYTHONPATH="/root/policy:/root/policy/rc_sdk")
    policy = subprocess.Popen([sys.executable, "-m", "rc_sdk", "--port", "8080"], cwd="/root/policy", env=policy_env)
    try:
        # With a journal, keep full camera frames every 40 steps (the runner's default is none).
        entry = (["-c", "import sys, dataclasses, rc_runner.practice as p; "
                  "p.EpisodeSettings = dataclasses.dataclass(type('S', (p.EpisodeSettings,), "
                  "{'__annotations__': {'journal_image_every': int}, 'journal_image_every': 40})); sys.exit(p.main())"]
                 if journal else ["-m", "rc_runner.practice"])
        out = subprocess.run(
            ["/root/bundle/runner/.venv/bin/python", *entry, "--engine", "http://127.0.0.1:8090",
             "--policy", "http://127.0.0.1:8080", "--tasks", tasks, "--seeds", seeds, "--judged", "--ready-timeout", "1800",
             *(["--journal-dir", f"/vol/journals/{journal}"] if journal else [])],
            cwd="/root/bundle/runner", capture_output=True, text=True)
        print(out.stderr[-6000:])
        print(out.stdout)
        if out.returncode:
            raise SystemExit(f"practice runner exited with {out.returncode}")
    finally:
        if journal:
            VOL.commit()
        policy.terminate()
        engine.terminate()
