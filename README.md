# RealityCheck

Workspace for building and evaluating a camera-driven robot policy for the **Reality Check** hackathon (UR12e arm + Robotiq 2F-140 gripper performing fastener manipulation tasks in MuJoCo simulation and the real-arm final).

## Workspace Layout

- [`Notes.md`](Notes.md) — Detailed technical notes on the practice bundle, API contract, runtime constraints (`rc-policy-v13`), and `Cosmos3-Nano` post-training considerations.
- [`reality-check-practice/`](reality-check-practice/) — Official participant bundle:
  - [`starter/`](reality-check-practice/starter/) — Policy template (`manifest.json`, `policy/example.py`, `examples/smolvla/smolvla.py`, `scripts/selftest.py`)
  - [`engine/`](reality-check-practice/engine/) — MuJoCo 4.0.1 simulator of the real UR12e cell and public tasks
  - [`runner/`](reality-check-practice/runner/) & [`practice/`](reality-check-practice/practice/) — Local evaluation harness using the judged Docker image
  - [`docs/api.md`](reality-check-practice/docs/api.md) — Policy HTTP contract (`schema_version: 3`)
  - [`contestants/`](reality-check-practice/contestants/) — Rules, scoring, practice guide, submission rules, and known issues

## Key Specs at a Glance

- **Tasks:** 2 public (`bolt_to_tray`, `bolt_and_nut_to_fixture`) + 4 hidden (75% of total score), 4 repetitions each (24 total).
- **Observations (20 Hz):** `wrist`, `left`, `right` 640×360 RGB JPEGs (live + episode `goal` views), `instruction`, and `proprio` (6 joint positions/velocities, gripper `[0, 1]`, palm pose).
- **Actions:** `joint_delta` (6 joint increments clamped to `±0.05 rad/step` + absolute gripper `[0, 1]`) or `action_chunk` (1–16 steps).
- **Dataset:** [`w3joe/reality-check-dataset`](https://huggingface.co/datasets/w3joe/reality-check-dataset) (93 real UR12e episodes, LeRobot v3, 20 Hz, 640×360).
- **Judged Environment:** Offline `ghcr.io/lucasucal/rc-policy:v13` on NVIDIA RTX PRO 6000 (96 GB VRAM), Python 3.12.3, PyTorch 2.14.1, LeRobot 0.7.0, Transformers 5.22.2, Diffusers 0.39.0, MuJoCo 4.0.1. Weights loaded read-only from `/weights` (≤ 100 GiB public, ungated HF repo).

## Devin + Modal + Hugging Face Weights

We use **Devin** for most Modal GPU training/export jobs and Hugging Face model uploads.

- **Single public, ungated HF repo** (≤ 100 GiB): must include all weights, configs, tokenizers, and any base models in subfolders (mounted read-only at `/weights`, offline during judging).
- **Inference-only artifacts:** upload merged BF16/FP16 `safetensors` (no archives, binaries, optimizer states, or `.cache/`); keep original licence files and do not rewrite/delete pinned commits until results are final.
- **Upload & verify:**
  ```sh
  hf auth login
  hf upload <your-org>/<your-model> <OUT_DIR> .
  hf download <your-org>/<your-model> --revision <COMMIT_SHA> --local-dir /tmp/snapshot
  ```
- Full checklist and multi-model layout details: [`Notes.md`](Notes.md#6-devin--modal--hugging-face-weights-workflow).

## Quick Start

```sh
# Start the MuJoCo engine natively on macOS (port 8090)
cd reality-check-practice/engine && uv sync && MUJOCO_GL=cgl .venv/bin/python -m rc_engine

# Set up the practice runner (once)
(cd reality-check-practice/runner && uv sync --group practice)

# Run practice evaluation in the judged image
cd reality-check-practice
runner/.venv/bin/python -m practice run --repo /path/to/policy --model https://huggingface.co/your-org/your-model --seeds 0-3
```
