# Reality Check — Practice Repo & Cosmos3-Nano Notes

## 1. Repository Structure (`RealityCheck/reality-check-practice/`)

| Folder / File | Purpose |
|---|---|
| `README.md`, `AGENTS.md` | Quick start and agent orientation |
| `contestants/RULES.md` | Rules, tasks, scoring formula, scene variation, action & resource limits |
| `contestants/PRACTICE.md` | Local simulator setup (`engine/` + `practice` runner) |
| `contestants/SUBMIT.md` | Packaging code + HF weights, offline/sandbox rules, error codes |
| `contestants/KNOWN-ISSUES.md` | Installed packages in `rc-policy-v13` and known runtime issues (KSI-*) |
| `docs/api.md` | Policy HTTP contract (`schema_version: 3`), kinematics, `/act` budget math |
| `starter/` | Template to copy into your public GitHub policy repo (`manifest.json`, `policy/example.py`, `examples/smolvla/smolvla.py`, `scripts/selftest.py`) |
| `engine/` | MuJoCo 4.0.1 simulator of the real UR12e + Robotiq 2F-140 cell, assets, and public tasks |
| `runner/` & `practice/` | Local evaluation harness running your policy in the exact judged Docker image |
| `runtime/` | `release.json` (`rc-policy-v13`) and locked package lists (`locks/requirements.amd64.txt`) |

---

## 2. Tasks, Scoring, and Data

- **Hardware simulated:** UR12e arm + Robotiq 2F-140 gripper on a pedestal beside a 2.5 × 1.06 m wooden table (base plane 0.187 m above tabletop) with a cyan 3D-printed fixture (tray, 3 chamfered bolt holes, 3 hex nut pockets) and grey PLA fasteners (ISO hex bolts M16×50, M24×70, M30×100; hex nuts M24, M30, M36; M33 washer; M12–M20 clutter).
- **Evaluation:** **6 tasks × 4 repetitions = 24 repetitions**
  - **2 public tasks** (weight 1 each, 25% of total):
    - `bolt_to_tray` (M30×100 bolt on even seeds, M33 washer on odd seeds)
    - `bolt_and_nut_to_fixture` (smaller M16×50 bolt + matching nut, either order)
  - **4 hidden tasks** (weight 1.5 each, 75% of total): anonymous IDs `"1"`–`"4"`, using parts from the same parts package.
  - **Scoring:** `70 + precision × (5 + speed_bonus)` on completion (`speed_bonus = 10 × log2(1200 / t)`), `<15` pts for partial progress. Top 3 teams run their best submission unchanged on the **real arm**.
- **Provided Dataset:** [`w3joe/reality-check-dataset`](https://huggingface.co/datasets/w3joe/reality-check-dataset) (MIT, LeRobot v3, 93 real UR12e episodes at 20 Hz, `wrist`/`left`/`right` 640×360).
  - `observation.state`: 6 arm joint positions (rad) in `[shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3]` order + gripper `[0, 1]` (0 closed, 1 open).
  - `action`: next **absolute** joint positions + gripper command.
  - Episodes start at `HOME_Q = [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]`.
  - Additional sim demonstrations can be generated locally with `engine/`.

---

## 3. Policy API Contract (`schema_version: 3`)

- **Input (`POST /act` at 20 Hz, max 1,200 steps / 60 sim-s per repetition):**
  - `episode_id`, `step`, `task_id`, `instruction` (phrasing varies per episode)
  - `images`: `wrist`, `left`, `right` (640×360 base64 RGB JPEGs)
  - `goal`: 3 finished-scene images (`wrist`, `left`, `right`) of the exact episode target state (constant across the episode)
  - `proprio`: `joint_pos` (6), `joint_vel` (6), `gripper` (`[0, 1]`), `ee_pos`, `ee_quat` (`wxyz` in UR `base_link`)
- **Output:**
  - Single `joint_delta`: 6 joint increments clamped to `±0.05 rad/step` (1 rad/s) + absolute `gripper` target in `[0, 1]`.
  - Or `action_chunk`: list of **1–16** `joint_delta` actions.
  - **Target tracking subtlety:** Deltas add to the simulator's **commanded target** (starting from `HOME_Q` at step 0), *not* `proprio.joint_pos`. Since the real dataset stores absolute joint targets, convert carefully when computing deltas.
  - Joint target limits: `±2π` rad (`±160°` for elbow); TCP and elbow speed scaled down if `> 1.5 m/s`.
- **`/act` Timing Budget (90 s cumulative per repetition, including transport):**
  - 1 action/call → 1,200 calls → **75 ms/call**
  - 4 actions/call → 300 calls → **300 ms/call**
  - 16 actions/call (`action_chunk` max) → 75 calls → **1,200 ms/call**

---

## 4. Judged Runtime & Constraints (`rc-policy-v13`)

- **GPU:** NVIDIA RTX PRO 6000 Blackwell Server Edition (**96 GB VRAM**, `amd64`, CUDA 13, Python 3.12.3).
- **Pre-installed packages:** `torch 2.14.1`, `torchvision 0.29.1`, `triton 3.8.0`, `transformers 5.22.2`, `lerobot 0.7.0`, `diffusers 0.39.0`, `accelerate 1.16.0`, `peft 0.22.0`, `bitsandbytes 0.50.2`, `timm 1.0.31`, `safetensors 0.8.0`, `mujoco 4.0.1`, `mink 1.4.0`, `ikpy 4.5.0`, `open3d 0.20.0`, `ultralytics 8.4.216`, `natten 0.21.7` (`flex-fna` backend).
- **Not installed:** `flash_attn` (use PyTorch SDPA `attn_implementation="sdpa"`), compiled NATTEN kernels, TensorFlow. Nothing is `pip install`ed from your submission repo; pure-Python code can be vendored.
- **Sandbox & limits:**
  - Offline (`HF_HUB_OFFLINE=1`); load all models/tokenizers/configs from `/weights` (`RC_WEIGHTS_DIR`, read-only).
  - `/scratch` (8 GB tmpfs) is the only writable path.
  - Single **public, ungated** Hugging Face model repo, **≤ 100 GiB** snapshot; no archives or native binaries.
  - **90 min total judged run** (includes fresh HF download + **6 policy container restarts**, one per task; 30 min load+warmup limit per start).
  - Code repo: public GitHub, Python-only, ≤ 200 MB total, ≤ 20 MB/file.

---

## 5. `Cosmos3-Nano` Fit & Post-Training Notes for UR12e + Robotiq 2F-140

- **Model:** `nvidia/Cosmos3-Nano` (~16B parameter Mixture-of-Transformers omnimodal world model; OpenMDW-1.1 license permits public HF redistribution).
- **Embodiment mapping:** Standard **7-DoF** state/action space (6 UR12e joints + 1 normalized Robotiq 2F-140 gripper opening) + 3 RGB cameras (`wrist`, `left`, `right`). Re-initialize embodiment action modules (`--policy.load_action_modules=false` in LeRobot) when adapting to UR12e.
- **Post-training toolchains:**
  - **Hugging Face LeRobot** (`lerobot/Cosmos3-Nano` / `lerobot-train` with `accelerate` + FSDP2) — natively reads LeRobot v3 datasets.
  - **NVIDIA `cosmos-framework`** (`NVIDIA/cosmos-framework`, `cosmos_framework.posttrain`) — supports FSDP/TP/CP/PP, LoRA, and LeRobot/WebDataset adapters.
  - **Lighter alternative:** `lerobot/Cosmos3-Edge` uses the same pipeline with lower compute and inference latency.
- **Competition feasibility & key risks to verify:**
  - **Fits VRAM & weight cap:** ~34–38 GB in BF16 fits comfortably on the 96 GB RTX PRO 6000 and under the 100 GiB HF snapshot cap.
  - **Dependencies:** `cosmos_framework` is not pre-installed in `rc-policy-v13` — verify whether `lerobot 0.7.0` includes `cosmos3` or vendor pure-Python inference code using PyTorch SDPA (no `flash_attn`).
  - **Latency:** Must use **`action_chunk` (up to 16 steps)** to stay within the 90 s/rep `/act` budget (~1.2 s/call).
  - **Download + 6× restarts:** A ~35 GB download + 6 model loads must fit inside the 90-minute total judged run budget.
  - **Training compute:** Full SFT of 16B video+action takes multi-GPU H100/H200 (FSDP2/bf16); use LoRA (merged before upload) or `Cosmos3-Edge` if training compute is limited.

---

## 6. Devin + Modal + Hugging Face Weights Workflow

We use **Devin** for most Modal GPU jobs and Hugging Face model operations (pulling base checkpoints, post-training/exporting on Modal, and uploading final weights to HF).

### Hugging Face Repository Rules (Mandatory for Judging)
- **Public & ungated:** Must be your team's own **public, ungated** Hugging Face model repo (gated repos are rejected even if you have access).
- **Single self-contained repo:** Put **everything** your policy loads into that one repo—model weights, `config.json`, tokenizers, processors, and any base/auxiliary models in subfolders (e.g., `/weights/base`, `/weights/policy`). Do not rely on image caches or hub IDs (`HF_HUB_OFFLINE=1` during judging).
- **Rewrite internal hub IDs:** Any config field that points to a hub ID (e.g. `vlm_model_name`, `base_model_name_or_path` in `adapter_config.json`) must be updated to point to the local `/weights/...` path.
- **LoRA / QLoRA:** Upload the **merged** BF16/FP16 model, or place both base + adapter in subfolders and load both by `/weights/...` path.
- **Allowed formats:** `safetensors` recommended (`.pt`/`.pth`/`.bin`/`.ckpt` allowed; `torch.load` defaults to `weights_only=True`). **Rejected:** archives (`.zip`, `.tar`, `.gz`, `.7z`), TensorRT engines (`.engine`, `.plan`, `.trt`), compiled GPU code (`.ptx`, `.cubin`, `.fatbin`), native binaries (`.so`, `.dll`).
- **Size & download budget:** **≤ 100 GiB** per snapshot. Every judged run downloads the pinned commit fresh and download time counts toward the **90-minute** run deadline—publish an **inference-only branch/revision** (strip optimizer states, training logs, and `.cache/`) to keep downloads fast.
- **Keep pinned commits intact:** Keep the repo public/ungated and never delete or force-push/rewrite the submitted commit SHA until results are final (`weights_unavailable` is a charged failure).
- **Licences:** Only re-upload models whose licence permits public redistribution (e.g., Apache-2.0, MIT, OpenMDW-1.1) and keep their licence/attribution files alongside the weights.

### Upload & Verification Commands (Devin / Modal / Local)

```sh
# 1. Authenticate (use HF write token; on Modal pass HF_TOKEN as a Modal Secret)
pip install -U huggingface_hub
hf auth login

# 2. Upload inference-only directory to your public HF model repo
hf upload <your-org>/<your-model> <OUT_DIR> .

# 3. Verify the exact pinned revision locally / in practice before submitting
hf download <your-org>/<your-model> --revision <COMMIT_SHA_OR_BRANCH> --local-dir /tmp/snapshot
python3 scripts/selftest.py --weights /tmp/snapshot
runner/.venv/bin/python -m practice run \
  --repo /path/to/policy \
  --model https://huggingface.co/<your-org>/<your-model> \
  --revision <COMMIT_SHA_OR_BRANCH>
```

### Multi-Model Layout Example (`/weights`)
```text
<your-org>/<your-model>/
├── base_model/           # loaded from /weights/base_model
├── policy/               # loaded from /weights/policy
└── LICENSE               # original model licence(s)
```
In policy code, always resolve via:
```python
WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
```

---

## 7. Useful Local Commands

```sh
# 1. Start MuJoCo engine natively on macOS (port 8090)
cd RealityCheck/reality-check-practice/engine && uv sync && MUJOCO_GL=cgl .venv/bin/python -m rc_engine

# 2. Create practice runner venv (once)
(cd RealityCheck/reality-check-practice/runner && uv sync --group practice)

# 3. Run starter selftest (inside your copied policy repo)
python3 scripts/selftest.py --weights /path/to/snapshot

# 4. Run full practice eval in the judged image
runner/.venv/bin/python -m practice run --repo /path/to/policy --model https://huggingface.co/your-org/your-model --seeds 0-3
```
