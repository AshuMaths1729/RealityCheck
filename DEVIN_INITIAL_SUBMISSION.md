# Devin Task Brief: Reality Check — Initial Submission (v1 Baseline)

## Objective

Build, train, package, and verify our **initial v1 policy submission** for the **Reality Check** robotics hackathon (UR12e arm + Robotiq 2F-140 gripper) using the dataset and pretrained model enlisted in `reality-check-practice/contestants/RULES.md`:

- **Base Model:** `lerobot/smolvla_base` (Apache-2.0) + its VLM backbone `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (Apache-2.0)
- **Training Dataset:** `w3joe/reality-check-dataset` (`revision="v3.0"`, MIT — 93 real UR12e episodes, 20 Hz, 640×360 `wrist`/`left`/`right` cameras, LeRobot v3 format)
- **Compute:** Train & export on **Modal** (H100 / A100), upload inference-only weights to our **public, ungated Hugging Face model repo**, and push Python policy code to our **public GitHub policy repo**.

> **Why SmolVLA for v1:** `lerobot==0.7.0` is pre-installed in the judged image (`rc-policy-v13`), Apache-2.0 allows public HF redistribution, training takes ~15–30 min on 1× Modal H100, snapshot size is ~1.5–2 GB (fast download + 6× restarts inside the 90-min judged run), and inference is fast enough to easily stay under the 90 s/rep `/act` budget. (We will iterate to larger models like FLUX 3 Action / Cosmos 3 once v1 is verified on the leaderboard.)

---

## Hard Competition Constraints (Must Respect)

1. **Judged Runtime (`ghcr.io/lucasucal/rc-policy:v13`):**
   - Hardware: NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM), `amd64`, CUDA 13, Python 3.12.3.
   - Pre-installed: `torch==2.14.1`, `transformers==5.22.2`, `lerobot==0.7.0`, `diffusers==0.39.0`, `accelerate==1.16.0`, `peft==0.22.0`, `safetensors==0.8.0`, `mujoco==4.0.1`.
   - **No `flash_attn`:** Must use PyTorch SDPA (`attn_implementation="sdpa"`).
   - **Nothing is `pip install`ed** from the code repo at judging time.
2. **Strictly Offline (`HF_HUB_OFFLINE=1`):**
   - Everything loaded at runtime must live inside **one public, ungated Hugging Face model repo** mounted read-only at `/weights` (`RC_WEIGHTS_DIR`).
   - Any internal config reference to a hub ID (notably `vlm_model_name` in SmolVLA's `config.json`) **must** point to `/weights/...`.
   - `/scratch` (8 GB tmpfs) is the only writable directory.
3. **Weights & Code Packaging:**
   - HF repo: **public, ungated**, ≤ 100 GiB, `safetensors` preferred, **no** `.zip`/`.tar`/`.gz`/`.so`/`.engine` files, no optimizer states or `.cache/`, include original `LICENSE` files. Do **not** delete or force-push the submitted commit SHA until results are final.
   - GitHub repo: **public**, Python source only (no weights, ≤ 20 MB/file, ≤ 200 MB total), `manifest.json` with `"contract": "v0"` and `"schema_version": 3`.

---

## Step-by-Step Execution Plan

### Step 1: Inspect `w3joe/reality-check-dataset` on Modal
Before launching training, inspect the dataset metadata so camera keys and feature shapes match 100%:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

meta = LeRobotDatasetMetadata("w3joe/reality-check-dataset", revision="v3.0")
print("FPS:", meta.fps)
print("Episodes:", meta.total_episodes)
print("Tasks:", meta.tasks)
print("Features:", {k: v["shape"] for k, v in meta.features.items()})
```

Verify from `RULES.md`:
- `observation.state`: shape `(7,)` → 6 arm joints in radians (`shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3`) + 1 gripper opening (`0` closed, `1` open).
- `action`: shape `(7,)` → next **absolute** joint positions (6) + gripper command (`[0, 1]`).
- Three 640×360 RGB camera keys (`wrist`, `left`, `right` — note the exact `observation.images.*` key names printed above).

---

### Step 2: Fine-Tune `lerobot/smolvla_base` on Modal

Run training on a Modal GPU (1× H100 or A100-80GB) using **`lerobot==0.7.0`** (matching the judged image so checkpoint configs/preprocessors load cleanly without version drift):

```sh
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=w3joe/reality-check-dataset \
  --dataset.revision=v3.0 \
  --rename_map='{"<DATASET_WRIST_KEY>": "observation.images.camera1", "<DATASET_LEFT_KEY>": "observation.images.camera2", "<DATASET_RIGHT_KEY>": "observation.images.camera3"}' \
  --policy.chunk_size=16 \
  --policy.n_action_steps=16 \
  --batch_size=32 \
  --steps=20000 \
  --save_freq=5000 \
  --output_dir=/vol/outputs/smolvla_ur12e_v1
```

> **Notes:**
> - Replace `<DATASET_*_KEY>` with the exact keys from Step 1 (if the dataset already uses `observation.images.wrist`/`left`/`right`, keep that exact mapping documented for Step 4).
> - Confirm `chunk_size=16` (matches the Reality Check API's max `action_chunk` length of 16) and `bf16` mixed precision if supported by the `lerobot-train` flags in `0.7.0`.
> - Log training loss to verify convergence; take the final (or best) `pretrained_model/` checkpoint directory (do **not** upload `training_state/`).

---

### Step 3: Assemble Self-Contained Offline Weights & Upload to Hugging Face

Prepare a clean inference-only directory `OUT/` with the following layout:

```text
OUT/
├── policy/               # contents of checkpoints/last/pretrained_model/ (safetensors + config + pre/post processors)
├── smolvlm2/             # full snapshot of HuggingFaceTB/SmolVLM2-500M-Video-Instruct
└── LICENSE               # Apache-2.0 licence/attribution for smolvla_base + SmolVLM2
```

1. Download the VLM backbone:
   ```sh
   hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --local-dir OUT/smolvlm2
   ```
2. **Patch `OUT/policy/config.json`** so there are zero online hub references and no FlashAttention:
   - Set `"vlm_model_name": "/weights/smolvlm2"`
   - If any `attn_implementation` field is `"flash_attention_2"`, change it to `"sdpa"`.
   - Check `OUT/policy/` JSON files (`grep -rn "HuggingFaceTB\|lerobot/" OUT/policy/`) to confirm no remaining hub IDs are loaded at inference time.
3. Remove any `.cache/` directories or optimizer/training state files.
4. Upload to our **public, ungated** Hugging Face model repo:
   ```sh
   hf upload <HF_ORG>/<HF_MODEL_REPO> OUT .
   ```
5. Record the exact **40-character commit SHA** of the uploaded snapshot.

---

### Step 4: Implement the Policy Repository (from `starter/`)

Create our public GitHub policy repository from a copy of `reality-check-practice/starter/`:

1. Set `manifest.json`:
   ```json
   {
     "contract": "v0",
     "schema_version": 3,
     "entry_point": "policy.smolvla_ur12e:SmolVLAUR12ePolicy"
   }
   ```
2. Create `policy/smolvla_ur12e.py` (modeled on `starter/examples/smolvla/smolvla.py`), fixing **all four** critical items that the bare starter example omits:
   - **Offline Loading from `/weights`:**
     - Resolve `WEIGHTS = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")`.
     - Load `PreTrainedConfig.from_pretrained(WEIGHTS / "policy")`, explicitly set `config.vlm_model_name = str(WEIGHTS / "smolvlm2")` and `config.device = device`, and load `SmolVLAPolicy.from_pretrained(WEIGHTS / "policy", config=config)` + `make_pre_post_processors(...)`.
     - Never fall back to downloading from the Hub.
   - **Exact 7-dim `observation.state` & Camera Mapping:**
     - `observation.state = torch.tensor(obs["proprio"]["joint_pos"] + [obs["proprio"]["gripper"]], dtype=torch.float32)` (7 values, matching `w3joe/reality-check-dataset`).
     - Decode `obs["images"]["wrist"]`, `obs["images"]["left"]`, `obs["images"]["right"]` (640×360 RGB JPEGs → float32 CHW in `[0, 1]`) into the exact `camera1`/`camera2`/`camera3` keys used during training.
     - Pass `"task": obs["instruction"]`.
   - **Absolute Action → `joint_delta` with Commanded-Target Tracking (CRITICAL — see `docs/api.md`):**
     - `w3joe/reality-check-dataset` predicts **absolute** joint positions `pred_q` (6) + `pred_gripper` (1), whereas `/act` expects **`joint_delta`** added to the simulator's **commanded target** (not `proprio.joint_pos`).
     - Maintain `self._target_q` per episode, resetting to `HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307], dtype=np.float64)` whenever `episode_id != self._episode or step == 0`.
     - For each predicted step `(pred_q, pred_gripper)`:
       ```python
       JOINT_LIMITS = np.array([6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319])
       delta = np.clip(pred_q - self._target_q, -0.05, 0.05)
       next_target = np.clip(self._target_q + delta, -JOINT_LIMITS, JOINT_LIMITS)
       applied_delta = next_target - self._target_q
       self._target_q = next_target
       gripper = float(np.clip(pred_gripper, 0.0, 1.0))
       ```
   - **Return `action_chunk` (8–16 steps) for `/act` Budget Efficiency:**
     - Call `self.policy.predict_action_chunk(batch)` (or step through the chunk) and return:
       ```python
       {"type": "action_chunk", "actions": [{"type": "joint_delta", "values": ..., "gripper": ...}, ...]}
       ```
       with 8–16 actions per `/act` call (cuts `/act` calls from 1,200 down to 75–150 per repetition, well within the 90 s cumulative `/act` budget).
     - Memoize `(episode_id, step)` so duplicate requests are idempotent.

---

### Step 5: Verification Before Submission

Run both checks on the **exact pinned HF commit SHA** before handing off:

1. **Offline Self-Test (must print `ALL PASS`):**
   ```sh
   hf download <HF_ORG>/<HF_MODEL_REPO> --revision <COMMIT_SHA> --local-dir /tmp/snapshot
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 scripts/selftest.py --weights /tmp/snapshot
   ```
2. **Practice Run in Judged Image (`rc-policy-v13`) on Public Tasks (if Docker + GPU available):**
   ```sh
   runner/.venv/bin/python -m practice run \
     --repo /path/to/policy-repo \
     --model https://huggingface.co/<HF_ORG>/<HF_MODEL_REPO> \
     --revision <COMMIT_SHA> \
     --seeds 0-3
   ```

---

## Deliverables to Report Back

Please reply with:
1. **GitHub Policy Repo URL** + commit SHA
2. **Hugging Face Model Repo URL** + 40-character commit SHA + total snapshot size
3. **Training summary** (dataset keys verified, steps, final loss, Modal GPU & wall time)
4. **`selftest.py` result** (`ALL PASS` confirmation under `HF_HUB_OFFLINE=1`)
5. **`practice run` summary** (if run: `VERDICT:` line, per-task scores, `/act` p50/p95 ms, peak CPU+GPU memory)
