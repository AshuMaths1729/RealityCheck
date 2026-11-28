# What's in the image

Last updated: 2026-11-28

What the judged policy image (NVIDIA RTX PRO 6000, amd64, Python 3.12.3, CUDA 13) gives your policy, and the rules it runs under. When a failed run matches one of the KSI entries below, your submission page links to it (not for failures during the hidden tasks). IDs are stable and never reused.

## Packages

| Area | Packages |
|---|---|
| PyTorch | torch 2.14.1, torchvision 0.29.1, triton 3.8.0 |
| Models | transformers 5.22.2, lerobot 0.7.0, diffusers 0.39.0, accelerate 1.16.0, peft 0.22.0, timm 1.0.31, safetensors 0.8.0, huggingface-hub 1.33.0, bitsandbytes 0.50.2, einops 0.8.2 |
| JAX | jax 0.12.1, flax 0.12.12, keras 3.15.1 (`KERAS_BACKEND=jax`) |
| ONNX | onnxruntime-gpu 1.32.0 |
| Robotics and vision | mujoco 4.0.1 (`MUJOCO_GL=egl`), mink 1.4.0, ikpy 4.5.0, opencv-contrib-python-headless 4.13.0.92, open3d 0.20.0, pillow 13.0.0 |
| Numerics | numpy 2.2.6, scipy 1.18.1, scikit-learn 1.9.1 |
| Serving | fastapi 0.165.0, uvicorn 0.54.0 |

Package pins: [`runtime/locks/requirements.amd64.txt`](../runtime/locks/requirements.amd64.txt) and the separate [`requirements.natten.txt`](../runtime/locks/requirements.natten.txt) (judging). Practice on arm64 uses [`requirements.arm64.txt`](../runtime/locks/requirements.arm64.txt) and the same NATTEN pin.

Not included: FlashAttention, compiled NATTEN kernels and TensorFlow (below), and other packages outside those pins. NATTEN 0.21.7 is included with the PyTorch Flex Attention backend.

The image also contains torchvision ResNet compatibility checkpoints. Include every checkpoint your policy
uses in your submitted model repository and load it from `/weights`; do not rely on image caches.

## KSI-030 - FLUX 3 Action and NATTEN

- Symptom: FLUX 3 Action cannot import NATTEN in the older v12 image, or a policy requests compiled NATTEN kernels that are not shipped.
- Workaround: use the published v13 image and NATTEN's PyTorch `flex-fna` backend. Test memory use and response time with your actual inputs in practice; transformer SDPA alone does not replace the video VAE's NATTEN dependency.
- Status: the v13 image includes NATTEN 0.21.7 with its PyTorch `flex-fna` backend. The compiled NATTEN kernels are not included. The previous v12 image does not include NATTEN.
- FLUX 3 Action: an official SO-101 checkpoint loaded and produced a finite synthetic action on RTX PRO 6000 using this backend. Larger inputs can consume more memory, and full-episode performance depends on the policy; check it in practice. Selecting PyTorch SDPA for transformer attention alone does not replace the video VAE's separate NATTEN dependency. See [BFL setup](https://github.com/black-forest-labs/flux-action/blob/main/docs/setup.md).

## KSI-003 - FlashAttention is not in the image: use SDPA

- Symptom: `No module named 'flash_attn'`, or "FlashAttention2 has been toggled on, but it cannot be used".
- Workaround: `attn_implementation="sdpa"` (also in `config.json`); see [flash-attention to PyTorch SDPA](SUBMIT.md#flash-attention-to-pytorch-sdpa).

## KSI-006 - TensorFlow is not in the image

- Symptom: `No module named 'tensorflow'`.
- Workaround: convert the model to PyTorch or JAX; Keras 3 runs on JAX or torch.

## KSI-009 - Offline: load everything from `/weights`

- Symptom: `LocalEntryNotFoundError`, "offline mode", `Can't load tokenizer`, or connection errors to huggingface.co or other hosts.
- Workaround: the policy has no network. Put every file it loads in your one model repo and load it by path from `/weights`, including configs that name a hub id ([your model](SUBMIT.md#your-model)).

## KSI-013 - `/scratch` is the only writable path

- Symptom: `Read-only file system` or `[Errno 30]`.
- Workaround: write caches and temporary files under `/scratch` (the image already points `HOME`, `TMPDIR`, `HF_HOME` and the compile caches there). It is empty at every start.

## KSI-021 - Listen on the policy port before loading the model

- Symptom: `container_unhealthy` (exit 78, `nothing is listening on port 8080`) or `warmup_timeout`.
- Workaround: a program entry point binds `0.0.0.0:$RC_POLICY_PORT` (8080) first, then loads, and reports `ready: false` on `/readyz` until loaded (the class form does this for you). Load plus warmup must fit the startup limit ([limits](RULES.md#limits)).

## KSI-019 - Nothing is installed at judging time

- Symptom: `ModuleNotFoundError` or `ImportError: cannot import name ...` when the policy loads.
- Workaround: use the image's packages plus pure-Python code in your repo, vendored under your own top-level name ([what is installed](SUBMIT.md#you-submit-python-source-only-nothing-is-installed)).

## KSI-008 - One combined CPU + GPU memory limit

- Symptom: `policy_memory_exceeded`, `CUDA out of memory`, or exit code 137.
- Workaround: compare the peak memory practice reports with the [limit](RULES.md#limits); load weights once, in bf16 or fp16.

## KSI-022 - Joint steps over 0.05 rad are clamped, as on the real arm

- Symptom: the arm moves slower than the deltas you send; your results count "joint step over 0.05 rad".
- Workaround: send at most 0.05 rad per joint per step (1 rad/s), or chunks of smaller steps. The real arm's driver applies the same clamp, so a policy that relies on bigger steps moves differently there ([action boundary](RULES.md#action-boundary)).

## KSI-031 - A repetition ends early with `protective_stop`

- Symptom: a repetition stops before 60 s, unsuccessful, `end_reason: "protective_stop"`.
- Workaround: a joint left the safety box, J1 or J3 left its range, or the flange went over 0.6 m/s, as the real arm would stop. `/step` `info.protective_stop.limit` says which; keep the motion inside the [safety limits](SAFETY.md).

## KSI-023 - Sim data from before 28 Nov is from the old cell

- Symptom: a policy trained on earlier sim data misses parts, aims at the wrong side of the fixture, reads `ee_pos` 0.19 m off, or sees the wrist image turned about 157.5°.
- Workaround: record your sim data again. The simulator is now the real cell: the arm on its pedestal 0.187 m above the table, the fixture square to the table where the real one stands, the real side cameras, a 61.1° wrist camera, the bracket, wrist camera and gripper turned 157.5° on the tool axis as on the real arm (sim joints are the real joints), and `ee_pos` in the robot base frame ([the cell](PRACTICE.md#the-cell)).

## Problems with a specific model

Open an issue on the contestant pack repo: <https://github.com/lucasucal/reality-check-contestants/issues>.
