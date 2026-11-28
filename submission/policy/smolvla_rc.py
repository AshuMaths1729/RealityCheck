"""SmolVLA fine-tuned on w3joe/reality-check-dataset, behind the Reality Check v0 contract.

The model predicts absolute 7-D joint targets (6 arm joints + gripper). act() converts them into
clamped joint increments from the tracked commanded target and returns a 16-step action_chunk.

Weights layout (the HF snapshot mounted at /weights):
    policy/    SmolVLA checkpoint (config.json, model.safetensors, policy_*processor*.json/.safetensors)
    smolvlm2/  SmolVLM2-500M-Video-Instruct config, tokenizer and processor files
"""

import base64
import io
import os
import threading
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image

from rc_sdk.policy import Policy

HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
MAX_JOINT_DELTA = 0.05
CHUNK = 16
CAMERAS = {"wrist": "observation.images.camera1", "left": "observation.images.camera2", "right": "observation.images.camera3"}


def _jpeg_chw(b64: str) -> torch.Tensor:
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


class SmolVLARealityCheck(Policy):
    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        root = os.environ.get("RC_WEIGHTS_DIR", "/weights")
        policy_dir, vlm_dir = os.path.join(root, "policy"), os.path.join(root, "smolvlm2")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        config = PreTrainedConfig.from_pretrained(policy_dir)
        config.vlm_model_name = vlm_dir
        config.load_vlm_weights = False  # the fine-tuned VLM weights are in policy/model.safetensors
        config.device = self.device
        self.policy = SmolVLAPolicy.from_pretrained(policy_dir, config=config).to(self.device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            config,
            pretrained_path=policy_dir,
            preprocessor_overrides={
                "device_processor": {"device": self.device},
                "tokenizer_processor": {"tokenizer_name": vlm_dir},
            },
        )
        self._lock = threading.Lock()
        self._episodes: Dict[str, Dict[str, Any]] = {}

    def _predict(self, obs: Dict[str, Any]) -> np.ndarray:
        proprio = obs["proprio"]
        state = list(proprio["joint_pos"]) + [float(proprio["gripper"])]
        frame: Dict[str, Any] = {
            "observation.state": torch.tensor(state, dtype=torch.float32),
            "task": obs["instruction"],
        }
        for view, key in CAMERAS.items():
            frame[key] = _jpeg_chw(obs["images"][view])
        batch = self.preprocess(frame)
        with torch.inference_mode():
            actions = self.policy.predict_action_chunk(batch)
            actions = self.postprocess(actions)
        return actions.reshape(-1, actions.shape[-1])[:CHUNK].float().cpu().numpy()

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        episode, step = str(obs["episode_id"]), int(obs["step"])
        with self._lock:
            ep = self._episodes.get(episode)
            if ep is not None and ep["step"] == step:
                return ep["response"]  # repeated request: same action
            if step == 0:
                target = np.array(HOME_Q, dtype=np.float64)
            elif ep is not None and ep["next_step"] == step:
                target = ep["target"].copy()
            else:  # lost track (e.g. a held step): the joints are the best estimate of the target
                target = np.array(obs["proprio"]["joint_pos"], dtype=np.float64)
            if len(self._episodes) > 64:
                self._episodes.clear()

            start = target.copy()
            actions = []
            for row in self._predict(obs):
                delta = np.clip(row[:6] - target, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
                target += delta
                gripper = float(np.clip(row[6], 0.0, 1.0)) if row.shape[0] > 6 else 1.0
                actions.append({"type": "joint_delta", "values": [float(v) for v in delta], "gripper": gripper})
            response = {"type": "action_chunk", "actions": actions}
            self._episodes[episode] = {
                "step": step, "next_step": step + len(actions), "start": start, "target": target, "response": response,
            }
            return response
