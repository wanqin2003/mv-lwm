"""Multi-view GC-IDM policy (open-loop eval / deployment).

The only change vs. the single-view policy:
    single-view encode -> multi-view encode. The 3 views are each encoded by the
    *shared* ViT, their CLS tokens are concatenated (-> 576) and projected back to
    192 (i.e. the world model's encode() logic). The IDM call, normalization and
    interface are unchanged.

Set GCIDM_ROOT to the repo providing idm/dataset.py::load_world_model and
train_idm.py::load_idm:
    export GCIDM_ROOT=/path/to/GC-IDM
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torchvision.transforms import v2 as transforms

# Project root (jepa.py / module.py) on the path so the world model can be rebuilt.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# GC-IDM repo on the path (reuse load_idm / load_world_model).
GCIDM_ROOT = os.environ.get("GCIDM_ROOT", "/path/to/GC-IDM")
if GCIDM_ROOT not in sys.path:
    sys.path.insert(0, GCIDM_ROOT)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_ACTION_DIM = 32
DEFAULT_FRAMESKIP = 5
DEFAULT_EMBED_DIM = 192
DEFAULT_EVAL_BUDGET = 50
DEFAULT_PIXEL_KEYS = ("pixels", "pixels_left", "pixels_right")


def _img_transform(img_size: int = 224):
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _prepare_wm_ckpt(wm_ckpt_dir: str) -> str:
    """Ensure the checkpoint dir has weights.pt (copy from latest epoch if not)."""
    ckpt_dir = Path(wm_ckpt_dir)
    weights = ckpt_dir / "weights.pt"
    if weights.exists():
        return str(ckpt_dir)
    epoch_files = sorted(ckpt_dir.glob("weights_epoch_*.pt"),
                         key=lambda p: int(p.stem.split("_")[-1]))
    if not epoch_files:
        raise FileNotFoundError(f"No weights in {ckpt_dir}")
    import shutil
    shutil.copy2(epoch_files[-1], weights)
    print(f"Prepared {weights} from {epoch_files[-1].name}")
    return str(ckpt_dir)


class MultiViewGCIDMPolicy:
    """Goal-conditioned policy: 3 current views + 3 goal views -> action chunk."""

    def __init__(
        self,
        wm_ckpt_dir: str,
        idm_pt: str,
        device: str = "cuda:0",
        img_size: int = 224,
        action_dim: int = DEFAULT_ACTION_DIM,
        frameskip: int = DEFAULT_FRAMESKIP,
        embed_dim: int = DEFAULT_EMBED_DIM,
        eval_budget: int = DEFAULT_EVAL_BUDGET,
    ):
        from idm.dataset import load_world_model
        from train_idm import load_idm

        self.device = torch.device(device)
        self.action_dim = action_dim
        self.frameskip = frameskip
        self.eval_budget = eval_budget
        self.img_tf = _img_transform(img_size)

        wm_dir = _prepare_wm_ckpt(wm_ckpt_dir)
        wm = load_world_model(wm_dir, device=device)
        self.jepa = wm.model if hasattr(wm, "model") else wm
        self.jepa.eval()

        # Encode order = concat order used at training (read from the model config).
        self.pixel_keys = list(getattr(self.jepa, "pixel_keys", DEFAULT_PIXEL_KEYS))

        self.idm = load_idm(idm_pt, device=device)
        self._z_goal: Optional[torch.Tensor] = None
        self.step_count = 0

    def _encode_views(self, views: dict) -> torch.Tensor:
        """{key: HWC uint8} -> (1, D). 3 views shared-ViT encode -> concat -> projector."""
        cls_tokens = []
        for k in self.pixel_keys:
            rgb = views[k]
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            t = self.img_tf(rgb).unsqueeze(0).to(self.device)  # (1,3,224,224)
            enc = self.jepa.encoder(t, interpolate_pos_encoding=True)
            cls_tokens.append(enc.last_hidden_state[:, 0])      # (1,192)
        fused = torch.cat(cls_tokens, dim=-1)                    # (1, 192*n)
        return self.jepa.projector(fused)                       # (1,192)

    def reset(self, goal_views: dict, eval_budget: Optional[int] = None):
        self.step_count = 0
        if eval_budget is not None:
            self.eval_budget = eval_budget
        with torch.no_grad():
            self._z_goal = self._encode_views(goal_views)

    @torch.no_grad()
    def infer(self, views: dict) -> np.ndarray:
        """Return an action chunk (frameskip, action_dim)."""
        if self._z_goal is None:
            raise RuntimeError("call reset(goal_views) before infer()")
        z_t = self._encode_views(views)
        remaining = max(0, min(self.eval_budget - self.step_count, self.idm.max_horizon))
        steps = torch.tensor([remaining], device=self.device, dtype=torch.long)
        action = self.idm(z_t, self._z_goal, steps)
        self.step_count += 1
        return action.cpu().numpy().reshape(self.frameskip, self.action_dim)


def save_norm_stats_from_actions(actions: np.ndarray, path: str, eps: float = 1e-8):
    """Store per-dim std to mask out constant (never-moving) action dims at eval."""
    std = actions.std(axis=0)
    active = std > eps
    stats = {
        "action_std": std.tolist(),
        "active_dims": np.where(active)[0].tolist(),
        "inactive_dims": np.where(~active)[0].tolist(),
        "action_min": actions.min(axis=0).tolist(),
        "action_max": actions.max(axis=0).tolist(),
    }
    Path(path).write_text(json.dumps(stats, indent=2))
    return stats
