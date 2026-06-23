#!/usr/bin/env python3
"""Multi-view embedding extraction (Stage-2, step 1).

Why this script exists:
    The upstream GC-IDM `extract_embeddings` is hard-wired for a *single* view:
    it feeds the CLS token of one `pixels` view (192-d) into the projector.
    The multi-view world model's projector expects 576-d (3 views concatenated),
    so the single-view path raises a shape error.

What it does (identical to the world model's `encode()`):
    encode each of the 3 views with the *shared* ViT -> concat CLS -> 576
    -> projector -> 192-d latent `emb`.

Implementation notes (must match training exactly, or embeddings won't line up):
    - Read Lance directly (skip Lance->H5 to avoid scratch-disk issues).
    - Reuse the same image preprocessor as training (ImageNet norm + resize 224).
    - Call the trained, *frozen* world model's `model.encode()`.
    - One embedding per frame (num_steps=1, frameskip=1); actions are stored
      *raw / un-normalized* so the downstream IDM learns actions you can send
      directly to the robot.

Output .npz fields (aligned with GC-IDM's EmbeddingTripleDataset):
    embeddings  (N, 192)
    actions     (N, action_dim)   raw actions
    episode_ids (N,)              which trajectory each frame belongs to

Usage:
    python data/extract_emb_multiview.py \
      --lance      data/mv.lance \
      --checkpoint <wm_ckpt_dir> \
      --out        data/emb_mv.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Put the project root (jepa.py / module.py / utils.py) on the import path so the
# exact training-time code is importable regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hydra
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf

from utils import get_img_preprocessor


def load_world_model(checkpoint: Path, device: str) -> tuple[torch.nn.Module, list[str]]:
    """Rebuild the multi-view world model from config.json + weights and freeze it."""
    ckpt_dir = checkpoint if checkpoint.is_dir() else checkpoint.parent
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found: {cfg_path}")

    cfg = OmegaConf.create(json.loads(cfg_path.read_text(encoding="utf-8")))
    model = hydra.utils.instantiate(cfg)

    # Pick weights: a dir -> latest epoch; a file -> use it directly.
    if checkpoint.is_dir():
        weights = sorted(
            ckpt_dir.glob("weights_epoch_*.pt"),
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        if not weights:
            raise FileNotFoundError(f"no weights_epoch_*.pt under {ckpt_dir}")
        weights_path = weights[-1]
    else:
        weights_path = checkpoint

    state = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded {weights_path.name}  (missing={len(missing)}, unexpected={len(unexpected)})")

    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    pixel_keys = list(cfg.pixel_keys)
    print(f"pixel_keys = {pixel_keys}")
    return model, pixel_keys


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lance", type=Path, required=True, help="multi-view Lance dataset path")
    ap.add_argument("--checkpoint", type=Path, required=True,
                    help="world-model checkpoint dir (with config.json) or a weights_epoch_*.pt")
    ap.add_argument("--out", type=Path, required=True, help="output .npz path")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit-batches", type=int, default=0,
                    help=">0 runs only the first N batches (smoke test)")
    args = ap.parse_args()

    # Resolve to absolute paths, else swm.load_dataset may treat a relative path
    # as a HuggingFace dataset id and try to hit the network.
    args.lance = args.lance.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.out = args.out.resolve()

    device = args.device if torch.cuda.is_available() else "cpu"
    model, pixel_keys = load_world_model(args.checkpoint, device)

    # One sample per frame: num_steps=1, frameskip=1. Read raw actions too.
    keys = pixel_keys + ["action"]
    dataset = swm.data.load_dataset(
        str(args.lance), transform=None,
        num_steps=1, frameskip=1, keys_to_load=keys,
    )
    transforms = [get_img_preprocessor(source=k, target=k, img_size=args.img_size)
                  for k in pixel_keys]
    dataset.transform = spt.data.transforms.Compose(*transforms)

    lengths = list(dataset.lengths)
    print(f"dataset: {len(lengths)} trajectories / {len(dataset)} frames")

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        drop_last=False, num_workers=args.num_workers,
    )

    all_emb, all_act = [], []
    n_batches = len(loader)
    for bi, batch in enumerate(loader):
        action = batch.pop("action")  # pop raw action, keep encode() off action_encoder
        for k in pixel_keys:
            batch[k] = batch[k].to(device, non_blocking=True)
        emb = model.encode(batch)["emb"]          # (B, 1, 192)
        all_emb.append(emb[:, 0].float().cpu().numpy())
        all_act.append(np.asarray(action[:, 0], dtype=np.float32))
        if (bi + 1) % 10 == 0 or bi == n_batches - 1:
            print(f"  batch {bi + 1}/{n_batches}")
        if args.limit_batches and bi + 1 >= args.limit_batches:
            print("(limit-batches hit, stopping early -- smoke test only)")
            break

    embeddings = np.concatenate(all_emb, axis=0)
    actions = np.concatenate(all_act, axis=0)
    n = len(embeddings)

    # episode_ids: frames are flattened in trajectory order; expand by lengths.
    if args.limit_batches:
        episode_ids = np.zeros(n, dtype=np.int64)  # not validated in smoke mode
    else:
        assert n == sum(lengths), f"frame count mismatch: emb={n} vs sum(lengths)={sum(lengths)}"
        episode_ids = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        embeddings=embeddings,
        actions=actions,
        episode_ids=episode_ids,
        embed_dim=embeddings.shape[1],
    )
    print(f"\nsaved: {args.out}")
    print(f"  embeddings: {embeddings.shape}")
    print(f"  actions:    {actions.shape}")
    print(f"  episodes:   {len(lengths)}")


if __name__ == "__main__":
    main()
