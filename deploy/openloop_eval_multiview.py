#!/usr/bin/env python3
"""Multi-view open-loop evaluation.

Changes vs. single-view open-loop eval:
    1. Read all 3 image columns from Lance (pixels / pixels_left / pixels_right).
    2. Pass goal frames and current frames as a 3-view group to the policy.
The rest is unchanged (hold-out split, per-trajectory predicted-vs-GT action MSE).

Open-loop = feed real frames, compare actions only, don't actually execute:
    for each held-out trajectory: take the last frame as the goal -> reset;
    every frameskip steps: current 3 views -> predicted action -> MSE vs GT action.

Usage:
    export GCIDM_ROOT=/path/to/GC-IDM
    python deploy/openloop_eval_multiview.py \
      --lance     data/mv.lance \
      --lewm-ckpt <wm_ckpt_dir> \
      --idm       ckpt/idm_mv.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_DEPLOY_DIR = Path(__file__).resolve().parent
if str(_DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_DIR))

from policy_multiview import (
    MultiViewGCIDMPolicy,
    save_norm_stats_from_actions,
    DEFAULT_PIXEL_KEYS,
)


def decode_pixel(pix) -> np.ndarray:
    """Lance pixels may be JPEG bytes or HWC uint8."""
    if hasattr(pix, "as_py"):
        pix = pix.as_py()
    if isinstance(pix, (bytes, bytearray)):
        import cv2
        arr = np.frombuffer(pix, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("failed to decode JPEG pixel")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.asarray(pix, dtype=np.uint8)


def load_lance_episodes(lance_path: str, pixel_keys: list[str]):
    import lance

    ds = lance.dataset(lance_path)
    cols = list(pixel_keys) + ["action", "episode_idx", "step_idx"]
    tbl = ds.to_table(columns=cols)
    view_cols = {k: tbl[k].to_numpy() for k in pixel_keys}
    actions = np.stack(tbl["action"].to_numpy())
    ep_idx = tbl["episode_idx"].to_numpy().astype(np.int64)
    step_idx = tbl["step_idx"].to_numpy().astype(np.int64)

    episodes: dict = {}
    for i in range(len(ep_idx)):
        ep = int(ep_idx[i])
        if ep not in episodes:
            episodes[ep] = {"views": {k: [] for k in pixel_keys},
                            "actions": [], "steps": []}
        for k in pixel_keys:
            episodes[ep]["views"][k].append(decode_pixel(view_cols[k][i]))
        episodes[ep]["actions"].append(actions[i])
        episodes[ep]["steps"].append(int(step_idx[i]))

    for ep in episodes:
        order = np.argsort(episodes[ep]["steps"])
        for k in pixel_keys:
            episodes[ep]["views"][k] = [episodes[ep]["views"][k][j] for j in order]
        episodes[ep]["actions"] = np.stack([episodes[ep]["actions"][j] for j in order])
        episodes[ep]["steps"] = [episodes[ep]["steps"][j] for j in order]

    return episodes


def split_holdout(ep_ids: list[int], train_split: float, split_seed: int) -> list[int]:
    ep_ids = sorted(ep_ids)
    n_holdout = max(1, round(len(ep_ids) * (1.0 - train_split)))
    rng = np.random.default_rng(split_seed)
    return sorted(rng.choice(ep_ids, size=n_holdout, replace=False).tolist())


def run_openloop(
    lance_path: str,
    lewm_ckpt: str,
    idm_pt: str,
    pixel_keys: list[str],
    train_split: float = 0.9,
    split_seed: int = 42,
    num_episodes: int = 20,
    goal_offset: int = 25,
    frameskip: int = 5,
    action_dim: int = 32,
    device: str = "cuda:0",
    output_json: str | None = None,
):
    episodes = load_lance_episodes(lance_path, pixel_keys)
    ep_ids = list(episodes.keys())
    holdout = split_holdout(ep_ids, train_split, split_seed)
    if num_episodes < len(holdout):
        holdout = holdout[:num_episodes]
    print(f"Loaded {len(ep_ids)} episodes; evaluating {len(holdout)} held-out")

    all_actions = np.concatenate([episodes[e]["actions"] for e in ep_ids])
    stats_path = Path(lewm_ckpt).parent / "action_norm_stats.json"
    norm_stats = save_norm_stats_from_actions(all_actions, str(stats_path))
    active_dims = norm_stats["active_dims"]
    print(f"Active action dims ({len(active_dims)}): {active_dims}")

    policy = MultiViewGCIDMPolicy(
        wm_ckpt_dir=lewm_ckpt, idm_pt=idm_pt, device=device,
        frameskip=frameskip, action_dim=action_dim,
    )

    def views_at(data, t):
        return {k: data["views"][k][t] for k in pixel_keys}

    per_ep_mse = []
    all_pred, all_gt = [], []

    for ep in holdout:
        data = episodes[ep]
        n = len(data["actions"])
        if n < goal_offset + frameskip + 1:
            continue

        goal_idx = n - 1
        policy.reset(views_at(data, goal_idx), eval_budget=max(goal_idx, 1))

        ep_pred, ep_gt = [], []
        max_start = n - frameskip
        for t in range(0, max_start, frameskip):
            if t + goal_offset > goal_idx:
                break
            pred_block = policy.infer(views_at(data, t))
            gt_block = data["actions"][t:t + frameskip]
            ep_pred.append(pred_block.reshape(-1))
            ep_gt.append(gt_block.reshape(-1))

        if not ep_pred:
            continue
        ep_pred = np.stack(ep_pred)
        ep_gt = np.stack(ep_gt)
        mse_all = float(np.mean((ep_pred - ep_gt) ** 2))
        mse_active = float(np.mean((ep_pred[:, active_dims] - ep_gt[:, active_dims]) ** 2))
        per_ep_mse.append({"episode": ep, "mse_all": mse_all, "mse_active": mse_active})
        all_pred.append(ep_pred)
        all_gt.append(ep_gt)
        print(f"  ep {ep:3d}: mse_all={mse_all:.6f}  mse_active={mse_active:.6f}  steps={len(ep_pred)}")

    if not all_pred:
        raise RuntimeError("No valid eval steps")

    all_pred = np.concatenate(all_pred, axis=0)
    all_gt = np.concatenate(all_gt, axis=0)
    mse_per_dim = np.mean((all_pred - all_gt) ** 2, axis=0)

    summary = {
        "lance": lance_path,
        "lewm_ckpt": lewm_ckpt,
        "idm_pt": idm_pt,
        "pixel_keys": pixel_keys,
        "holdout_episodes": holdout,
        "num_eval_steps": int(all_pred.shape[0]),
        "mse_mean_all": float(np.mean((all_pred - all_gt) ** 2)),
        "mse_mean_active": float(np.mean((all_pred[:, active_dims] - all_gt[:, active_dims]) ** 2)),
        "mse_per_dim": mse_per_dim.tolist(),
        "mse_per_dim_active": {str(i): float(mse_per_dim[i]) for i in active_dims},
        "per_episode": per_ep_mse,
        "active_dims": active_dims,
    }

    out = output_json or str(Path(lewm_ckpt).parent / "openloop_eval.json")
    Path(out).write_text(json.dumps(summary, indent=2))
    print("\n=== Open-loop summary (multi-view) ===")
    print(f"  mse_mean_all:    {summary['mse_mean_all']:.6f}")
    print(f"  mse_mean_active: {summary['mse_mean_active']:.6f}")
    print(f"  results:         {out}")
    return summary


def main():
    p = argparse.ArgumentParser(description="Multi-view GC-IDM open-loop eval")
    p.add_argument("--lance", required=True)
    p.add_argument("--lewm-ckpt", required=True)
    p.add_argument("--idm", required=True)
    p.add_argument("--pixel-keys", nargs="+", default=list(DEFAULT_PIXEL_KEYS))
    p.add_argument("--train-split", type=float, default=0.9)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--num-episodes", type=int, default=20)
    p.add_argument("--goal-offset", type=int, default=25)
    p.add_argument("--frameskip", type=int, default=5)
    p.add_argument("--action-dim", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-json", default=None)
    args = p.parse_args()

    # Resolve to absolute paths so lance doesn't misinterpret relative paths.
    run_openloop(
        lance_path=str(Path(args.lance).resolve()),
        lewm_ckpt=str(Path(args.lewm_ckpt).resolve()),
        idm_pt=str(Path(args.idm).resolve()),
        pixel_keys=args.pixel_keys,
        train_split=args.train_split,
        split_seed=args.split_seed,
        num_episodes=args.num_episodes,
        goal_offset=args.goal_offset,
        frameskip=args.frameskip,
        action_dim=args.action_dim,
        device=args.device,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
