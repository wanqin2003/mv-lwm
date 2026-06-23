#!/usr/bin/env python3
"""Train the GC-IDM (goal-conditioned inverse dynamics model) with wandb logging.

Why a separate wrapper:
    The upstream GC-IDM `train_idm.py` does not log to wandb (it only prints and
    dumps history.json). This reuses its model (GoalConditionedIDM) and dataset
    (EmbeddingTripleDataset) and just rewrites the training loop with `wandb.log`
    so loss curves are visible in real time.

What the IDM does:
    input (z_t current, z_goal goal, steps_remaining) -> predict action.
    objective = make the predicted action match the dataset's ground-truth action (MSE).
    z_t / z_goal are the frozen multi-view latents produced by extract_emb_multiview.py.

Set GCIDM_ROOT to the repo that provides idm/{model,dataset}.py:
    export GCIDM_ROOT=/path/to/GC-IDM

Usage:
    python train/train_idm_multiview.py \
      --embeddings data/emb_mv.npz \
      --output     ckpt/idm_mv.pt \
      --action-dim 32 --frameskip 5 --epochs 200 --batch-size 4096 \
      --wandb-project mv-lwm --wandb-name idm_mv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# Put the GC-IDM repo on the path to reuse its model + dataset (upstream untouched).
GCIDM_ROOT = os.environ.get("GCIDM_ROOT", "/path/to/GC-IDM")
if GCIDM_ROOT not in sys.path:
    sys.path.insert(0, GCIDM_ROOT)

from idm.model import GoalConditionedIDM, IDMConfig
from idm.dataset import EmbeddingTripleDataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeddings", required=True, help=".npz from extract_emb_multiview.py")
    ap.add_argument("--output", required=True, help="output IDM weights .pt path")
    ap.add_argument("--embed-dim", type=int, default=192)
    ap.add_argument("--action-dim", type=int, default=32, help="raw action dim per frame")
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--max-goal-horizon", type=int, default=50)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--wandb-project", default="mv-lwm")
    ap.add_argument("--wandb-name", default="idm_mv")
    ap.add_argument("--no-wandb", action="store_true", help="disable wandb")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    use_wandb = not args.no_wandb
    if use_wandb:
        import wandb
        wandb.init(project=args.wandb_project, name=args.wandb_name, config=vars(args))

    cfg = IDMConfig(
        embed_dim=args.embed_dim, action_dim=args.action_dim,
        frameskip=args.frameskip, hidden_dim=args.hidden_dim,
        n_layers=args.n_layers, max_horizon=args.max_goal_horizon,
    )

    dataset = EmbeddingTripleDataset(
        args.embeddings, frameskip=args.frameskip,
        max_goal_horizon=args.max_goal_horizon,
    )
    n_val = int(len(dataset) * args.val_split)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=8, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=8, pin_memory=True)
    print(f"dataset: {len(dataset)} pairs ({n_train} train / {n_val} val)")
    print(f"IDMConfig: {cfg}")

    model = GoalConditionedIDM(cfg).to(device)
    print(f"IDM params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr / 100)

    best_val = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(args.epochs):
        model.train()
        tr = []
        for batch in train_loader:
            z_t = batch["z_t"].to(device)
            z_goal = batch["z_goal"].to(device)
            steps = batch["steps_remaining"].to(device)
            action = batch["action"].to(device)

            pred = model(z_t, z_goal, steps)
            loss = nn.functional.mse_loss(pred, action)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr.append(loss.item())
        scheduler.step()

        model.eval()
        va = []
        with torch.no_grad():
            for batch in val_loader:
                z_t = batch["z_t"].to(device)
                z_goal = batch["z_goal"].to(device)
                steps = batch["steps_remaining"].to(device)
                action = batch["action"].to(device)
                va.append(nn.functional.mse_loss(model(z_t, z_goal, steps), action).item())

        train_loss = float(np.mean(tr))
        val_loss = float(np.mean(va)) if va else float("nan")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        lr_now = scheduler.get_last_lr()[0]

        if val_loss < best_val:
            best_val = val_loss
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": cfg.__dict__,
                "mode": "goal_conditioned",
                "epoch": epoch,
                "val_loss": val_loss,
            }, args.output)

        if use_wandb:
            wandb.log({
                "idm/train_loss": train_loss,
                "idm/val_loss": val_loss,
                "idm/best_val_loss": best_val,
                "idm/lr": lr_now,
                "epoch": epoch,
            })

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  epoch {epoch+1:>4d}/{args.epochs}  "
                  f"train={train_loss:.6f}  val={val_loss:.6f}  "
                  f"best={best_val:.6f}  lr={lr_now:.2e}")

    with open(args.output.replace(".pt", "_history.json"), "w") as f:
        json.dump(history, f)
    print(f"\nbest val loss: {best_val:.6f}")
    print(f"saved IDM: {args.output}")
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
