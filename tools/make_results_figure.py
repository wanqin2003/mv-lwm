#!/usr/bin/env python3
"""Render the open-loop eval JSON into a figure for the README.

Produces a two-panel figure:
  (left)  per-held-out-trajectory action MSE (active dims)
  (right) per-active-action-dim MSE

    python tools/make_results_figure.py \
      --eval-json results/openloop_eval.json \
      --out assets/openloop_eval.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-json", default="results/openloop_eval.json")
    ap.add_argument("--out", default="assets/openloop_eval.png")
    args = ap.parse_args()

    data = json.loads(Path(args.eval_json).read_text())
    per_ep = data["per_episode"]
    eps = [str(e["episode"]) for e in per_ep]
    ep_mse = [e["mse_active"] for e in per_ep]

    per_dim = data["mse_per_dim_active"]
    dims = sorted(per_dim, key=lambda k: int(k))
    dim_mse = [per_dim[k] for k in dims]

    mean_active = data["mse_mean_active"]
    n_steps = data["num_eval_steps"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    ax1.bar(eps, ep_mse, color="#4C72B0")
    ax1.axhline(mean_active, color="#C44E52", ls="--", lw=1.5,
                label=f"mean = {mean_active:.4f}")
    ax1.set_title(f"Open-loop action MSE per held-out trajectory\n"
                  f"({len(per_ep)} trajectories, {n_steps} steps, active dims)")
    ax1.set_xlabel("episode id")
    ax1.set_ylabel("action MSE (active dims)")
    ax1.tick_params(axis="x", rotation=60)
    ax1.legend()

    ax2.bar(dims, dim_mse, color="#55A868")
    ax2.set_title("Open-loop action MSE per active action dim")
    ax2.set_xlabel("active action dim index")
    ax2.set_ylabel("MSE")
    ax2.tick_params(axis="x", rotation=60)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved figure: {out}")


if __name__ == "__main__":
    main()
