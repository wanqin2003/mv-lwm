# Method

## Overview
MV-LWM is a two-stage, latent-space approach to vision-based robot manipulation.

1. **Stage 1 — World model (action-conditioned JEPA).** Learn a compact latent
   space and a forward model that predicts the next latent from past latents +
   actions. Training happens *entirely in latent space*: no pixel reconstruction
   and no exponential-moving-average (EMA) teacher. Collapse is prevented by a
   variance / near-isotropy regularizer on the batch latent distribution.
2. **Stage 2 — GC-IDM (goal-conditioned inverse dynamics).** Freeze Stage 1.
   Given `(z_t, z_goal, steps_remaining)`, regress the action that bridges the
   current latent to the goal latent in a single forward pass (no test-time
   search such as CEM/MPPI).

## Multi-view extension
The base encoder is single-view. We extend it to three cameras (top-head,
left-hand, right-hand) with a **shared ViT**:

```
view_i (RGB) ──▶ shared ViT ──▶ CLS_i (192-d)        for i in {top, left, right}
[CLS_top ; CLS_left ; CLS_right]  (576-d) ──▶ projector ──▶ z (192-d)
```

Sharing the ViT keeps the parameter count almost unchanged and lets the model
generalize visual features across viewpoints; the projector input grows from
192 to 576 and is the only retrained head on the encoder side.

## Why these choices
- **Latent, not pixels.** Control depends on semantic, predictable structure.
  Reconstructing pixels would spend capacity on action-irrelevant high-frequency
  texture and background.
- **Two stages, not joint (for now).** The IDM trains against a *frozen* latent
  space, i.e. a stable coordinate system. This separates two failure modes —
  "bad representation/dynamics" vs. "bad action decoding" — so each can be
  debugged independently. Joint training is on the roadmap as a comparison.
- **No EMA teacher.** A variance/isotropy regularizer is enough to avoid
  representation collapse, removing a moving target and several loss weights.

## Training pipeline
```
LeRobot videos ──(ffmpeg decode)──▶ multi-view Lance dataset
                 lerobot_to_lance_multiview.py

Lance ──▶ Stage-1 world model (Hydra train)            config/finetune_multiview.yaml
       │
       └─▶ frozen world model ──▶ per-frame latents     extract_emb_multiview.py  (.npz)
                                       │
                                       └─▶ GC-IDM        train_idm_multiview.py
```

## Evaluation
**Open-loop:** feed *real* frames; for each held-out trajectory take the final
frame as the goal, then every `frameskip` steps predict the action chunk and
compare to ground truth (MSE). Action dims that never move in the dataset are
masked out ("active dims"), so the metric reflects the joints that actually act.

**Measured results** (19 held-out trajectories, 454 steps, 23 active dims):
- world-model latent prediction loss (val): 0.0294 → 0.0039
- GC-IDM action MSE (val): 0.00041
- open-loop action MSE (active dims): ≈ 0.0021

These are sanity/trend metrics relative to a trivial baseline (e.g. predicting
`z_{t+1} = z_t`); absolute values are most meaningful in comparison.

## Known limitation (and the roadmap)
The IDM is trained on *real* latent pairs but, in a closed loop, would be fed the
world model's *predicted* latents — a train/inference distribution mismatch that
accumulates error over a rollout (compounding error). Planned mitigations:
train the IDM on predicted latents and/or run closed-loop rollouts; add memory
for long horizons; segment by semantic events instead of fixed `frameskip`.
