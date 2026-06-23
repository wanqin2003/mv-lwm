# MV-LWM: Multi-View Latent World Model + Goal-Conditioned Inverse Dynamics

> A two-stage, **latent-space** world model for vision-based robot manipulation.
> Stage 1 learns an *action-conditioned* world model in a compact latent space;
> Stage 2 learns a *goal-conditioned inverse dynamics model* (GC-IDM) that turns
> `(current latent, goal latent, remaining horizon)` into executable actions.
> Built and evaluated on a **multi-view (3-camera) real-robot manipulation dataset**.

![stage1](https://img.shields.io/badge/stage1_world_model-trained-success)
![stage2](https://img.shields.io/badge/stage2_GC--IDM-trained-success)
![openloop](https://img.shields.io/badge/open--loop_eval-done-success)
![roadmap](https://img.shields.io/badge/closed--loop_%26_real--robot-roadmap-yellow)

---

## TL;DR
- End-to-end **multi-view latent world-model pipeline**: data → world model → action → evaluation.
- **Stage 1 — World model (JEPA, action-conditioned):** predicts the next latent from past latents + actions; trained purely in latent space with a variance/isotropy (SIGReg-style) regularizer to prevent representation collapse — **no pixel reconstruction, no EMA teacher**.
- **Stage 2 — GC-IDM:** given current & goal latents (+ remaining horizon), regress the action that bridges them in a single forward pass (no test-time search).
- Extended a single-view encoder into a **shared-ViT three-view design** (per-view encode → concat CLS → project), unifying multi-camera observations with minimal downstream change.

## Results (measured, open-loop)
| Stage | Metric | Result |
|---|---|---|
| World model | latent prediction loss (val) | 0.0294 → **0.0039** (30 ep, no overfit) |
| GC-IDM | action MSE (val) | **0.00041** (no overfit) |
| **Open-loop eval** | action MSE on 19 held-out trajectories / 454 steps (23 active joint dims) | **≈ 0.0021** (active dims) |

> *Open-loop = real frames fed in, predicted actions compared against ground truth.
> Closed-loop (feeding the world model's **predicted** latents) and real-robot
> execution are on the roadmap below — not yet done.*

Reproduce the results figure from the eval JSON:
```bash
python tools/make_results_figure.py \
  --eval-json results/openloop_eval.json \
  --out assets/openloop_eval.png
```
![open-loop eval](assets/openloop_eval.png)

## Method
```
3 camera views ─→ [shared ViT encoder] ─→ per-view CLS ─→ concat ─→ [projector] ─→ latent z (192-d)
actions        ─→ [action encoder] ─→ a_emb
                       (z_t, a_t)        ─→ [AR predictor] ─→ ẑ_{t+1}     # Stage-1 world model (forward dynamics)
                       (z_t, z_goal, k)  ─→ [GC-IDM]       ─→ action       # Stage-2 controller (inverse dynamics)
```
- **Why latent, not pixels:** control cares about semantic, predictable structure; pixel reconstruction wastes capacity on action-irrelevant high-frequency texture.
- **Why two stages:** modularity + stability. The IDM trains against a *frozen* latent space (a stable coordinate system), so representation/dynamics issues and control issues can be debugged separately.
- **Collapse prevention:** a variance/near-isotropy regularizer keeps the batch latent distribution spread out, instead of the EMA-target + stop-gradient trick of classic JEPA.

See [`docs/METHOD.md`](docs/METHOD.md) for a longer write-up.

## Repo structure (code only — data & weights are not included)
```
data/
  lerobot_to_lance_multiview.py   # LeRobot → Lance, 3-view converter
  extract_emb_multiview.py        # frozen world model → per-frame latents (.npz)
  peek_multiview.py               # sanity-check the 3 views are aligned
train/
  train_idm_multiview.py          # GC-IDM training (+ wandb)
deploy/
  policy_multiview.py             # 3-view encode + IDM policy
  openloop_eval_multiview.py      # open-loop evaluation
config/                           # hydra configs (model / data / finetune)
tools/
  make_results_figure.py          # plot eval JSON → figure
docs/METHOD.md
```

## Quick start
```bash
# 0) deps (world-model infra + IDM repo)
pip install "stable-worldmodel[train,env]" "stable-pretraining"
export GCIDM_ROOT=/path/to/GC-IDM           # repo providing idm/{model,dataset}.py + load_idm
export LEROBOT_ROOT=/path/to/lerobot_dataset # your (proprietary) multi-camera dataset

# 1) data: LeRobot videos → multi-view Lance
python data/lerobot_to_lance_multiview.py \
  --root "$LEROBOT_ROOT" --out data/mv.lance --max-episodes 194

# 2) Stage-1: train the multi-view world model (Hydra)
python train.py --config-name finetune_multiview          # see config/

# 3) Stage-2a: extract frozen latents with the trained world model
python data/extract_emb_multiview.py \
  --lance data/mv.lance --checkpoint <wm_ckpt_dir> --out data/emb_mv.npz

# 3b) Stage-2b: train GC-IDM on the latents
python train/train_idm_multiview.py \
  --embeddings data/emb_mv.npz --output ckpt/idm_mv.pt \
  --action-dim 32 --frameskip 5 --epochs 200 --wandb-project mv-lwm

# 4) open-loop evaluation
python deploy/openloop_eval_multiview.py \
  --lance data/mv.lance --lewm-ckpt <wm_ckpt_dir> --idm ckpt/idm_mv.pt
```
> `train.py` and the world-model / IDM model definitions come from the upstream
> infra (see [Built on](#built-on)). This repo holds the **multi-view extensions
> and evaluation tooling**.

## Roadmap (in progress / planned — NOT yet done)
- [ ] **Closed-loop rollout:** drive control with the world model's *predicted* latents as sub-goals; study & mitigate compounding error.
- [ ] **Joint training:** compare staged (current) vs. end-to-end joint training of encoder + world model + IDM.
- [ ] **Long-horizon tasks:** hierarchical sub-goal (latent) generation beyond the single-step prediction horizon.
- [ ] **Real-robot deployment & success-rate evaluation** (demo will be added here once run on hardware).
- [ ] **Scale-up:** retrain on a ~14k-trajectory dataset.

## Related work
MV-LWM（Multi-View Latent World Model） 是一个面向真实机器人操作任务的两阶段隐空间世界模型系统。它的核心思路是：不去逐像素地"画出"未来，而是在一个紧凑的语义隐空间里预测世界如何演化，再据此反解出该发什么动作——这让模型把容量集中在与控制真正相关的结构上，更省、更稳、更可调试。

整个项目我从数据到评测搭了一条完整闭环流水线：把多相机的 LeRobot 原始视频转成面向训练的列式 Lance 数据集，并将单视角编码器扩展为三相机共享 ViT 融合架构（各视角分别编码 → 特征拼接 → 投影统一为 192 维隐状态），用极小的参数代价统一了多视角观测。在此之上，第一阶段训练一个动作条件的 JEPA 世界模型，仅用"下一步隐状态预测 + 方差/各向同性正则"两项损失稳定收敛（无 EMA 教师、无像素重建，从根上规避表征坍缩）；第二阶段冻结世界模型，训练一个目标条件逆动力学模型（GC-IDM），把 (当前隐状态, 目标隐状态, 剩余步数) 单次前向映射成可直接下发的动作序列，省去测试时的搜索式规划。

在真实采集的多相机操作数据上（194 条轨迹、约 2.6 万帧、3 路相机），世界模型隐空间预测损失从 0.0294 收敛到 0.0039，GC-IDM 动作 MSE 低至 0.00041；在 19 条完全留出的轨迹、454 个评测步上做开环评测，活动关节维动作 MSE 约 0.0021——验证了隐空间里确实保留了可反解出动作的信息。目前正在把数据规模扩展到上万条轨迹，并沿着 Fast-WAM / MemoryWAM / WALL-WM / ImageWAM 等最新世界-动作模型方向，推进闭环 rollout、长程记忆与子目标、分步训练→联合训练以及真机部署。
**What this project builds on (current foundations):**
- **LeWorldModel (LeWM)** — Maes, Le Lidec, Scieur, LeCun, Balestriero, *Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*, arXiv [2603.19312](https://arxiv.org/abs/2603.19312). A JEPA that trains stably end-to-end from raw pixels with just two losses (next-embedding prediction + a Gaussian/isotropy regularizer), avoiding EMA teachers and pixel reconstruction. Used here as the **Stage-1 world-model backbone**, extended to multi-view.
- **GC-IDM** — Nguyen, Xu, Huang, *Latent Geometry Beyond Search: Amortizing Planning in World Models*, arXiv [2605.08732](https://arxiv.org/abs/2605.08732). A small MLP maps `(current, goal, remaining-horizon)` latents to the next action in a single forward pass, matching/beating test-time planners (CEM/MPPI/iCEM) ~100× faster. Used here as the **Stage-2 controller**.
- Infrastructure: [`stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel) / [`stable-pretraining`](https://github.com/galilai-group/stable-pretraining); **DINO-WM** as a representative pretrained-encoder world-model baseline.

**World Action Models — basis for the next iteration (literature review):**
- **Fast-WAM** — *Do World Action Models Need Test-time Future Imagination?*, arXiv [2603.16666](https://arxiv.org/abs/2603.16666). Keeps video co-training during training but **skips explicit future generation at test time**, using the video backbone as a single-pass world encoder for action (real-time, ~190 ms, >4× faster than imagine-then-execute). *Relevance:* supports our "predict in latent / skip heavy generation at inference" stance; informs a no-rollout fast-inference path.
- **MemoryWAM** — *Efficient World Action Modeling with Persistent Memory*, arXiv [2606.20562](https://arxiv.org/abs/2606.20562). Hybrid memory = sliding window + event-boundary anchor frames + compact gist tokens, cutting inference from O(N) to O(N/d) for long-horizon, memory-dependent tasks. *Relevance:* a blueprint for adding history/memory to our currently **Markovian single-step** predictor (long-horizon roadmap).
- **WALL-WM** — *Carving World Action Modeling at the Event Joints*, arXiv [2606.01955](https://arxiv.org/abs/2606.01955). Event-grounded VLA pretraining: uses semantically coherent **action events** (not fixed-length chunks) as the atomic unit, enabling variable-length execution. *Relevance:* motivates replacing our fixed `frameskip` with **event/sub-goal segmentation** (hierarchical sub-goal roadmap).
- **ImageWAM** — *Do World Action Models Really Need Video Generation, or Just Image Editing?*, arXiv [2606.19531](https://arxiv.org/abs/2606.19531). Repurposes pretrained **image-editing** backbones and feeds their denoising KV-caches as compact world-action context (no video decoded), reaching 1/6 FLOPs and 1/4 latency of video WAMs. *Relevance:* another "reuse representation, skip generation" argument and an alternative-backbone idea vs. our ViT + latent predictor.

*How this project differs:* MV-LWM operates **entirely in a learned latent space** with an action-conditioned JEPA + a goal-conditioned inverse-dynamics head — **no video or image generation** anywhere in the loop. The WAM works above are mostly generation-/video-backbone-based or VLA-style; they are the **target direction** for extending this project (memory, events, faster inference, closed-loop).

## Built on
This repo provides the multi-view extensions on top of an upstream JEPA world model and a goal-conditioned IDM:
- World model: [LeWorldModel](https://github.com/lucas-maes/le-wm)
- Inverse dynamics: GC-IDM (*Latent Geometry Beyond Search*)
- Infra: [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel), [stable-pretraining](https://github.com/galilai-group/stable-pretraining)

## Notes
- The dataset is a **proprietary real-robot manipulation dataset** and is **not** distributed here; paths in the configs/scripts are placeholders.
- This repository contains the multi-view extensions and evaluation tooling authored by me.
