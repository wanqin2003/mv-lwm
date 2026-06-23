#!/usr/bin/env python3
"""Convert a local LeRobot v2 dataset to a *multi-view* Lance dataset.

This is the 3-camera version of the single-view ``lerobot_to_lance.py``. Instead
of only the top-head camera, it reads three views and writes them as three image
columns:

    observation.images.top_head   -> pixels         (Lance image column)
    observation.images.hand_left  -> pixels_left     (Lance image column)
    observation.images.hand_right -> pixels_right    (Lance image column)

stable_worldmodel's Lance writer treats any column named ``pixels`` or
``pixels_<view>`` as an image column (JPEG-encoded automatically), so no changes
to stable_worldmodel are needed. The source dataset is never modified.

Example:
    python lerobot_to_lance_multiview.py \\
      --root /path/to/lerobot_dataset \\
      --out  data/mv.lance \\
      --max-episodes 194
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import stable_worldmodel as swm


# Map: Lance column name  ->  LeRobot video feature key.
# The "pixels" column is the primary view (top_head); "pixels_left" /
# "pixels_right" are the extra views. Add/remove entries here to change views.
CAMERAS: dict[str, str] = {
    "pixels": "observation.images.top_head",
    "pixels_left": "observation.images.hand_left",
    "pixels_right": "observation.images.hand_right",
}

STATE_KEY = "observation.state"
ACTION_KEY = "action"


def read_video_frames(path: Path, width: int = 640, height: int = 480) -> list[np.ndarray]:
    """Decode AV1/H264 videos via ffmpeg (OpenCV often lacks AV1 support)."""
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True)
    frame_size = width * height * 3
    raw = proc.stdout
    if not raw or len(raw) % frame_size != 0:
        raise RuntimeError(
            f"ffmpeg decode failed for {path}: got {len(raw)} bytes, "
            f"expected multiple of {frame_size}"
        )
    n = len(raw) // frame_size
    return [
        np.frombuffer(raw, dtype=np.uint8, offset=i * frame_size, count=frame_size).reshape(
            height, width, 3
        )
        for i in range(n)
    ]


def _video_path(root: Path, video_key: str, chunk: str, episode_index: int) -> Path:
    return root / "videos" / chunk / video_key / f"episode_{episode_index:06d}.mp4"


def load_episode(
    root: Path,
    episode_index: int,
    cameras: dict[str, str],
    chunks_size: int = 1000,
) -> dict[str, list]:
    chunk = f"chunk-{episode_index // chunks_size:03d}"
    pq_path = root / "data" / chunk / f"episode_{episode_index:06d}.parquet"

    table = pq.read_table(pq_path)
    n = len(table)

    # Decode every requested camera and check frame counts agree with the table.
    view_frames: dict[str, list[np.ndarray]] = {}
    for col_name, video_key in cameras.items():
        vid_path = _video_path(root, video_key, chunk, episode_index)
        frames = read_video_frames(vid_path)
        if len(frames) != n:
            raise ValueError(
                f"Episode {episode_index}, view '{video_key}': "
                f"parquet rows={n}, video frames={len(frames)}"
            )
        view_frames[col_name] = frames

    states = np.stack(table[STATE_KEY].to_numpy(zero_copy_only=False))
    actions = np.stack(table[ACTION_KEY].to_numpy(zero_copy_only=False))

    episode: dict[str, list] = {
        "proprio": [s.astype(np.float32) for s in states],
        "action": [a.astype(np.float32) for a in actions],
    }
    for col_name, frames in view_frames.items():
        episode[col_name] = [f.astype(np.uint8) for f in frames]
    return episode


def convert(
    root: Path,
    out_lance: Path,
    cameras: dict[str, str],
    max_episodes: int | None = None,
) -> None:
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    chunks_size = int(info.get("chunks_size", 1000))

    # Validate requested cameras exist in the source before doing any work.
    available = set(info.get("features", {}).keys())
    missing = [v for v in cameras.values() if v not in available]
    if missing:
        raise KeyError(
            f"Requested cameras not found in dataset features: {missing}. "
            f"Available image features: "
            f"{sorted(k for k in available if k.startswith('observation.images.'))}"
        )

    episodes_meta = []
    with open(root / "meta/episodes.jsonl", encoding="utf-8") as f:
        for line in f:
            episodes_meta.append(json.loads(line))
    if max_episodes is not None:
        episodes_meta = episodes_meta[:max_episodes]

    print(f"Converting {len(episodes_meta)} episodes with views: {list(cameras)}")

    writer_cls = swm.data.format.get_format("lance")

    def episodes():
        for i, ep in enumerate(episodes_meta):
            ep_idx = ep["episode_index"]
            print(f"  [{i + 1}/{len(episodes_meta)}] episode {ep_idx}")
            yield load_episode(root, ep_idx, cameras, chunks_size)

    out_lance = out_lance.resolve()
    out_lance.parent.mkdir(parents=True, exist_ok=True)
    with writer_cls.open_writer(out_lance, mode="overwrite") as writer:
        writer.write_episodes(episodes())

    ds = swm.data.load_dataset(str(out_lance))
    print(f"\nWrote Lance dataset: {out_lance}")
    print(f"  episodes: {len(ds.lengths)}, rows: {sum(ds.lengths)}")
    print(f"  columns: {ds.column_names}")
    print(f"  action dim: {ds.get_dim('action')}, proprio dim: {ds.get_dim('proprio')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local LeRobot dataset dir")
    parser.add_argument("--out", type=Path, required=True, help="Output *.lance path")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=None,
        help=(
            "Override views as 'col=video_key' pairs, e.g. "
            "pixels=observation.images.top_head. Defaults to the 3 built-in views."
        ),
    )
    args = parser.parse_args()

    cameras = CAMERAS
    if args.cameras:
        cameras = {}
        for pair in args.cameras:
            col, _, key = pair.partition("=")
            if not key:
                raise ValueError(f"--cameras entry must be 'col=video_key', got {pair!r}")
            cameras[col] = key

    convert(args.root, args.out, cameras, args.max_episodes)


if __name__ == "__main__":
    main()
