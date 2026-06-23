#!/usr/bin/env python3
"""Sanity-check the 3-view Lance dataset: dump a few frames from each view.

Saves a montage PNG (rows = sampled frames, cols = the 3 views) so you can
eyeball that pixels / pixels_left / pixels_right are the right cameras and are
time-aligned. Does not need a GPU or the model.

    python data/peek_multiview.py --lance data/mv.lance --out montage.png
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image

import stable_worldmodel as swm


VIEWS = ["pixels", "pixels_left", "pixels_right"]


def decode(blob) -> np.ndarray:
    if isinstance(blob, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(blob))) as img:
            return np.array(img.convert("RGB"))
    raise TypeError(f"expected JPEG bytes, got {type(blob)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lance", required=True, help="multi-view Lance dataset path")
    p.add_argument("--rows", type=int, nargs="+", default=[0, 1, 2],
                   help="which global row indices to dump")
    p.add_argument("--out", default="montage.png")
    args = p.parse_args()

    ds = swm.data.load_dataset(args.lance)
    print("columns:", ds.column_names)

    data = ds.get_row_data(args.rows)  # dict: col -> array (image cols are bytes)

    grid_rows = []
    for i in range(len(args.rows)):
        imgs = [decode(data[v][i]) for v in VIEWS]
        h = min(im.shape[0] for im in imgs)
        w = min(im.shape[1] for im in imgs)
        imgs = [im[:h, :w] for im in imgs]
        grid_rows.append(np.concatenate(imgs, axis=1))  # side-by-side
    montage = np.concatenate(grid_rows, axis=0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(montage).save(out)
    print(f"saved montage: {out}")
    print(f"  layout: {len(args.rows)} rows (frames {args.rows}) x 3 cols ({VIEWS})")
    print("  left -> right: top_head | hand_left | hand_right")


if __name__ == "__main__":
    main()
