"""Prepare the cover photograph for the ebook cover page.

The source image (``cover.jpeg``) is a studio shot of a conch on a cool white
sweep (roughly #F0F2F7). The cover page is warm cream (#FBF8F4), so pasting the
photograph straight in leaves a visible rectangular seam. This script replaces
the sweep with the page cream and applies a mild warm grade, producing
``cover_shell.jpg``, which ``00_cover.tex`` includes.

Background detection uses luminance *and* saturation rather than luminance
alone: the sweep is bright and almost neutral, while even the palest parts of
the shell keep a warm cast, so a luminance-only threshold would eat the
highlights on the spire.

Run from the ebook directory:

    python3 tools/prepare_cover_image.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path("cover.jpeg")
DST = Path("cover_shell.jpg")

PAGE_CREAM = np.array([0.984, 0.972, 0.957])  # #FBF8F4
WARM_GAIN = np.array([1.035, 0.998, 0.955])
CROP = (250, 60, 2200, 1320)  # left, upper, right, lower


def background_mask(rgb: np.ndarray) -> np.ndarray:
    """Return a soft 0..1 mask that is 1 on the studio sweep, 0 on the subject."""
    mx, mn = rgb.max(-1), rgb.min(-1)
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    bright = np.clip((luma - 0.845) / 0.075, 0.0, 1.0)
    neutral = np.clip((0.075 - sat) / 0.045, 0.0, 1.0)
    return bright * neutral


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"missing source image: {SRC.resolve()}")

    rgb = np.asarray(Image.open(SRC).convert("RGB"), dtype=np.float32) / 255.0
    mask = background_mask(rgb)[..., None]

    # Grade the subject FIRST, then paint the cream in. Doing it the other way
    # round pushes the cream itself off #FBF8F4 and the photograph reappears as
    # a visible rectangle against the page.
    graded = np.clip(rgb * WARM_GAIN, 0.0, 1.0) ** 0.97
    out = graded * (1.0 - mask) + PAGE_CREAM * mask

    image = Image.fromarray((out * 255.0).astype(np.uint8)).crop(CROP)
    image.save(DST, quality=97, subsampling=0)
    print(f"wrote {DST} ({image.width}x{image.height})")


if __name__ == "__main__":
    main()
