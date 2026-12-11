"""Align the mouth-open variant to the T-pose and export the open mouth as an overlay.

Input : assets/tpose_mouthopen.webp (any size; a re-render/edit of tpose_clean.png)
Output: assets/mouth_open.png - 2048x2048 RGBA, aligned to tpose_clean.png, alpha = soft
        mask around the mouth. The shader blends it in with the jaw value.
        assets/mouth_align_debug.png - original / aligned variant / overlay, for checking.

Alignment: affine ECC on the face (grayscale), so small shifts/scales between the two
renders don't matter. Metadata of the input is never copied.

Run:  python scripts/prepare_mouth.py
"""
import os

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
BASE = os.path.join(ASSETS, "tpose_clean.png")
VARIANT = os.path.join(ASSETS, "tpose_mouthopen.webp")

FACE_BOX = (620, 250, 1440, 900)      # x0, y0, x1, y1 in base px: region used for alignment
MOUTH_CENTER = (1033, 735)            # base px
MOUTH_RADII = (175, 95)               # ellipse radii (px) of the patch taken from the variant
FEATHER = 35                          # px


def main():
    base = np.array(Image.open(BASE).convert("RGB"))
    h, w = base.shape[:2]
    var = np.array(Image.open(VARIANT).convert("RGB").resize((w, h), Image.LANCZOS))

    x0, y0, x1, y1 = FACE_BOX
    g0 = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    g1 = cv2.cvtColor(var, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    mask = np.zeros((h, w), np.uint8)
    mask[y0:y1, x0:x1] = 255
    # keep the mouth itself out of the alignment (it's the part that differs)
    cv2.ellipse(mask, MOUTH_CENTER, (MOUTH_RADII[0] + 30, MOUTH_RADII[1] + 30), 0, 0, 360, 0, -1)
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    cc, warp = cv2.findTransformECC(g0, g1, warp, cv2.MOTION_AFFINE, crit, mask, 5)
    aligned = cv2.warpAffine(var, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    print("ECC correlation %.4f, warp:\n%s" % (cc, warp))

    # soft elliptical mask around the mouth
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, MOUTH_CENTER, MOUTH_RADII, 0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), FEATHER / 2.0)

    # match the variant's overall colour to the base around the mouth (renders differ a bit)
    ring = (m > 0.05) & (m < 0.5)
    for c in range(3):
        mb, ma = base[..., c][ring].mean(), aligned[..., c][ring].mean()
        aligned[..., c] = np.clip(aligned[..., c].astype(np.float32) * (mb / max(ma, 1)), 0, 255).astype(np.uint8)

    out = np.dstack([aligned, np.clip(m * 255 + 0.5, 0, 255).astype(np.uint8)])
    Image.fromarray(out, "RGBA").save(os.path.join(ASSETS, "mouth_open.png"))

    # debug strip: base | aligned variant | blended
    cx, cy = MOUTH_CENTER
    box = (cx - 260, cy - 200, cx + 260, cy + 160)
    blend = (base * (1 - m[..., None]) + aligned * m[..., None]).astype(np.uint8)
    tiles = [Image.fromarray(a).crop(box) for a in (base, aligned, blend)]
    dbg = Image.new("RGB", (tiles[0].width * 3, tiles[0].height))
    for i, t in enumerate(tiles):
        dbg.paste(t, (i * t.width, 0))
    dbg.save(os.path.join(ASSETS, "mouth_align_debug.png"))
    print("ok")


if __name__ == "__main__":
    main()
