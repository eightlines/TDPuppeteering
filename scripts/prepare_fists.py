"""Align the hand variants to the T-pose and export their hands as overlays.

Inputs (re-renders of tpose_clean.png with different hands) -> outputs:
  assets/tpose_fists.webp          -> assets/hands_fist.png       (front, closed)
  assets/tpose_palmsdown.webp      -> assets/hands_side.png       (palms down / sideways, open)
  assets/tpose_palmsdownfist.webp  -> assets/hands_side_fist.png  (palms down / sideways, closed)
Each output is 2048x2048 RGBA, aligned, background removed, only the hand areas kept
(alpha 0 elsewhere), plus a <name>_align_debug.png. The variant's skin tone is matched to
the base on the forearm. Also writes assets/hands_mask.png (R/G = left/right hand area).

The shader crossfades the hand area into these as the fingers curl / the hand turns
sideways. Which pixels count as "hand" comes from weights_c.png (made by
prepare_character.py), so run that first.

Run:  python scripts/prepare_fists.py
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_character as pc  # noqa: E402

ASSETS = pc.ASSETS
VARIANTS = [
    ("tpose_fists.webp", "hands_fist.png", "fists_align_debug.png"),
    ("tpose_palmsdown.webp", "hands_side.png", "side_align_debug.png"),
    ("tpose_palmsdownfist.webp", "hands_side_fist.png", "side_fist_align_debug.png"),
]
HAND_DILATE = 61   # px grown around the hand labels for the cut


def write_mask():
    """hands_mask.png: R = screen-left hand area, G = screen-right, grown into the wrist
    like the cut above. The shader swaps whole hands inside it."""
    wc = np.array(Image.open(os.path.join(ASSETS, "weights_c.png")))[..., :2].astype(np.float32) / 255
    out = np.zeros(wc.shape[:2] + (3,), np.uint8)
    for ch in range(2):
        m = cv2.dilate((wc[..., ch] > 0.5).astype(np.uint8), np.ones((HAND_DILATE, HAND_DILATE), np.uint8))
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 6)
        out[..., ch] = np.clip(m * 255, 0, 255).astype(np.uint8)
    Image.fromarray(out, "RGB").save(os.path.join(ASSETS, "hands_mask.png"))


def main():
    write_mask()
    for src, out, dbg in VARIANTS:
        print(src)
        export(os.path.join(ASSETS, src), out, dbg)


def export(variant, out_name, dbg_name):
    base_rgba = np.array(Image.open(os.path.join(ASSETS, "character_rgba.png")))
    base = np.array(Image.open(pc.SRC).convert("RGB"))
    h, w = base.shape[:2]
    var_img = Image.open(variant).convert("RGB").resize((w, h), Image.LANCZOS)
    var = np.array(var_img)

    # hand region from the weight maps (R = screen-left hand, G = screen-right hand)
    wc = np.array(Image.open(os.path.join(ASSETS, "weights_c.png")))[..., :2].astype(np.float32) / 255
    hands = (wc.max(-1) > 0.5).astype(np.uint8)
    hands_big = cv2.dilate(hands, np.ones((HAND_DILATE, HAND_DILATE), np.uint8))

    # align on the body, ignoring the hands (the part that differs)
    g0 = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    g1 = cv2.cvtColor(var, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    body = ((base_rgba[..., 3] > 128) & (hands_big == 0)).astype(np.uint8) * 255
    body = cv2.dilate(body, np.ones((15, 15), np.uint8))
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    cc, warp = cv2.findTransformECC(g0, g1, warp, cv2.MOTION_AFFINE, crit, body, 5)
    aligned = cv2.warpAffine(var, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    print("ECC correlation %.4f, warp:\n%s" % (cc, warp))

    # cut out the aligned variant the same way as the main character
    rgba = pc.cutout(Image.fromarray(aligned))
    a = cv2.erode(rgba[..., 3], np.ones((5, 5), np.uint8))
    rgba[..., 3] = cv2.GaussianBlur(a, (3, 3), 0)
    rgba = pc.decontaminate(rgba)

    # keep only the hands (soft edge toward the wrist so it blends into the forearm)
    keep = cv2.GaussianBlur(hands_big.astype(np.float32), (0, 0), 6)

    # match the variant's skin tone to the base on the forearm overlap, so there is no
    # visible seam where the art changes at the wrist
    band = ((keep > 0.3) & (wc.max(-1) < 0.5) & (base_rgba[..., 3] > 230) & (rgba[..., 3] > 230))
    if band.sum() > 200:
        b_mean = base_rgba[..., :3][band].astype(np.float32).mean(0)
        v_mean = rgba[..., :3][band].astype(np.float32).mean(0)
        gain = b_mean / np.maximum(v_mean, 1.0)
        print("tone gain", np.round(gain, 3))
        rgba[..., :3] = np.clip(rgba[..., :3].astype(np.float32) * gain, 0, 255).astype(np.uint8)

    rgba[..., 3] = (rgba[..., 3].astype(np.float32) * keep).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(os.path.join(ASSETS, out_name))

    # debug: base hands | fist hands
    def dark(arr):
        im = Image.fromarray(arr, "RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 50, 255))
        bg.alpha_composite(im)
        return bg.convert("RGB")

    tiles = []
    for box in ((250, 800, 600, 1150), (1463, 800, 1813, 1150)):
        tiles += [dark(base_rgba).crop(box), dark(rgba).crop(box)]
    dbg = Image.new("RGB", (350 * 4, 350))
    for i, t in enumerate(tiles):
        dbg.paste(t, (i * 350, 0))
    dbg.save(os.path.join(ASSETS, dbg_name))
    print("ok")


if __name__ == "__main__":
    main()
