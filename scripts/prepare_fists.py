"""Align the fists variant to the T-pose and export the fists as an overlay.

Input : assets/tpose_fists.webp (a re-render of tpose_clean.png with closed hands)
Output: assets/hands_fist.png    - 2048x2048 RGBA, aligned, background removed, only the
                                   hand areas kept (alpha 0 elsewhere)
        assets/fists_align_debug.png

The shader crossfades the hand area into this art as the fingers curl. Which pixels
count as "hand" comes from weights_c.png (made by prepare_character.py), so run that first.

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
VARIANT = os.path.join(ASSETS, "tpose_fists.webp")
HAND_DILATE = 61   # px grown around the hand labels for the fist cut


def main():
    base_rgba = np.array(Image.open(os.path.join(ASSETS, "character_rgba.png")))
    base = np.array(Image.open(pc.SRC).convert("RGB"))
    h, w = base.shape[:2]
    var_img = Image.open(VARIANT).convert("RGB").resize((w, h), Image.LANCZOS)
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
    rgba[..., 3] = (rgba[..., 3].astype(np.float32) * keep).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(os.path.join(ASSETS, "hands_fist.png"))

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
    dbg.save(os.path.join(ASSETS, "fists_align_debug.png"))
    print("ok")


if __name__ == "__main__":
    main()
