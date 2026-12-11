"""Prepare the T-pose character for 2D skinning in TouchDesigner.

Outputs (in assets/):
  character_rgba.png   - character with background removed (rembg, u2net_human_seg)
  weights_a.png        - RGB bone weights: R=head, G=arm_L_upper, B=arm_L_fore (A=1)
  weights_b.png        - RGB bone weights: R=arm_R_upper, G=arm_R_fore, B=torso (A=1)
  weights_c.png        - RGB bone weights: R=hand_L, G=hand_R, B=0 (A=1)
  (alpha is kept at 1 because TouchDesigner premultiplies RGB by alpha on load)
  labels_debug.png     - hard label map, colour coded, for checking the cut
  rig.json             - pivots (uv, y up) used by the shader

"Screen-left" / "screen-right" = as seen in the image. The character's own right
arm is the screen-left one (_L in this file means screen-left).

Run:  python scripts/prepare_character.py
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
# tpose_clean.png = tpose.png with its PNG metadata stripped (the original embeds a
# ComfyUI workflow, which must not be committed). The original stays local only.
SRC = os.path.join(ASSETS, "tpose_clean.png")

# ---- Rig definition in source pixel coords (2048x2048, y down) -------------
RIG = {
    "neck":       (1032, 905),   # head pivot
    "shoulder_L": (835, 1000),
    "elbow_L":    (668, 1040),
    "shoulder_R": (1228, 1000),
    "elbow_R":    (1395, 1040),
    "pelvis":     (1032, 1400),  # torso pivot (future lean)
    "wrist_L":    (517, 1023),   # hand pivot
    "wrist_R":    (1546, 1023),
    "hand_L":     (330, 985),    # rest pose only (hand direction, ~middle knuckles)
    "hand_R":     (1734, 985),
}
HEAD_MAX_Y = 885          # pixels above this line (y smaller) belong to the head
HEAD_MIN_X, HEAD_MAX_X = 590, 1470  # ...within this x range (keeps thumbs on the arms)
ARM_MAX_Y = 1165          # arms never extend below this
ARM_L_MAX_X = 828         # screen-left arm: x < this
ARM_R_MIN_X = 1236        # screen-right arm: x > this
BLEND_PX = 22             # weight feather radius at joints
BG_TOLERANCE = 0.06       # edge pixels this close to the background colour become transparent


def cutout(img):
    from rembg import new_session, remove
    sess = new_session("u2net_human_seg")
    out = remove(img, session=sess, post_process_mask=True)
    a = np.array(out)
    # rembg sometimes misses pale shoes/shirt; union with u2net general mask
    sess2 = new_session("isnet-general-use")
    a2 = np.array(remove(img, session=sess2, only_mask=True))
    alpha = np.maximum(a[..., 3], a2 if a2.ndim == 2 else a2[..., 0])
    rgba = np.dstack([np.array(img.convert("RGB")), alpha])
    return rgba


def labels(alpha):
    h, w = alpha.shape
    yy, xx = np.mgrid[0:h, 0:w]
    lab = np.full((h, w), 5, np.uint8)  # 5 = torso by default
    head = (yy < HEAD_MAX_Y) & (xx > HEAD_MIN_X) & (xx < HEAD_MAX_X)
    armL = (xx < ARM_L_MAX_X) & (yy < ARM_MAX_Y) & ~head
    armR = (xx > ARM_R_MIN_X) & (yy < ARM_MAX_Y) & ~head

    def split(arm, shoulder, elbow):
        # split along the line perpendicular to the upper-arm bone through the elbow
        sx, sy = shoulder
        ex, ey = elbow
        dx, dy = ex - sx, ey - sy
        t = ((xx - sx) * dx + (yy - sy) * dy) / float(dx * dx + dy * dy)
        return arm & (t < 1.0), arm & (t >= 1.0)

    Lu, Lf = split(armL, RIG["shoulder_L"], RIG["elbow_L"])
    Ru, Rf = split(armR, RIG["shoulder_R"], RIG["elbow_R"])
    lab[head] = 0
    lab[Lu] = 1
    lab[Lf] = 2
    lab[Ru] = 3
    lab[Rf] = 4
    # hands: beyond the wrist line (perpendicular to the forearm)
    _, Lh = split(Lf, RIG["elbow_L"], RIG["wrist_L"])
    _, Rh = split(Rf, RIG["elbow_R"], RIG["wrist_R"])
    lab[Lh] = 6
    lab[Rh] = 7
    # Empty (transparent) pixels take the label of the nearest opaque pixel, so the
    # weight blur only mixes parts that actually touch (stops ears blending with arms).
    from scipy.ndimage import distance_transform_edt
    empty = alpha < 128
    _, (iy, ix) = distance_transform_edt(empty, return_indices=True)
    lab = lab[iy, ix]
    return lab


def weights(lab):
    n = 8
    k = BLEND_PX * 2 + 1
    ws = []
    for i in range(n):
        m = (lab == i).astype(np.float32)
        ws.append(cv2.GaussianBlur(m, (k, k), BLEND_PX / 2.0))
    W = np.stack(ws, -1)
    # head must not blend with arms; arms must not blend with each other
    W /= np.maximum(W.sum(-1, keepdims=True), 1e-6)
    return W


def decontaminate(rgba):
    """Remove the light-grey background colour baked into soft edge pixels.

    Edge pixels are a mix I = a*F + (1-a)*B. Estimate the local background B from
    the fully transparent area, solve for the foreground F, and for very faint
    pixels fall back to the colour of the nearest solid pixel. Every pixel's RGB
    is also filled outward (alpha 0 areas get the nearest solid colour) so
    texture filtering never pulls grey back in.
    """
    from scipy.ndimage import distance_transform_edt
    I = rgba[..., :3].astype(np.float32) / 255.0
    a = rgba[..., 3].astype(np.float32) / 255.0

    # local background colour: normalised blur of pixels that are clearly background
    bgmask = (a < 0.02).astype(np.float32)
    k = (151, 151)
    num = cv2.GaussianBlur(I * bgmask[..., None], k, 0)
    den = cv2.GaussianBlur(bgmask, k, 0)[..., None]
    B = num / np.maximum(den, 1e-4)

    # Near the matte edge, pixels that are basically the background colour (gaps
    # behind the ears, between fingers) are made transparent.
    edge_band = cv2.dilate((a < 0.5).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    close = np.linalg.norm(I - B, axis=-1) < BG_TOLERANCE
    a = np.where(edge_band & close, 0.0, a)
    a = cv2.GaussianBlur(a, (3, 3), 0)

    F = (I - (1.0 - a[..., None]) * B) / np.maximum(a[..., None], 1e-3)
    F = np.clip(F, 0.0, 1.0)

    # colour of the nearest solid pixel
    solid = a > 0.95
    _, (iy, ix) = distance_transform_edt(~solid, return_indices=True)
    N = I[iy, ix]

    # trust the unmixed colour for mostly-opaque pixels, nearest-solid for faint ones
    t = np.clip((a - 0.25) / 0.5, 0.0, 1.0)[..., None]
    out = np.where(solid[..., None], I, F * t + N * (1.0 - t))
    rgba = rgba.copy()
    rgba[..., :3] = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return rgba


def main():
    img = Image.open(SRC).convert("RGB")
    w, h = img.size
    rgba_path = os.path.join(ASSETS, "character_rgba.png")
    if os.path.exists(rgba_path) and "--recut" not in sys.argv:
        rgba = np.array(Image.open(rgba_path))
    else:
        rgba = cutout(img)
        # pull the matte in a few px to drop the light background fringe
        a = rgba[..., 3]
        a = cv2.erode(a, np.ones((5, 5), np.uint8))
        rgba[..., 3] = cv2.GaussianBlur(a, (3, 3), 0)
        rgba = decontaminate(rgba)
        Image.fromarray(rgba).save(rgba_path)
    lab = labels(rgba[..., 3])
    W = weights(lab)
    to8 = lambda x: np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)
    one = np.ones((h, w, 1), np.float32)
    wa = np.concatenate([W[..., 0:3], one], -1)
    wb = np.concatenate([W[..., 3:6], one], -1)
    Image.fromarray(to8(wa), "RGBA").save(os.path.join(ASSETS, "weights_a.png"))
    Image.fromarray(to8(wb), "RGBA").save(os.path.join(ASSETS, "weights_b.png"))
    wc = np.concatenate([W[..., 6:8], np.zeros((h, w, 1), np.float32), one], -1)
    Image.fromarray(to8(wc), "RGBA").save(os.path.join(ASSETS, "weights_c.png"))

    pal = np.array([[255, 200, 0], [0, 180, 255], [0, 80, 255], [255, 60, 160], [200, 0, 90], [120, 220, 120], [120, 120, 255], [255, 120, 200]], np.uint8)
    dbg = (pal[lab] * 0.6 + rgba[..., :3] * 0.4).astype(np.uint8)
    dbg[rgba[..., 3] < 128] = (dbg[rgba[..., 3] < 128] * 0.25).astype(np.uint8)
    for k, (x, y) in RIG.items():
        cv2.circle(dbg, (x, y), 14, (255, 0, 0), -1)
    Image.fromarray(dbg).save(os.path.join(ASSETS, "labels_debug.png"))

    rig_uv = {k: [x / w, 1.0 - y / h] for k, (x, y) in RIG.items()}
    with open(os.path.join(ASSETS, "rig.json"), "w") as f:
        json.dump({"size": [w, h], "pivots_px": RIG, "pivots_uv": rig_uv}, f, indent=2)
    print("ok", rig_uv)


if __name__ == "__main__":
    main()
