# TD Puppeteering

Drive a 2D character (a single T-pose image) with MediaPipe pose tracking in TouchDesigner.

Phase 1 (done): head roll and turn, arms, wrists, fingers (thumb + 3 per hand), brows / smile / jaw / blinks, slight torso lean.
Phase 2 (started): legs. Thighs rotate about the hips and shins (with the feet) about the knees, from MediaPipe hip / knee / ankle landmarks (legL_upper, legL_lower, legR_upper, legR_lower in script_pose). Legs the camera can't see ease back to the rest pose. Leg weights: weights_e.png (R/G = screen-left thigh/shin, B = screen-right thigh) and weights_c.png B (screen-right shin). Puppet page: **Leg Gain**.
Phase 2 (planned): full body (hips, legs).

## How it works

1. `scripts/prepare_character.py` (run once per character, outside TD)
   - removes the background with `rembg` -> `assets/character_rgba.png`
   - labels each pixel as head / upper arm / forearm / torso using the pivots in `RIG`
   - feathers the labels into smooth bone weights -> `assets/weights_a.png`, `assets/weights_b.png`
   - writes `assets/rig.json` (pivots) and `assets/labels_debug.png` (check the cut here)
2. `/project1/puppet` in `Puppeteering.toe`
   - `script_pose` (callbacks: `scripts/pose_to_angles.py`) reads the MediaPipe `pose` DAT and
     turns shoulder/elbow/wrist/eye landmarks into bone rotations relative to the character's rest pose
   - `lag_angles` smooths them, `null_angles` feeds the material uniforms
   - `geo_puppet` is a 256x256 grid; `mat_puppet` (`shaders/puppet_vert.glsl`) places each vertex by
     2D linear-blend skinning over 6 bones, so joints bend smoothly with no cut-out gaps
   - `render_puppet` -> `null_out` is the transparent 1080x1080 output

## Puppet parameters (`/project1/puppet`, page "Puppet")

| Parameter | What it does |
|---|---|
| Pose DAT | MediaPipe pose JSON (defaults to `MediaPipe/pose`) |
| Flip X | swap which tracked arm drives which character arm (mirror vs camera view) |
| Min Visibility | landmark visibility needed before a joint is trusted |
| Head Gain / Torso Lean Gain / Hand Gain | scale head roll, body lean and wrist bend |
| Relax Arms When Lost | arms ease down when out of frame |
| Smoothing (s) | lag on all angles |
| Arm Depth | how far arms draw in front of the body |

Face page: **Face DAT** (MediaPipe `face_landmarks`), **Face Active** (follows *Detect Face Landmarks*), **Face Gain**, and the warp sizes **Brow Lift / Smile Lift / Jaw Drop** (uv units). `script_face` (`scripts/face_to_controls.py`) turns blendshapes into brow / smile / jaw / blink controls; the vertex shader warps those face regions before the head bone.

## New character

Put a front-facing T-pose image in `assets/`, edit `SRC` and the `RIG` pixel coordinates in
`scripts/prepare_character.py`, run it with `--recut`, check `labels_debug.png`, then copy the uv
pivots from `rig.json` into the constants at the top of `shaders/puppet_vert.glsl`.

Requires Python with `rembg`, `opencv-python`, `scipy`, `numpy`, `Pillow`.

Hands page: **Hands DAT** (MediaPipe `hands`), **Hands Active** (follows *Detect Gestures*), **Finger Gain**, **Bend When Open / Fist** (total joint bend in radians mapped to curl 0..1). `script_hands` (`scripts/hands_to_fingers.py`) measures each finger's bend from the 3D hand landmarks; `weights_d.png` holds finger id (R) and curl weight (G); the shader shrinks curled fingers toward their knuckle and folds the thumb in.

Head turn: `script_face` reads the head's yaw from MediaPipe's face transformation matrix (falls back to the face-edge landmarks) into the `yaw` channel. The vertex shader slides each row of the head as if it sat on a sphere: the face moves toward the turn, the outline stays put, the far side compresses and the far ear tucks against the skull. Face page: **Head Turn Gain**, **Head Turn Max (deg)** (45), **Head Turn Strength** (0.65), **Chin Follow** (0.7: how far the chin travels with the face) and **Neck Twist Base** (uv y 0.53: where the neck stops following, so it twists gently instead of shearing).
Head nod: `script_face` reads pitch from the same face matrix (+ = looking down) minus **Head Nod Neutral** (15 deg, because a webcam above the screen sees you looking down a little) into `pitch`. The vertex shader slides each column of the face up or down the skull like the turn does for rows, outline fixed. Face page: **Head Nod Gain**, **Head Nod Max (deg)** (30), **Head Nod Neutral (deg)**, **Head Nod Strength** (0.55).

Mouth: `scripts/prepare_mouth.py` aligns `assets/tpose_mouthopen.webp` to the T-pose (affine ECC on the face), colour-matches it and writes `assets/mouth_open.png` (alpha = soft mouth mask). The frag shader fades it in with the jaw value between **Mouth Art Fade Start / End** (Face page).
Fists: `scripts/prepare_fists.py` aligns `assets/tpose_fists.webp` to the T-pose (ECC on the body with the hands masked), cuts it out and keeps only the hand areas in `assets/hands_fist.png`. The frag shader composites that art over each finger's band as the finger curls (the palm follows the hand's average curl, band edges are softened), between **Fist Art Fade Start / End**; **Geometric Curl** scales the per-joint finger fold that tucks fingers away underneath it (Hands page).
Palms-down hands: `prepare_fists.py` also aligns `assets/tpose_palmsdown.webp` and `tpose_palmsdownfist.webp` into `hands_side.png` / `hands_side_fist.png` (skin tone matched to the base on the forearm) and writes `hands_mask.png` (each hand plus a bit of wrist). `script_hands` outputs `L_side` / `R_side`: 0 when the palm or back of the hand faces the camera, 1 when the hand is edge-on, and a hand that isn't detected goes to side 1 with all fingers curled, so the character rests in its sideways fists. The frag shader swaps the whole hand to the side art (open, or closed by the average curl) by that amount, and the vertex shader turns the geometric finger curl off for it. Hands page: **Edge-on Below** / **Palm Facing Above** (how squarely the palm must face the camera).
Mouth: `scripts/prepare_mouth.py` aligns `assets/tpose_mouthopen.webp` to the T-pose (affine ECC on the face), colour-matches it and writes `assets/mouth_open.png` (alpha = soft mouth mask). The frag shader fades it in with the jaw value between **Mouth Art Fade Start / End** (Face page).

Feet, hips, crouch / jump, depth (also in `script_pose`):
- **Feet** rotate about the ankles from the ankle -> toe direction relative to the shin (`footL` / `footR`, weights in `weights_f.png`). Puppet page: **Foot Gain** (0.6).
- **Hip tilt** (`hips`): the hip line against the shoulder line; the whole leg chain rotates about the middle of the hips. **Hip Tilt Gain**.
- **Crouch / jump** (`rise`): your shoulder height against its average over the last few seconds, in shoulder widths, scaled to the character. Jumping lifts the whole body; crouching lowers it with the feet planted and the legs squashed. **Crouch / Jump Gain**, **Crouch / Jump Baseline (s)** (3: how fast a new standing height becomes "normal").
- **Depth** (`reachL` / `reachR`, 0..1): the larger of (a) how far the wrist is in front of the shoulder in MediaPipe's world landmarks over **Reach Range** (0.1 m; MediaPipe's z is very compressed) and (b) how much shorter the arm looks on screen than **Arm Length** (1.4 x your shoulder width), with a 10% dead zone and a 55% shortening counting as a full reach. The forearm and hand grow about the elbow by up to **Reach Zoom** (0.4) and draw further in front. Recent peaks of both estimates are kept in `op('script_pose').storage['reach_dbg']` for tuning.
Robustness: the tracking scripts drop NaN values and snap values under 1e-6 to 0 (float32 denormals made the lag CHOPs output NaN and blanked the render), and the vertex shader replaces any NaN/inf angle with 0 (bit test, since isnan() can be optimised away).


Camera without the room: `/project1/nvbackground1` (NVIDIA Background TOP, needs an RTX GPU) outputs a person matte in alpha only. `glsl_mask` multiplies the MediaPipe `video` output by it (premultiplied, room transparent) into `null1`.
