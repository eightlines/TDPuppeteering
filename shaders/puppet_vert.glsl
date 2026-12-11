// 2D linear-blend skinning of the T-pose character.
// Mesh = grid whose uv covers the image. Every vertex is placed from its uv,
// blended over 8 bones using the weight maps made by scripts/prepare_character.py.
// Pivots are uv (0..1, y up) and must match assets/rig.json.

uniform sampler2D sWeightsA;   // R head, G armL upper, B armL fore
uniform sampler2D sWeightsB;   // R armR upper, G armR fore, B torso
uniform sampler2D sWeightsC;   // R handL, G handR, B legR lower
uniform sampler2D sWeightsE;   // R legL upper, G legL lower, B legR upper
uniform sampler2D sWeightsF;   // R footL, G footR
uniform sampler2D sWeightsD;   // R finger id * 28/255 (1..8), G curl weight

uniform vec4 uAnglesA;         // head, armL_upper, armL_fore, armR_upper (radians, CCW)
uniform vec4 uAnglesB;         // armR_fore, torso, offset x, offset y (uv units)
uniform vec4 uAnglesC;         // handL, handR (radians, local to the forearm)
uniform vec4 uAnglesD;         // legL upper, legL lower, legR upper, legR lower (thigh local to the hips, shin to the thigh)
uniform vec4 uAnglesE;         // footL, footR (local to the shin), hip tilt, unused
uniform vec4 uNod;             // x = pitch (radians, + = looking down), y = nod strength
uniform vec4 uBody;            // x = rise (crouch - / jump +, uv), y/z = reach L/R (0..1), w = reach zoom
uniform vec4 uFace;            // brow L, brow R, smile, jaw open (from face blendshapes)
uniform vec4 uFaceAmount;      // brow lift, smile lift, jaw drop (uv units), unused
uniform vec4 uFingersL;        // curl 0..1: thumb, finger1 (by thumb), finger2, finger3 (screen-left hand)
uniform vec4 uFingersR;        // same for the screen-right hand
uniform vec4 uFingerGeo;       // x = strength of the geometric finger curl
uniform vec4 uSide;            // x/y = screen-left/right hand edge-on 0..1 (side art, no geometric curl)
uniform float uArmDepth;       // how far arms sit in front of the body
uniform vec4 uHead;            // x = yaw (radians, + = nose toward screen-right), y = turn strength,
                               // z = chin follow 0..1, w = uv y where the neck stops twisting

const vec2 NECK   = vec2(0.50390625, 0.55810547);
const vec2 SH_L   = vec2(0.40771484, 0.51171875);
const vec2 EL_L   = vec2(0.32617188, 0.49218750);
const vec2 SH_R   = vec2(0.59960938, 0.51171875);
const vec2 EL_R   = vec2(0.68115234, 0.49218750);
const vec2 WR_L   = vec2(0.25244141, 0.50048828);
const vec2 WR_R   = vec2(0.75488281, 0.50048828);
const vec2 PELVIS = vec2(0.50390625, 0.31640625);
const vec2 HIP_L  = vec2(0.45166016, 0.27734375);
const vec2 KNEE_L = vec2(0.43212891, 0.19433594);
const vec2 HIP_R  = vec2(0.55419922, 0.27734375);
const vec2 KNEE_R = vec2(0.57373047, 0.19433594);
const vec2 ANKLE_L = vec2(0.42480469, 0.12597656);
const vec2 ANKLE_R = vec2(0.58105469, 0.12597656);
const vec2 HIP_C  = vec2(0.50390625, 0.27734375);   // middle of the hip line

// fingers (uv, y up): knuckle and tip, screen-left hand thumb..finger3 then screen-right hand
const vec2 FINGER_K[8] = vec2[8](vec2(0.22803, 0.53760), vec2(0.19531, 0.53467), vec2(0.19043, 0.51172), vec2(0.20020, 0.48584), vec2(0.77930, 0.53760), vec2(0.81201, 0.53467), vec2(0.81689, 0.51172), vec2(0.80713, 0.48584));
const vec2 FINGER_T[8] = vec2[8](vec2(0.21826, 0.57666), vec2(0.14990, 0.54443), vec2(0.15234, 0.51514), vec2(0.16846, 0.48730), vec2(0.78906, 0.57666), vec2(0.85742, 0.54443), vec2(0.85498, 0.51514), vec2(0.83887, 0.48730));

// face features (uv, y up), measured from tpose.png
const vec2 BROW_L   = vec2(0.4194, 0.8291);
const vec2 BROW_R   = vec2(0.5898, 0.8291);
const vec2 MOUTH_L  = vec2(0.4502, 0.6479);
const vec2 MOUTH_R  = vec2(0.5566, 0.6479);
const vec2 MOUTH_C  = vec2(0.5044, 0.6479);

// isnan() can be optimised away by the driver: test the exponent bits instead
float finite1(float x) { return ((floatBitsToUint(x) >> 23) & 255u) == 255u ? 0.0 : x; }
vec4 finite(vec4 v) { return vec4(finite1(v.x), finite1(v.y), finite1(v.z), finite1(v.w)); }
out Vertex {
	vec2 texCoord;
	float shade;
} oVert;

vec2 rotAbout(vec2 p, vec2 piv, float a)
{
	float c = cos(a), s = sin(a);
	vec2 d = p - piv;
	return piv + vec2(c * d.x - s * d.y, s * d.x + c * d.y);
}

float blob(vec2 p, vec2 c, vec2 sigma)
{
	vec2 d = (p - c) / sigma;
	return exp(-0.5 * dot(d, d));
}

// Local face warps in rest-pose uv, applied before the head bone.
vec2 faceOffset(vec2 p)
{
	vec2 o = vec2(0.0);
	// brows (and the forehead skin around them) slide up / down
	o.y += uFace.x * uFaceAmount.x * blob(p, BROW_L, vec2(0.055, 0.04));
	o.y += uFace.y * uFaceAmount.x * blob(p, BROW_R, vec2(0.055, 0.04));
	// smile: mouth corners lift and widen
	float cl = blob(p, MOUTH_L, vec2(0.028, 0.022));
	float cr = blob(p, MOUTH_R, vec2(0.028, 0.022));
	o += uFace.z * uFaceAmount.y * (cl * vec2(-0.4, 1.0) + cr * vec2(0.4, 1.0));
	// jaw: lower face below the mouth line drops
	float below = smoothstep(MOUTH_C.y + 0.01, MOUTH_C.y - 0.02, p.y);
	// only the head bone uses this offset, so the neck/torso below never moves
	float jawMask = below * exp(-0.5 * pow((p.x - MOUTH_C.x) / 0.11, 2.0));
	o.y -= uFace.w * uFaceAmount.z * jawMask;
	return o;
}

// Head turn (yaw) in rest-pose uv, applied before the head bone.
// The head is treated as an ellipsoid. Each row's content slides sideways as if it sat on a
// sphere: the middle (nose, eyes) moves most, the outline stays put, the side turned away
// is compressed and the side turned toward the camera is stretched. Without back-of-head
// art this is the classic 2.5D turn: no holes, and no folds as long as |s| < 0.66.
// skull (without the ears), measured from character_rgba.png; the lower half is taller so
// the jaw line is inside it
const vec2 HEAD_C = vec2(0.5034, 0.76);
const vec3 HEAD_R = vec3(0.166, 0.18, 0.2);   // half-width, half-height above / below the centre

float yawS() { return clamp(uHead.y * sin(finite1(uHead.x)), -0.62, 0.62); }

float rowHalfWidth(float y)
{
	float ny = (y - HEAD_C.y) / (y > HEAD_C.y ? HEAD_R.y : HEAD_R.z);
	return sqrt(max(1.0 - ny * ny, 0.0)) * HEAD_R.x;
}

// A face is not a ball: the chin sticks out as far as the brow, so the lower face has to
// travel as far as the middle. Rows below the centre get (Chin Follow x) the missing part
// of that travel as a rigid sideways shift, outline included. Below the chin it carries on
// into the neck and eases out down to Neck Twist Base, so the neck twists gently instead
// of shearing in a narrow band.
float chinShift(float y)
{
	if (y >= HEAD_C.y)
		return 0.0;
	float w = rowHalfWidth(y);
	return yawS() * (HEAD_R.x - w) * uHead.z * smoothstep(uHead.w, 0.605, y);
}

vec2 yawOffset(vec2 p, out float shade)
{
	shade = 1.0;
	float s = yawS();
	float rig = chinShift(p.y);
	float w = rowHalfWidth(p.y);
	if (w <= 1e-4 || s == 0.0)
		return vec2(rig, 0.0);
	float t = (p.x - HEAD_C.x) / w;
	if (abs(t) >= 1.0) {
		// beyond the skull outline (ears, cheek overhang): on the side turned away this is
		// foreshortened against the head. The squeeze starts at zero at the outline and
		// builds up outward, so there is no crease where the cheek meets the ear.
		if (t * s <= 0.0)
			return vec2(rig, 0.0);
		float rows = smoothstep(0.59, 0.63, p.y);
		float d = abs(p.x - HEAD_C.x) - w;           // distance past the outline
		const float D0 = 0.012;
		float c = min(1.6 * abs(s), 0.8) * rows;
		float squeeze = c * (d - D0 * (1.0 - exp(-d / D0)));
		shade = 1.0 - 0.3 * abs(s) * rows * (1.0 - exp(-d / D0));
		return vec2(rig - sign(t) * squeeze, 0.0);
	}
	// Profile (1 - t^2)^1.5: the face moves most in the middle, and the slope is zero at
	// the outline, so the far cheek is not crushed into a hard edge. No fold while |s| < 0.66.
	float g = 1.0 - t * t;
	float prof = g * sqrt(g);
	// the side turned toward the camera gets a touch lighter, the squeezed side darker
	shade = 1.0 - 0.25 * s * t * g;
	return vec2(rig + s * w * prof, 0.0);
}
// Head nod (pitch) in rest-pose uv: the same sphere idea as the turn, on columns instead of
// rows. Looking down slides the face down the skull (more forehead, the chin tucks in),
// looking up slides it up. The outline stays put; the side the face moves toward is
// compressed, the other side stretched.
vec2 nodOffset(vec2 p, out float shade)
{
	shade = 1.0;
	float s = -clamp(uNod.y * sin(finite1(uNod.x)), -0.62, 0.62);   // + = face moves up
	float nx = (p.x - HEAD_C.x) / HEAD_R.x;
	float c2 = 1.0 - nx * nx;
	if (c2 <= 0.0 || s == 0.0)
		return vec2(0.0);
	float rx = sqrt(c2);
	float dy = p.y - HEAD_C.y;
	float h = rx * (dy > 0.0 ? HEAD_R.y : HEAD_R.z);   // this column's half-height on that side
	float t = dy / h;
	if (abs(t) >= 1.0)
		return vec2(0.0);
	float g = 1.0 - t * t;
	shade = 1.0 - 0.2 * s * t * g;
	// move by the half-height of the side the face moves toward, so the outline holds
	float hm = rx * (s > 0.0 ? HEAD_R.y : HEAD_R.z);
	return vec2(0.0, s * hm * g * sqrt(g));
}

// Finger curl in rest-pose uv, applied before the hand bone.
// Each finger is three phalanges (the thumb two). Curling bends every joint toward the
// camera; seen from the front, each segment is foreshortened by cos(its total angle).
// The segment's tilt also shades it and lifts it toward the camera so curled parts
// draw over the palm.
const vec3 FINGER_SEG  = vec3(0.45, 0.75, 1.0);   // end of each phalanx, fraction of knuckle->tip
// Total bend is kept under 90 degrees: past that a segment would flip over and show a hard
// crease, so a full curl ends as a strongly foreshortened, darkened stub.
const vec3 FINGER_BEND = vec3(0.55, 0.6, 0.35);   // radians per joint at full curl (MCP, PIP, DIP)
const vec3 THUMB_SEG   = vec3(0.5, 1.0, 1.0);
const vec3 THUMB_BEND  = vec3(0.45, 0.75, 0.0);
const float THUMB_SWING = 0.35;                   // radians the thumb tip swings toward the fingers

vec2 fingerOffset(vec2 p, vec4 wd, out float shade, out float lift)
{
	shade = 1.0;
	lift = 0.0;
	int id = int(wd.r * 255.0 / 28.0 + 0.5) - 1;
	if (id < 0 || id > 7 || wd.g <= 0.0)
		return p;
	vec4 curls = id < 4 ? uFingersL : uFingersR;
	int k = id < 4 ? id : id - 4;
	float c = clamp(curls[k], 0.0, 1.0) * wd.g * uFingerGeo.x * (1.0 - clamp(id < 4 ? uSide.x : uSide.y, 0.0, 1.0));   // scaled down when the fist art takes over
	vec2 K = FINGER_K[id];
	vec2 d = FINGER_T[id] - K;
	float L = length(d);
	vec2 u = d / L;
	vec2 n = vec2(-u.y, u.x);
	float a = dot(p - K, u) / L;          // 0 at the knuckle, 1 at the tip
	float v = dot(p - K, n);
	if (a <= 0.0 || c <= 0.0)
		return p;

	bool thumb = (k == 0);
	vec3 seg = thumb ? THUMB_SEG : FINGER_SEG;
	vec3 bend = thumb ? THUMB_BEND : FINGER_BEND;
	float x = 0.0, z = 0.0, phi = 0.0, phiHere = 0.0, start = 0.0;
	for (int i = 0; i < 3; i++) {
		float end = (i == 2) ? 1e3 : seg[i];      // last segment runs past the tip
		phi += bend[i] * c;
		float len = clamp(a, start, end) - start;
		x += cos(phi) * len;
		z += sin(phi) * len;
		if (a >= start) phiHere = phi;
		start = end;
	}
	// tilted / folded parts get darker; a crease darkens each joint a little more
	shade = mix(1.0, 0.6, smoothstep(0.15, 1.5, phiHere));
	lift = z * L;
	vec2 q = K + u * (x * L) + n * v;
	if (thumb) {
		float side = id < 4 ? 1.0 : -1.0;
		q = rotAbout(q, K, side * THUMB_SWING * c * smoothstep(0.0, 0.5, a));
	}
	return q;
}

void main()
{
	vec2 st = uv[0].st;
	// a NaN from tracking must not blank the whole puppet
	vec4 angA = finite(uAnglesA), angB = finite(uAnglesB), angC = finite(uAnglesC), angD = finite(uAnglesD), angE = finite(uAnglesE), body = finite(uBody);
	vec4 wa = textureLod(sWeightsA, st, 0.0);
	vec4 wb = textureLod(sWeightsB, st, 0.0);
	vec4 wc = textureLod(sWeightsC, st, 0.0);
	vec4 we = textureLod(sWeightsE, st, 0.0);
	vec4 wf = textureLod(sWeightsF, st, 0.0);
	vec4 wd = texelFetch(sWeightsD, ivec2(st * vec2(textureSize(sWeightsD, 0))), 0);
	float fShade, fLift;
	vec2 stHand = fingerOffset(st, wd, fShade, fLift);

	float yShade;
	float nShade;
	vec2 pHead = rotAbout(st + faceOffset(st) + yawOffset(st, yShade) + nodOffset(st, nShade), NECK, angA.x);
	// the neck (torso-weighted below the chin) twists with it; the collar beside it doesn't
	float neckCol = 1.0 - smoothstep(0.045, 0.07, abs(st.x - HEAD_C.x));
	vec2 pBody = st + vec2(chinShift(st.y) * neckCol, 0.0);
	vec2 pLU   = rotAbout(st, SH_L, angA.y);
	vec2 pLF   = rotAbout(rotAbout(st, EL_L, angA.z), SH_L, angA.y);
	vec2 pRU   = rotAbout(st, SH_R, angA.w);
	vec2 pRF   = rotAbout(rotAbout(st, EL_R, angB.x), SH_R, angA.w);
	vec2 pLH   = rotAbout(rotAbout(rotAbout(stHand, WR_L, angC.x), EL_L, angA.z), SH_L, angA.y);
	vec2 pRH   = rotAbout(rotAbout(rotAbout(stHand, WR_R, angC.y), EL_R, angB.x), SH_R, angA.w);

	// legs: thigh about the hip, shin (with the foot) about the knee, then the thigh
	// ... the feet about the ankles, and the whole leg chain about the middle of the hips (tilt)
	vec2 pLT = rotAbout(rotAbout(st, HIP_L, angD.x), HIP_C, angE.z);
	vec2 pLS = rotAbout(rotAbout(rotAbout(st, KNEE_L, angD.y), HIP_L, angD.x), HIP_C, angE.z);
	vec2 pLFt = rotAbout(rotAbout(rotAbout(rotAbout(st, ANKLE_L, angE.x), KNEE_L, angD.y), HIP_L, angD.x), HIP_C, angE.z);
	vec2 pRT = rotAbout(rotAbout(st, HIP_R, angD.z), HIP_C, angE.z);
	vec2 pRS = rotAbout(rotAbout(rotAbout(st, KNEE_R, angD.w), HIP_R, angD.z), HIP_C, angE.z);
	vec2 pRFt = rotAbout(rotAbout(rotAbout(rotAbout(st, ANKLE_R, angE.y), KNEE_R, angD.w), HIP_R, angD.z), HIP_C, angE.z);

	float wsum = wa.r + wa.g + wa.b + wb.r + wb.g + wb.b + wc.r + wc.g + wc.b + we.r + we.g + we.b + wf.r + wf.g;
	vec2 q = (pHead * wa.r + pLU * wa.g + pLF * wa.b + pRU * wb.r + pRF * wb.g + pBody * wb.b
	          + pLH * wc.r + pRH * wc.g + pLT * we.r + pLS * we.g + pRT * we.b + pRS * wc.b
	          + pLFt * wf.r + pRFt * wf.g)
	         / max(wsum, 1e-4);

	// depth: a forearm + hand reaching toward the camera grows a little, about its elbow
	float inv = 1.0 / max(wsum, 1e-4);
	vec2 elL = rotAbout(EL_L, SH_L, angA.y), elR = rotAbout(EL_R, SH_R, angA.w);
	float zL = 1.0 + body.w * clamp(body.y, 0.0, 1.0);
	float zR = 1.0 + body.w * clamp(body.z, 0.0, 1.0);
	q = mix(q, elL + (q - elL) * zL, (wa.b + wc.r) * inv);
	q = mix(q, elR + (q - elR) * zR, (wb.g + wc.g) * inv);

	// crouch / jump: everything moves by rise; when crouching the feet stay planted and
	// the legs squash between the hips and the ankles
	float plant = body.x < 0.0 ? smoothstep(ANKLE_L.y - 0.01, HIP_C.y, st.y) : 1.0;
	q.y += body.x * plant;

	// whole-body transform (torso lean + offset)
	q = rotAbout(q, PELVIS, angB.y) + angB.zw;

	// forearms in front of upper arms, arms in front of body and head
	float depth = wa.r * 0.01 + (wa.g + wb.r) * uArmDepth + (wa.b + wb.g + wc.r + wc.g) * uArmDepth * 1.5
	              + (wc.r + wc.g) * fLift * 2.0
	              + (we.r + we.b) * 0.003 + (we.g + wc.b) * 0.006 + (wf.r + wf.g) * 0.008   // feet over shins over thighs over the body
	              + ((wa.b + wc.r) * body.y + (wb.g + wc.g) * body.z) * uArmDepth;      // reaching arms come forward
	vec3 pos = vec3((q - 0.5) * 2.0, depth);

	vec4 worldSpacePos = TDDeform(pos);
	gl_Position = TDWorldToProj(worldSpacePos);
	oVert.texCoord = st;
	oVert.shade = mix(1.0, fShade, wc.r + wc.g) * mix(1.0, yShade * nShade, wa.r);
}
