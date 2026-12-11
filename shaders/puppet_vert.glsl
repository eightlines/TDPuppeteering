// 2D linear-blend skinning of the T-pose character.
// Mesh = grid whose uv covers the image. Every vertex is placed from its uv,
// blended over 8 bones using the weight maps made by scripts/prepare_character.py.
// Pivots are uv (0..1, y up) and must match assets/rig.json.

uniform sampler2D sWeightsA;   // R head, G armL upper, B armL fore
uniform sampler2D sWeightsB;   // R armR upper, G armR fore, B torso
uniform sampler2D sWeightsC;   // R handL, G handR

uniform vec4 uAnglesA;         // head, armL_upper, armL_fore, armR_upper (radians, CCW)
uniform vec4 uAnglesB;         // armR_fore, torso, offset x, offset y (uv units)
uniform vec4 uAnglesC;         // handL, handR (radians, local to the forearm)
uniform vec4 uFace;            // brow L, brow R, smile, jaw open (from face blendshapes)
uniform vec4 uFaceAmount;      // brow lift, smile lift, jaw drop (uv units), unused
uniform float uArmDepth;       // how far arms sit in front of the body

const vec2 NECK   = vec2(0.50390625, 0.55810547);
const vec2 SH_L   = vec2(0.40771484, 0.51171875);
const vec2 EL_L   = vec2(0.32617188, 0.49218750);
const vec2 SH_R   = vec2(0.59960938, 0.51171875);
const vec2 EL_R   = vec2(0.68115234, 0.49218750);
const vec2 WR_L   = vec2(0.25244141, 0.50048828);
const vec2 WR_R   = vec2(0.75488281, 0.50048828);
const vec2 PELVIS = vec2(0.50390625, 0.31640625);

// face features (uv, y up), measured from tpose.png
const vec2 BROW_L   = vec2(0.4194, 0.8291);
const vec2 BROW_R   = vec2(0.5898, 0.8291);
const vec2 MOUTH_L  = vec2(0.4502, 0.6479);
const vec2 MOUTH_R  = vec2(0.5566, 0.6479);
const vec2 MOUTH_C  = vec2(0.5044, 0.6479);

out Vertex {
	vec2 texCoord;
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

void main()
{
	vec2 st = uv[0].st;
	vec4 wa = textureLod(sWeightsA, st, 0.0);
	vec4 wb = textureLod(sWeightsB, st, 0.0);
	vec4 wc = textureLod(sWeightsC, st, 0.0);

	vec2 pHead = rotAbout(st + faceOffset(st), NECK, uAnglesA.x);
	vec2 pLU   = rotAbout(st, SH_L, uAnglesA.y);
	vec2 pLF   = rotAbout(rotAbout(st, EL_L, uAnglesA.z), SH_L, uAnglesA.y);
	vec2 pRU   = rotAbout(st, SH_R, uAnglesA.w);
	vec2 pRF   = rotAbout(rotAbout(st, EL_R, uAnglesB.x), SH_R, uAnglesA.w);
	vec2 pLH   = rotAbout(rotAbout(rotAbout(st, WR_L, uAnglesC.x), EL_L, uAnglesA.z), SH_L, uAnglesA.y);
	vec2 pRH   = rotAbout(rotAbout(rotAbout(st, WR_R, uAnglesC.y), EL_R, uAnglesB.x), SH_R, uAnglesA.w);

	float wsum = wa.r + wa.g + wa.b + wb.r + wb.g + wb.b + wc.r + wc.g;
	vec2 q = (pHead * wa.r + pLU * wa.g + pLF * wa.b + pRU * wb.r + pRF * wb.g + st * wb.b
	          + pLH * wc.r + pRH * wc.g)
	         / max(wsum, 1e-4);

	// whole-body transform (torso lean + offset)
	q = rotAbout(q, PELVIS, uAnglesB.y) + uAnglesB.zw;

	// forearms in front of upper arms, arms in front of body and head
	float depth = wa.r * 0.01 + (wa.g + wb.r) * uArmDepth + (wa.b + wb.g + wc.r + wc.g) * uArmDepth * 1.5;
	vec3 pos = vec3((q - 0.5) * 2.0, depth);

	vec4 worldSpacePos = TDDeform(pos);
	gl_Position = TDWorldToProj(worldSpacePos);
	oVert.texCoord = st;
}
