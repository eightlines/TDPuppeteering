uniform sampler2D sColor;      // character_rgba
uniform sampler2D sMouthOpen;  // mouth_open.png: aligned open-mouth art, alpha = blend mask
uniform vec4 uMouth;           // x = mouth open 0..1, y/z = blend start/end
uniform sampler2D sFist;       // hands_fist.png: aligned closed-hand art
uniform sampler2D sHandW;      // weights_c.png: R screen-left hand, G screen-right hand
uniform sampler2D sFingerId;   // weights_d.png: R finger id * 28/255
uniform vec4 uFingersL;        // curls: thumb, f1, f2, f3 (screen-left hand)
uniform vec4 uFingersR;
uniform vec4 uFist;            // x/y = crossfade start/end on curl
uniform vec4 uBlink;           // x = screen-left eye, y = screen-right eye (0 open .. 1 closed)

in Vertex {
	vec2 texCoord;
	float shade;
} iVert;

layout(location = 0) out vec4 fragColor[TD_NUM_COLOR_BUFFERS];

// eye openings in rest uv (y up), measured from tpose.png
const vec2 EYE_L = vec2(0.4307, 0.7407);
const vec2 EYE_R = vec2(0.5796, 0.7397);
const vec2 EYE_RADIUS = vec2(0.0366, 0.0298) * 1.12;   // a little past the outline
const vec3 LASH = vec3(0.16, 0.10, 0.08);

vec3 unpremul(vec4 c) { return c.rgb / max(c.a, 1e-4); }

// Procedural eyelid: skin sampled from just above the eye slides down over it.
vec3 eyelid(vec3 base, vec2 uv, vec2 c, float blink)
{
	if (blink < 0.02)
		return base;
	vec2 d = (uv - c) / EYE_RADIUS;
	float inside = 1.0 - smoothstep(0.92, 1.0, length(d));
	if (inside <= 0.0)
		return base;

	// upper lid edge: top of the eye -> a little below centre when closed, curved so
	// the middle leads (like a real lid). The lower lid rises to meet it at the end.
	float edge = mix(1.0, -0.45, blink) - 0.25 * blink * (1.0 - d.x * d.x);
	float lowerEdge = mix(-1.2, edge, smoothstep(0.55, 1.0, blink));
	float upper = smoothstep(edge - 0.04, edge + 0.04, d.y);
	float lower = 1.0 - smoothstep(lowerEdge - 0.04, lowerEdge + 0.04, d.y);
	float lid = max(upper, lower);
	if (lid <= 0.0)
		return base;

	// skin from just above (upper lid) / below (lower lid) the eye at the same x
	vec3 skinUp = unpremul(textureLod(sColor, vec2(uv.x, c.y + EYE_RADIUS.y * 1.45), 0.0));
	vec3 skinDn = unpremul(textureLod(sColor, vec2(uv.x, c.y - EYE_RADIUS.y * 1.35), 0.0));
	vec3 skin = upper >= lower ? skinUp : skinDn;
	float shade = mix(0.82, 1.0, smoothstep(0.0, 0.6, abs(d.y - edge)));
	vec3 col = skin * shade;

	// lash line along the upper lid edge
	float lash = 1.0 - smoothstep(0.0, 0.09, abs(d.y - edge));
	col = mix(col, LASH, lash * 0.85 * smoothstep(0.1, 0.4, blink));
	return mix(base, col, lid * inside);
}

// How far this hand pixel has crossfaded into the fist art: each finger's own area by its
// curl, the palm (and anything else in the hand) by the hand's average curl.
float bandCurl(vec2 uv, vec4 curls)
{
	ivec2 px = ivec2(uv * vec2(textureSize(sFingerId, 0)));
	int id = int(texelFetch(sFingerId, px, 0).r * 255.0 / 28.0 + 0.5) - 1;
	if (id >= 0 && id <= 7)
		return curls[id < 4 ? id : id - 4];
	return dot(curls, vec4(0.25));
}

float fistAmount(vec2 uv)
{
	vec2 hw = texture(sHandW, uv).rg;
	if (hw.r + hw.g < 0.01)
		return 0.0;
	bool left = hw.r >= hw.g;
	vec4 curls = clamp(left ? uFingersL : uFingersR, 0.0, 1.0);
	// average over a small disc so the seams between finger bands are soft
	const float R = 0.009;
	float curl = bandCurl(uv, curls) * 2.0;
	for (int i = 0; i < 8; i++) {
		float a = float(i) * 0.785398;
		curl += bandCurl(uv + R * vec2(cos(a), sin(a)), curls);
	}
	curl /= 10.0;
	return (hw.r + hw.g) * smoothstep(uFist.x, uFist.y, curl);
}

void main()
{
	TDCheckDiscard();
	vec4 c = texture(sColor, iVert.texCoord);         // premultiplied
	float fist = fistAmount(iVert.texCoord);
	if (fist > 0.0) {
		// fist art goes OVER the open hand; open-hand bits outside the fist silhouette
		// (finger tips the geometric curl hasn't tucked away) fade out only late
		vec4 fc = texture(sFist, iVert.texCoord);
		c = fc * fist + c * (1.0 - fc.a * fist);
		c *= 1.0 - smoothstep(0.3, 0.7, fist) * (1.0 - fc.a);
	}
	if (c.a < 0.02)
		discard;
	c.rgb /= c.a;   // TD loads PNGs premultiplied
	// open mouth art fades in with the jaw
	float open = smoothstep(uMouth.y, uMouth.z, uMouth.x);
	if (open > 0.0) {
		vec4 mo = texture(sMouthOpen, iVert.texCoord);
		c.rgb = mix(c.rgb, unpremul(mo), mo.a * open);
	}
	c.rgb = eyelid(c.rgb, iVert.texCoord, EYE_L, uBlink.x);
	c.rgb = eyelid(c.rgb, iVert.texCoord, EYE_R, uBlink.y);
	c.rgb *= mix(iVert.shade, 1.0, fist);   // finger curl shading (the fist art has its own)
	fragColor[0] = TDOutputSwizzle(c);
}
