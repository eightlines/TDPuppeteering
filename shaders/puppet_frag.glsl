uniform sampler2D sColor;      // character_rgba

in Vertex {
	vec2 texCoord;
} iVert;

layout(location = 0) out vec4 fragColor[TD_NUM_COLOR_BUFFERS];

void main()
{
	TDCheckDiscard();
	vec4 c = texture(sColor, iVert.texCoord);
	if (c.a < 0.02)
		discard;
	c.rgb /= c.a;   // TD loads PNGs premultiplied
	fragColor[0] = TDOutputSwizzle(c);
}
