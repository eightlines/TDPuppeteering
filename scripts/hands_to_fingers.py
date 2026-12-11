"""Script CHOP callbacks: MediaPipe hand landmarks -> puppet finger curls (0 open .. 1 fist).

Reads the DAT in the parent COMP's `Handsdat` parameter (MediaPipe `hands` out DAT;
needs hand / gesture detection on). The character has a thumb + 3 fingers:
  thumb <- thumb, finger1 <- index, finger2 <- middle, finger3 <- mean(ring, pinky)

Each tracked hand is given to the character hand on the same side of the camera
image (Flip X swaps), like the arms. With one hand in view, its side is decided
against the middle of your shoulders from the pose DAT.

Output channels: L_thumb, L_f1, L_f2, L_f3, R_thumb, R_f1, R_f2, R_f3, L_side, R_side,
L_tracked, R_tracked

*_side is 0 when the palm (or back of the hand) faces the camera and 1 when the hand is
edge-on, like palms down in the T-pose. A hand that isn't detected goes to 1, so the
character shows its palms-down art by default.
"""
import json
import math

CHANS = ['L_thumb', 'L_f1', 'L_f2', 'L_f3', 'R_thumb', 'R_f1', 'R_f2', 'R_f3', 'L_side', 'R_side', 'L_tracked', 'R_tracked']
WRIST = 0
CHAINS = {
	'thumb': (1, 2, 3, 4),
	'index': (5, 6, 7, 8),
	'middle': (9, 10, 11, 12),
	'ring': (13, 14, 15, 16),
	'pinky': (17, 18, 19, 20),
}


def _sub(a, b):
	return (a['x'] - b['x'], a['y'] - b['y'], a.get('z', 0.0) - b.get('z', 0.0))


def _angle(u, v):
	nu = math.sqrt(sum(c * c for c in u)) or 1e-6
	nv = math.sqrt(sum(c * c for c in v)) or 1e-6
	d = sum(a * b for a, b in zip(u, v)) / (nu * nv)
	return math.acos(max(-1.0, min(1.0, d)))


def _bend(pts, chain, include_root):
	"""Sum of joint bend angles along a finger (radians)."""
	idx = ([WRIST] if include_root else []) + list(chain)
	segs = [_sub(pts[idx[i + 1]], pts[idx[i]]) for i in range(len(idx) - 1)]
	return sum(_angle(segs[i], segs[i + 1]) for i in range(len(segs) - 1))


def _curls(pts, comp):
	lo, hi = comp.par.Fingeropen.eval(), comp.par.Fingerfist.eval()

	def norm(b, scale=1.0):
		t = (b - lo * scale) / max((hi - lo) * scale, 1e-3)
		return max(0.0, min(1.0, t))

	c = {name: norm(_bend(pts, ch, True)) for name, ch in CHAINS.items() if name != 'thumb'}
	c['thumb'] = norm(_bend(pts, CHAINS['thumb'], False), 0.5)
	return [c['thumb'], c['index'], c['middle'], 0.5 * (c['ring'] + c['pinky'])]


def _side(pts, comp):
	"""0 = palm faces the camera, 1 = edge-on (palm normal across the image plane)."""
	a = _sub(pts[5], pts[WRIST])    # index knuckle
	b = _sub(pts[17], pts[WRIST])   # pinky knuckle
	n = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
	ln = math.sqrt(sum(c * c for c in n)) or 1e-6
	facing = abs(n[2]) / ln         # 1 = palm normal toward / away from the camera
	lo, hi = comp.par.Sideedge.eval(), comp.par.Sidefront.eval()
	t = max(0.0, min(1.0, (facing - lo) / max(hi - lo, 1e-3)))
	return 1.0 - t * t * (3 - 2 * t)


def onSetupParameters(scriptOp):
	return


def onPulse(par):
	return


def onCook(scriptOp):
	comp = scriptOp.parent()
	prev = {c: 0.0 for c in CHANS}
	prev['L_side'] = prev['R_side'] = 1.0
	prev.update(scriptOp.storage.get('prev', {}))
	out = dict(prev)
	out['L_tracked'] = out['R_tracked'] = 0.0

	hands = []
	dat = comp.par.Handsdat.eval()
	if dat is not None and dat.text and comp.par.Handsactive.eval():
		try:
			r = json.loads(dat.text).get('gestureResults', {})
			img = r.get('landmarks') or []
			world = r.get('worldLandmarks') or img
			for i, pts in enumerate(img):
				if len(pts) == 21:
					hands.append((pts, world[i] if i < len(world) and len(world[i]) == 21 else pts))
		except Exception:
			hands = []

	flip = -1.0 if comp.par.Flipx.eval() else 1.0

	def screen_x(pts):
		return (pts[WRIST]['x'] - 0.5) * flip

	sides = {}
	if len(hands) >= 2:
		hs = sorted(hands[:2], key=lambda h: screen_x(h[0]))
		sides = {'L': hs[0], 'R': hs[1]}
	elif len(hands) == 1:
		mid = 0.0
		pdat = comp.par.Posedat.eval()
		try:
			lm = json.loads(pdat.text)['poseResults']['landmarks'][0]
			mid = ((lm[11]['x'] + lm[12]['x']) * 0.5 - 0.5) * flip
		except Exception:
			pass
		sides = {'L' if screen_x(hands[0][0]) < mid else 'R': hands[0]}

	for side in ('L', 'R'):
		keys = [side + '_thumb', side + '_f1', side + '_f2', side + '_f3']
		if side in sides:
			out[side + '_tracked'] = 1.0
			for k, v in zip(keys, _curls(sides[side][1], comp)):
				out[k] = v * comp.par.Fingergain.eval()
			out[side + '_side'] = _side(sides[side][1], comp)
		else:
			for k in keys:   # hand lost: relax open
				out[k] = prev[k] * 0.9
			out[side + '_side'] = 1.0   # and show it palms down (the lag CHOP eases it)

	# a NaN landmark (it happens) would stick in the lag CHOP forever and blank the render
	for c in out:
		if not math.isfinite(out[c]):
			out[c] = prev[c] if math.isfinite(prev[c]) else 0.0
		elif abs(out[c]) < 1e-6:
			# values easing toward 0 would turn into float32 denormals, which make the
			# lag CHOP output NaN
			out[c] = 0.0
	scriptOp.storage['prev'] = out
	scriptOp.clear()
	scriptOp.numSamples = 1
	for c in CHANS:
		scriptOp.appendChan(c)[0] = out[c]
	return
