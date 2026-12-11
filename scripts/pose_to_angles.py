"""Script CHOP callbacks: MediaPipe pose JSON -> puppet bone angles (radians).

Reads the DAT in the parent COMP's `Posedat` parameter (MediaPipe `pose` out DAT)
and the rig rest pose from assets/rig.json.

Arms are mapped by SCREEN SIDE: whichever tracked arm is on the left of the camera
image drives the character's screen-left arm. Toggle the parent's `Flipx` if the
camera image is mirrored relative to what you want.

Output channels:
  head, armL_upper, armL_fore, armR_upper, armR_fore, torso, tracked
Rotations are deltas from the character's rest pose, CCW positive, y up.
"""
import json
import math
import os

# MediaPipe pose landmark ids
NOSE, EYE_L, EYE_R, SH_L, SH_R, EL_L, EL_R, WR_L, WR_R = 0, 2, 5, 11, 12, 13, 14, 15, 16
CHANS = ['head', 'armL_upper', 'armL_fore', 'armR_upper', 'armR_fore', 'torso', 'tracked']


def wrap(a):
	return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v, lo, hi):
	return max(lo, min(hi, v))


def _rest(scriptOp):
	rest = scriptOp.storage.get('rest')
	if rest:
		return rest
	path = os.path.join(project.folder, 'assets', 'rig.json')
	with open(path) as f:
		px = json.load(f)['pivots_px']

	def ang(a, b):  # image px (y down) -> angle with y up
		return math.atan2(-(px[b][1] - px[a][1]), px[b][0] - px[a][0])

	rest = {
		'L_up': ang('shoulder_L', 'elbow_L'), 'L_fo': ang('elbow_L', 'wrist_L'),
		'R_up': ang('shoulder_R', 'elbow_R'), 'R_fo': ang('elbow_R', 'wrist_R'),
	}
	scriptOp.storage['rest'] = rest
	return rest


def onSetupParameters(scriptOp):
	return


def onPulse(par):
	return


def onCook(scriptOp):
	comp = scriptOp.parent()
	prev = scriptOp.storage.get('prev', {c: 0.0 for c in CHANS})
	out = dict(prev)
	out['tracked'] = 0.0

	dat = comp.par.Posedat.eval()
	lm = None
	aspect = 16.0 / 9.0
	if dat is not None and dat.text:
		try:
			d = json.loads(dat.text)
			lms = d.get('poseResults', {}).get('landmarks') or []
			lm = lms[0] if lms else None
			res = d.get('resolution') or {}
			if res.get('width') and res.get('height'):
				aspect = float(res['width']) / float(res['height'])
		except Exception:
			lm = None

	if lm:
		flip = -1.0 if comp.par.Flipx.eval() else 1.0
		minvis = comp.par.Minvisibility.eval()

		def P(i):
			return ((lm[i]['x'] - 0.5) * aspect * flip, -(lm[i]['y'] - 0.5))

		def vis(i):
			return lm[i].get('visibility', 1.0)

		def ang(a, b):
			pa, pb = P(a), P(b)
			return math.atan2(pb[1] - pa[1], pb[0] - pa[0])

		rest = _rest(scriptOp)
		# screen sides
		if P(SH_L)[0] < P(SH_R)[0]:
			left, right = (SH_L, EL_L, WR_L), (SH_R, EL_R, WR_R)
		else:
			left, right = (SH_R, EL_R, WR_R), (SH_L, EL_L, WR_L)

		torso = 0.0
		if vis(SH_L) > minvis and vis(SH_R) > minvis:
			out['tracked'] = 1.0
			sl, sr = left[0], right[0]
			torso = clamp(ang(sl, sr) * comp.par.Torsogain.eval(), -0.5, 0.5)
			out['torso'] = torso

			# head roll from the eye line, relative to the torso
			el, er = (EYE_L, EYE_R) if P(EYE_L)[0] < P(EYE_R)[0] else (EYE_R, EYE_L)
			if vis(el) > minvis and vis(er) > minvis:
				out['head'] = clamp(wrap(ang(el, er) - torso) * comp.par.Headgain.eval(), -0.8, 0.8)

			for side, (s, e, w) in (('L', left), ('R', right)):
				up_key, fo_key = 'arm%s_upper' % side, 'arm%s_fore' % side
				if vis(e) > minvis:
					d_up = wrap(ang(s, e) - rest[side + '_up'] - torso)
					out[up_key] = d_up
					if vis(w) > minvis:
						out[fo_key] = wrap(ang(e, w) - rest[side + '_fo'] - torso - d_up)
				elif comp.par.Relaxarms.eval():
					# arm out of frame: ease toward hanging down
					down = wrap(-math.pi / 2 - rest[side + '_up'] - torso)
					out[up_key] = prev[up_key] + wrap(down - prev[up_key]) * 0.05
					out[fo_key] = prev[fo_key] * 0.95

	scriptOp.storage['prev'] = out
	scriptOp.clear()
	scriptOp.numSamples = 1
	for c in CHANS:
		scriptOp.appendChan(c)[0] = out[c]
	return
