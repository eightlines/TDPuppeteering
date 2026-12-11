"""Script CHOP callbacks: MediaPipe pose JSON -> puppet bone angles (radians).

Reads the DAT in the parent COMP's `Posedat` parameter (MediaPipe `pose` out DAT)
and the rig rest pose from assets/rig.json.

Arms are mapped by SCREEN SIDE: whichever tracked arm is on the left of the camera
image drives the character's screen-left arm. Toggle the parent's `Flipx` if the
camera image is mirrored relative to what you want.

Output channels:
  head, armL_upper, armL_fore, armR_upper, armR_fore, torso, handL, handR,
  legL_upper, legL_lower, legR_upper, legR_lower, tracked
Legs (thigh from hip->knee, shin from knee->ankle, the foot follows the shin) ease
back to the rest pose when the webcam can't see them.
Rotations are deltas from the character's rest pose, CCW positive, y up.
"""
import json
import math
import os

# MediaPipe pose landmark ids
NOSE, EYE_L, EYE_R, SH_L, SH_R, EL_L, EL_R, WR_L, WR_R = 0, 2, 5, 11, 12, 13, 14, 15, 16
PK_L, PK_R, IX_L, IX_R = 17, 18, 19, 20  # pinky / index knuckles
HIP_L, HIP_R, KN_L, KN_R, AN_L, AN_R = 23, 24, 25, 26, 27, 28
LEG_LIMIT = 1.4   # max thigh / shin rotation from rest (radians)
HAND_LIMIT = 1.3  # max wrist bend (radians)
CHANS = ['head', 'armL_upper', 'armL_fore', 'armR_upper', 'armR_fore', 'torso', 'handL', 'handR',
         'legL_upper', 'legL_lower', 'legR_upper', 'legR_lower', 'tracked']


def wrap(a):
	return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v, lo, hi):
	return max(lo, min(hi, v))


def _rest(scriptOp):
	rest = scriptOp.storage.get('rest')
	if rest and 'L_thigh' in rest:
		return rest
	path = os.path.join(project.folder, 'assets', 'rig.json')
	with open(path) as f:
		px = json.load(f)['pivots_px']

	def ang(a, b):  # image px (y down) -> angle with y up
		return math.atan2(-(px[b][1] - px[a][1]), px[b][0] - px[a][0])

	rest = {
		'L_up': ang('shoulder_L', 'elbow_L'), 'L_fo': ang('elbow_L', 'wrist_L'),
		'R_up': ang('shoulder_R', 'elbow_R'), 'R_fo': ang('elbow_R', 'wrist_R'),
		'L_hand': ang('wrist_L', 'hand_L'), 'R_hand': ang('wrist_R', 'hand_R'),
		'L_thigh': ang('hip_L', 'knee_L'), 'L_shin': ang('knee_L', 'ankle_L'),
		'R_thigh': ang('hip_R', 'knee_R'), 'R_shin': ang('knee_R', 'ankle_R'),
	}
	scriptOp.storage['rest'] = rest
	return rest


def onSetupParameters(scriptOp):
	return


def onPulse(par):
	return


def onCook(scriptOp):
	comp = scriptOp.parent()
	prev = {c: 0.0 for c in CHANS}
	prev.update(scriptOp.storage.get('prev', {}))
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
			left, right = (SH_L, EL_L, WR_L, PK_L, IX_L), (SH_R, EL_R, WR_R, PK_R, IX_R)
		else:
			left, right = (SH_R, EL_R, WR_R, PK_R, IX_R), (SH_L, EL_L, WR_L, PK_L, IX_L)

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

			for side, (s, e, w, pk, ix) in (('L', left), ('R', right)):
				up_key, fo_key, hand_key = 'arm%s_upper' % side, 'arm%s_fore' % side, 'hand' + side
				if vis(e) > minvis:
					d_up = wrap(ang(s, e) - rest[side + '_up'] - torso)
					out[up_key] = d_up
					if vis(w) > minvis:
						d_fo = wrap(ang(e, w) - rest[side + '_fo'] - torso - d_up)
						out[fo_key] = d_fo
						if vis(pk) > minvis and vis(ix) > minvis:
							# hand direction = wrist -> midpoint of index and pinky knuckles
							pw, pp, pi = P(w), P(pk), P(ix)
							hx, hy = (pp[0] + pi[0]) * 0.5 - pw[0], (pp[1] + pi[1]) * 0.5 - pw[1]
							d_hand = wrap(math.atan2(hy, hx) - rest[side + '_hand'] - torso - d_up - d_fo)
							out[hand_key] = clamp(d_hand * comp.par.Handgain.eval(), -HAND_LIMIT, HAND_LIMIT)
				elif comp.par.Relaxarms.eval():
					# arm out of frame: ease toward hanging down
					down = wrap(-math.pi / 2 - rest[side + '_up'] - torso)
					out[up_key] = prev[up_key] + wrap(down - prev[up_key]) * 0.05
					out[fo_key] = prev[fo_key] * 0.95
					out[hand_key] = prev[hand_key] * 0.95

		# legs, by screen side like the arms; out of frame -> ease back to rest
		if P(HIP_L)[0] < P(HIP_R)[0]:
			legs = (('L', HIP_L, KN_L, AN_L), ('R', HIP_R, KN_R, AN_R))
		else:
			legs = (('L', HIP_R, KN_R, AN_R), ('R', HIP_L, KN_L, AN_L))
		lg = comp.par.Leggain.eval()
		for side, hp, kn, an in legs:
			up_key, lo_key = 'leg%s_upper' % side, 'leg%s_lower' % side
			if vis(hp) > minvis and vis(kn) > minvis:
				d_up = clamp(wrap(ang(hp, kn) - rest[side + '_thigh'] - torso) * lg, -LEG_LIMIT, LEG_LIMIT)
				out[up_key] = d_up
				if vis(an) > minvis:
					out[lo_key] = clamp(wrap(ang(kn, an) - rest[side + '_shin'] - torso - d_up) * lg, -LEG_LIMIT, LEG_LIMIT)
				else:
					out[lo_key] = prev[lo_key] * 0.9
			else:
				out[up_key] = prev[up_key] * 0.9
				out[lo_key] = prev[lo_key] * 0.9
	else:
		for c in ('legL_upper', 'legL_lower', 'legR_upper', 'legR_lower'):
			out[c] = prev[c] * 0.9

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
