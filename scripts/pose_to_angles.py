"""Script CHOP callbacks: MediaPipe pose JSON -> puppet bone angles (radians).

Reads the DAT in the parent COMP's `Posedat` parameter (MediaPipe `pose` out DAT)
and the rig rest pose from assets/rig.json.

Arms are mapped by SCREEN SIDE: whichever tracked arm is on the left of the camera
image drives the character's screen-left arm. Toggle the parent's `Flipx` if the
camera image is mirrored relative to what you want.

Output channels:
  head, armL_upper, armL_fore, armR_upper, armR_fore, torso, handL, handR,
  legL_upper, legL_lower, legR_upper, legR_lower, footL, footR, hips, rise,
  reachL, reachR, tracked
Legs (thigh from hip->knee, shin from knee->ankle, foot from ankle->toe) ease back to
the rest pose when the webcam can't see them. hips = tilt of the hip line (the legs
hang from it). rise = crouch (-) / jump (+) in character uv: how far your shoulders
are above or below their average over the last few seconds, measured in shoulder
widths. reachL/R = how far each wrist is in front of its shoulder (world landmarks,
metres), for the arm depth effect.
Rotations are deltas from the character's rest pose, CCW positive, y up.
"""
import json
import math
import os

# MediaPipe pose landmark ids
NOSE, EYE_L, EYE_R, SH_L, SH_R, EL_L, EL_R, WR_L, WR_R = 0, 2, 5, 11, 12, 13, 14, 15, 16
PK_L, PK_R, IX_L, IX_R = 17, 18, 19, 20  # pinky / index knuckles
HIP_L, HIP_R, KN_L, KN_R, AN_L, AN_R = 23, 24, 25, 26, 27, 28
TOE_L, TOE_R = 31, 32
LEG_LIMIT = 1.4   # max thigh / shin rotation from rest (radians)
FOOT_LIMIT = 0.7  # max foot rotation from rest (radians)
HIP_LIMIT = 0.35  # max hip tilt (radians)
RISE_LIMIT = 0.12  # max crouch / jump offset (uv)
CHAR_SHOULDER_W = 0.1919  # character shoulder width in uv (rig.json)
HAND_LIMIT = 1.3  # max wrist bend (radians)
CHANS = ['head', 'armL_upper', 'armL_fore', 'armR_upper', 'armR_fore', 'torso', 'handL', 'handR',
         'legL_upper', 'legL_lower', 'legR_upper', 'legR_lower', 'footL', 'footR', 'hips', 'rise',
         'reachL', 'reachR', 'tracked']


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
	wl = None
	aspect = 16.0 / 9.0
	if dat is not None and dat.text:
		try:
			d = json.loads(dat.text)
			lms = d.get('poseResults', {}).get('landmarks') or []
			lm = lms[0] if lms else None
			wls = d.get('poseResults', {}).get('worldLandmarks') or []
			wl = wls[0] if wls and len(wls[0]) == 33 else None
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

			# crouch / jump: shoulder height against its recent average, in shoulder widths
			ps, pr = P(sl), P(sr)
			sw = math.hypot(pr[0] - ps[0], pr[1] - ps[1])
			if sw > 0.02:
				h = (ps[1] + pr[1]) * 0.5 / sw
				now = absTime.seconds
				last = scriptOp.storage.get('rise_t', now)
				base = scriptOp.storage.get('rise_base', h)
				tau = max(comp.par.Risebaseline.eval(), 0.1)
				base += (h - base) * min(1.0, max(0.0, now - last) / tau)
				scriptOp.storage['rise_t'], scriptOp.storage['rise_base'] = now, base
				out['rise'] = clamp((h - base) * CHAR_SHOULDER_W * comp.par.Risegain.eval(), -RISE_LIMIT, RISE_LIMIT)

			for side, (s, e, w, pk, ix) in (('L', left), ('R', right)):
				up_key, fo_key, hand_key = 'arm%s_upper' % side, 'arm%s_fore' % side, 'hand' + side
				# reach 0..1: the arm pointing toward the camera. Two estimates, the larger wins:
				#  - depth: wrist in front of the shoulder in the world landmarks (metres, z is
				#    negative toward the camera) over Reach Range. MediaPipe's z is compressed,
				#    a full reach often reads only 0.15-0.3 m.
				#  - foreshortening: the arm looks shorter on screen than it should for your
				#    shoulder width (upper arm + forearm ~ Arm Length x shoulder width).
				# A wrist that is barely visible still counts (reaching hands blur and drop
				# in confidence); only the elbow has to be clearly tracked.
				rz = rf = 0.0
				if vis(e) > minvis and vis(w) > 0.15:
					if wl is not None:
						rz = (wl[s]['z'] - wl[w]['z']) / max(comp.par.Reachrange.eval(), 0.02)
					pa, pe, pw = P(s), P(e), P(w)
					sw_px = math.hypot(P(sr)[0] - P(sl)[0], P(sr)[1] - P(sl)[1])
					if sw_px > 0.02:
						arm = math.hypot(pe[0] - pa[0], pe[1] - pa[1]) + math.hypot(pw[0] - pe[0], pw[1] - pe[1])
						# 10% dead zone so tracking noise on a sideways arm doesn't count; a full reach
						# measured ~0.55 shorter, so that maps to 1
						rf = (1.0 - arm / (sw_px * comp.par.Armlength.eval()) - 0.1) / 0.45
					out['reach' + side] = clamp(max(rz, rf), 0.0, 1.0)
				else:
					out['reach' + side] = prev['reach' + side] * 0.9
				# keep the recent peaks for tuning (read from storage['reach_dbg'])
				dbg = scriptOp.storage.get('reach_dbg', {})
				dbg[side] = (round(max(rz, dbg.get(side, (0, 0))[0] * 0.995), 3), round(max(rf, dbg.get(side, (0, 0))[1] * 0.995), 3))
				scriptOp.storage['reach_dbg'] = dbg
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
			legs = (('L', HIP_L, KN_L, AN_L, TOE_L), ('R', HIP_R, KN_R, AN_R, TOE_R))
		else:
			legs = (('L', HIP_R, KN_R, AN_R, TOE_R), ('R', HIP_L, KN_L, AN_L, TOE_L))
		lg = comp.par.Leggain.eval()
		# hip tilt: the hip line against the shoulder line; the legs hang from it
		hips = 0.0
		hl, hr = legs[0][1], legs[1][1]
		if vis(hl) > minvis and vis(hr) > minvis:
			hips = clamp(wrap(ang(hl, hr) - torso) * comp.par.Hipgain.eval(), -HIP_LIMIT, HIP_LIMIT)
			out['hips'] = hips
		else:
			out['hips'] = prev['hips'] * 0.9
			hips = out['hips']
		for side, hp, kn, an, toe in legs:
			up_key, lo_key, ft_key = 'leg%s_upper' % side, 'leg%s_lower' % side, 'foot' + side
			if vis(hp) > minvis and vis(kn) > minvis:
				d_up = clamp(wrap(ang(hp, kn) - rest[side + '_thigh'] - torso - hips) * lg, -LEG_LIMIT, LEG_LIMIT)
				out[up_key] = d_up
				if vis(an) > minvis:
					d_lo = clamp(wrap(ang(kn, an) - rest[side + '_shin'] - torso - hips - d_up) * lg, -LEG_LIMIT, LEG_LIMIT)
					out[lo_key] = d_lo
					if vis(toe) > minvis:
						# the foot points along the shin in the art (seen from the front)
						d_ft = wrap(ang(an, toe) - ang(kn, an))
						out[ft_key] = clamp(d_ft * comp.par.Footgain.eval(), -FOOT_LIMIT, FOOT_LIMIT)
					else:
						out[ft_key] = prev[ft_key] * 0.9
				else:
					out[lo_key] = prev[lo_key] * 0.9
					out[ft_key] = prev[ft_key] * 0.9
			else:
				for k in (up_key, lo_key, ft_key):
					out[k] = prev[k] * 0.9
	else:
		for c in ('legL_upper', 'legL_lower', 'legR_upper', 'legR_lower', 'footL', 'footR', 'hips',
		          'rise', 'reachL', 'reachR'):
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
