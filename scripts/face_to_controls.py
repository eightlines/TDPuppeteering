"""Script CHOP callbacks: MediaPipe face blendshapes -> puppet face controls (0..1-ish).

Reads the DAT in the parent COMP's `Facedat` parameter (MediaPipe `face_landmarks`
out DAT, with blendshapes on). Needs *Detect Face Landmarks* on the MediaPipe COMP.

Sides follow the same rule as the arms: by default the character's screen-left
feature follows the side of your face that is on the left of the camera image
(MediaPipe's "...Right" blendshapes). `Flipx` on the parent swaps them.

Output channels:
  browL, browR   raise (+) / lower (-), roughly -0.5..1
  smile          0..1
  jaw            0..1
  blinkL, blinkR 0..1 (for the blink art, phase 2 of the face)
  yaw            head turn in radians, + = nose toward screen-right (clamped)
  pitch          head nod in radians, + = looking down (clamped, neutral subtracted)
  tracked        1 when a face is found
"""
import json
import math

CHANS = ['browL', 'browR', 'smile', 'jaw', 'blinkL', 'blinkR', 'yaw', 'pitch', 'tracked']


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

	bs = None
	lm = None
	mat = None
	dat = comp.par.Facedat.eval()
	if dat is not None and dat.text and comp.par.Faceactive.eval():
		try:
			r = json.loads(dat.text).get('faceLandmarkResults', {})
			shapes = r.get('faceBlendshapes') or []
			if shapes:
				cats = shapes[0]['categories'] if isinstance(shapes[0], dict) else shapes[0]
				bs = {c['categoryName']: c['score'] for c in cats}
			faces = r.get('faceLandmarks') or []
			if faces and len(faces[0]) > 454:
				lm = faces[0]
			mats = r.get('facialTransformationMatrixes') or []
			if mats and len(mats[0].get('data', [])) == 16:
				mat = mats[0]['data']
		except Exception:
			bs = None

	if bs:
		out['tracked'] = 1.0
		g = comp.par.Facegain.eval()
		# screen-left of the camera image = MediaPipe "Right" (the subject's right)
		sl, sr = ('Left', 'Right') if comp.par.Flipx.eval() else ('Right', 'Left')

		def brow(side):
			up = max(bs.get('browInnerUp', 0.0), bs.get('browOuterUp' + side, 0.0))
			return (up - 0.6 * bs.get('browDown' + side, 0.0)) * g

		out['browL'] = brow(sl)
		out['browR'] = brow(sr)
		out['smile'] = 0.5 * (bs.get('mouthSmileLeft', 0.0) + bs.get('mouthSmileRight', 0.0)) * g
		out['jaw'] = bs.get('jawOpen', 0.0) * g
		# eyeBlink idles around 0.3-0.6 (higher when looking down): remap to 0..1
		lo, hi = comp.par.Blinkmin.eval(), comp.par.Blinkmax.eval()

		def blink(side):
			t = (bs.get('eyeBlink' + side, 0.0) - lo) / max(hi - lo, 1e-3)
			t = min(1.0, max(0.0, t))
			return t * t * (3 - 2 * t)

		out['blinkL'] = blink(sl)
		out['blinkR'] = blink(sr)

		# yaw from the face transformation matrix (column-major 4x4: rotation about y =
		# atan2(m[8], m[10])); without it, from the two face-edge landmarks (234, 454):
		# as the head turns, the far edge goes deeper (larger z).
		out['yaw'] = 0.0
		yaw = None
		if mat is not None:
			yaw = math.atan2(mat[8], mat[10])
		elif lm is not None:
			a, b = lm[234], lm[454]
			if b['x'] < a['x']:
				a, b = b, a
			dx = b['x'] - a['x']
			dz = b['z'] - a['z']
			yaw = math.atan2(dz, max(dx, 1e-4))   # + = nose toward screen-right
		if yaw is not None:
			if comp.par.Flipx.eval():
				yaw = -yaw
			lim = math.radians(comp.par.Headyawmax.eval())
			out['yaw'] = max(-lim, min(lim, yaw * comp.par.Headyawgain.eval()))

		# pitch (nod): rotation about x from the same matrix, + = looking down (the top of
		# the head tips toward the camera). A webcam above the screen sees you looking
		# down a little all the time, so Head Nod Neutral is subtracted.
		out['pitch'] = 0.0
		if mat is not None:
			pitch = math.atan2(mat[6], mat[5]) - math.radians(comp.par.Headpitchneutral.eval())
			lim = math.radians(comp.par.Headpitchmax.eval())
			out['pitch'] = max(-lim, min(lim, pitch * comp.par.Headpitchgain.eval()))
	else:
		# face lost: relax toward neutral
		for c in CHANS[:-1]:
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
