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
  tracked        1 when a face is found
"""
import json

CHANS = ['browL', 'browR', 'smile', 'jaw', 'blinkL', 'blinkR', 'tracked']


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
	dat = comp.par.Facedat.eval()
	if dat is not None and dat.text and comp.par.Faceactive.eval():
		try:
			r = json.loads(dat.text).get('faceLandmarkResults', {})
			shapes = r.get('faceBlendshapes') or []
			if shapes:
				cats = shapes[0]['categories'] if isinstance(shapes[0], dict) else shapes[0]
				bs = {c['categoryName']: c['score'] for c in cats}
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
	else:
		# face lost: relax toward neutral
		for c in CHANS[:-1]:
			out[c] = prev[c] * 0.9

	scriptOp.storage['prev'] = out
	scriptOp.clear()
	scriptOp.numSamples = 1
	for c in CHANS:
		scriptOp.appendChan(c)[0] = out[c]
	return
