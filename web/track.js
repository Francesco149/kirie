// A webcam moves the model. MediaPipe's face landmarker runs in the page; no picture leaves it.
// follow(model, { held, note, mouth }) -> stop(). held: a Map of parameters somebody else has in hand; mouth(): false when a microphone drives it; own: the face she rests with, where that is not the drawing's
const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21", TASK = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

export async function follow(model, { held = new Map(), note = () => {}, mouth = () => true, own = {} } = {}) {
  note("Loading the face tracker");
  const V = await import(`${CDN}/vision_bundle.mjs`), files = await V.FilesetResolver.forVisionTasks(`${CDN}/wasm`);
  const make = (delegate) => V.FaceLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: TASK, delegate }, runningMode: "VIDEO", outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true });
  let T;
  try { T = await make("GPU"); } catch { T = await make("CPU"); }
  const cam = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } }), v = document.createElement("video");
  v.srcObject = cam; v.muted = v.playsInline = true; await v.play();
  for (const f of ["look", "eyeBlink"]) model.setEffect(f, false);
  note("Look straight ahead for a moment");
  let live = true, zero = null, n = 0;
  const s = {}, deg = 180 / Math.PI, cl = (x, a, b) => Math.min(b, Math.max(a, x)), put = (k, x, a = .45) => { s[k] = s[k] === undefined ? x : s[k] + (x - s[k]) * a; if (!held.has(k)) model.setParameter(k, s[k] + (own[k] || 0) * (1 - Math.min(1, Math.abs(s[k])))); };
  const tick = () => {
    if (!live) return;
    const r = T.detectForVideo(v, performance.now());
    if (r.facialTransformationMatrixes?.length) {
      const m = r.facialTransformationMatrixes[0].data, b = Object.fromEntries(r.faceBlendshapes[0].categories.map((c) => [c.categoryName, c.score]));
      let y = Math.atan2(m[8], m[10]) * deg, p = -Math.asin(cl(m[9], -1, 1)) * deg, z = Math.atan2(m[1], m[5]) * deg;
      if (n++ < 20) { zero = zero ? zero.map((q, i) => q + ([y, p, z][i] - q) / n) : [y, p, z]; if (n === 20) note("Tracking"); }      // how you sit is straight ahead
      y -= zero[0]; p -= zero[1]; z -= zero[2];
      put("ParamAngleX", cl(-y * 1.1, -30, 30)); put("ParamAngleY", cl(-p * 1.3, -30, 30)); put("ParamAngleZ", cl(z, -30, 30));
      put("ParamBodyAngleX", cl(-y * .33, -10, 10), .15); put("ParamBodyAngleZ", cl(z * .3, -10, 10), .15); put("ParamBodyAngleY", cl(-p * .3, -10, 10), .15);
      const eye = (q) => cl(1.15 - q * 1.75, 0, 1), gx = (b.eyeLookInLeft - b.eyeLookOutLeft + b.eyeLookOutRight - b.eyeLookInRight) / 1.2, gy = (b.eyeLookUpLeft + b.eyeLookUpRight - b.eyeLookDownLeft - b.eyeLookDownRight) / 1.2;
      put("ParamEyeLOpen", eye(b.eyeBlinkRight), .7); put("ParamEyeROpen", eye(b.eyeBlinkLeft), .7); put("ParamEyeBallX", cl(-gx, -1, 1)); put("ParamEyeBallY", cl(gy, -1, 1));
      if (mouth()) put("ParamMouthOpenY", cl(b.jawOpen * 1.9, 0, 1), .6);
      const sm = (b.mouthSmileLeft + b.mouthSmileRight) / 2, fr = (b.mouthFrownLeft + b.mouthFrownRight) / 2, dn = b.browDownLeft + b.browDownRight, br = cl(b.browInnerUp * 1.4 - dn * .7, -1, 1), an = cl(-dn * .8 + b.browInnerUp * .5, -1, 1);
      put("ParamMouthForm", cl(sm * 1.6 - fr * 1.6 - b.mouthPucker * .8, -1, 1));
      for (const q of "LR") { put(`ParamBrow${q}Y`, br); put(`ParamBrow${q}Angle`, an); put(`ParamEye${q}Smile`, cl((b.cheekSquintLeft + b.cheekSquintRight + sm - .35) * .9, 0, 1)); }
    }
    requestAnimationFrame(tick);
  };
  tick();
  return () => { live = false; cam.getTracks().forEach((t) => t.stop()); T.close(); for (const f of ["look", "eyeBlink"]) model.setEffect(f, true); note(""); };
}
