// core-check.mjs MODEL.moc3 POSES.json EVAL_PREFIX: does Live2D's own Cubism Core (the library inside VTube Studio) accept the file,
// and does it put every point where we think it is, as opaque as we think? The Core is Live2D's, under their licence: this loads it from their server into a
// headless page for the check and keeps nothing. Needs playwright-core and a Chromium (KIRIE_PLAYWRIGHT, KIRIE_CHROMIUM).
import { readFile } from "node:fs/promises"; import { createRequire } from "node:module"; import { homedir } from "node:os"; import { readdirSync, existsSync } from "node:fs";
const require = createRequire(process.env.KIRIE_PLAYWRIGHT || `${homedir()}/.cache/kirie/corecheck/`); const { chromium } = require("playwright-core");
const [, , moc, posesPath, prefix] = process.argv, b64 = (await readFile(moc)).toString("base64"), poses = JSON.parse(await readFile(posesPath, "utf8")), st = JSON.parse(await readFile(prefix + ".json", "utf8")), bin = new Float32Array((await readFile(prefix + ".bin")).buffer.slice(0));
const cache = `${homedir()}/Library/Caches/ms-playwright`, alt = `${homedir()}/.cache/ms-playwright`, dir = existsSync(cache) ? cache : alt;
const exe = process.env.KIRIE_CHROMIUM || (() => { for (const d of readdirSync(dir)) if (d.startsWith("chromium_headless_shell")) { for (const s of readdirSync(`${dir}/${d}`)) for (const n of ["chrome-headless-shell", "headless_shell"]) if (existsSync(`${dir}/${d}/${s}/${n}`)) return `${dir}/${d}/${s}/${n}`; } })();
const b = await chromium.launch({ executablePath: exe }), p = await b.newPage(); await p.setContent("<html></html>"); await p.addScriptTag({ url: "https://cubism.live2d.com/sdk-web/cubismcore/live2dcubismcore.min.js" });
const r = await p.evaluate(async ([b64, poses]) => {
  const C = Live2DCubismCore, u = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)), ok = C.Moc.prototype.hasMocConsistency(u.buffer.slice(0)); await new Promise((r) => setTimeout(r, 50));
  const moc = C.Moc.fromArrayBuffer(u.buffer.slice(0)); if (!moc) return { ok, moc: false }; const m = C.Model.fromMoc(moc), ci = m.canvasinfo, out = [], op = [];
  for (const q of poses) { for (let i = 0; i < m.parameters.count; i++) m.parameters.values[i] = q[m.parameters.ids[i]] ?? m.parameters.defaultValues[i]; m.update(); out.push(m.drawables.vertexPositions.map((v) => { const o = []; for (let i = 0; i < v.length; i += 2) o.push(v[i] * ci.PixelsPerUnit + ci.CanvasOriginX, ci.CanvasOriginY - v[i + 1] * ci.PixelsPerUnit); return o; })); op.push([...m.drawables.opacities]); }
  return { ok, moc: true, version: C.Version.csmGetVersion(), mocVersion: C.Version.csmGetMocVersion?.(moc, u.buffer), ids: [...m.drawables.ids], out, op };
}, [b64, poses]); await b.close();
if (!r.moc) { console.log(JSON.stringify({ consistent: r.ok, loads: false })); process.exit(1); }
const tot = st.verts.reduce((a, b) => a + b, 0), row = tot * 2 + st.verts.length * 2; let worst = 0, where = "", opaque = 0, which = "";
poses.forEach((_, k) => { let at = k * row; st.ids.forEach((id, d) => { const v = r.out[k][r.ids.indexOf(id)]; for (let i = 0; i < st.verts[d] * 2; i++) { const e = Math.abs(v[i] - bin[at + i]); if (e > worst) { worst = e; where = `${id} pose ${k}`; } } at += st.verts[d] * 2; }); st.ids.forEach((id, d) => { const e = Math.abs(r.op[k][r.ids.indexOf(id)] - bin[at + d]); if (e > opaque) { opaque = e; which = `${id} pose ${k}`; } }); });
const ver = `${r.version >>> 24}.${(r.version >>> 16) & 255}.${r.version & 65535}`; console.log(JSON.stringify({ consistent: !!r.ok, loads: true, core: ver, drawables: r.ids.length, poses: poses.length, worst_px: +worst.toFixed(4), where, worst_opacity: +opaque.toFixed(4), which })); process.exit(r.ok && worst < 0.5 && opaque < 0.01 ? 0 : 1);
