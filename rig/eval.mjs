// eval.mjs MODEL3.JSON POSES.JSON OUT: the exported model itself, evaluated (Mochi2D, no browser). Writes OUT.json (what does
// not move: ids, uvs, triangles, textures, masks) and OUT.bin (float32: per pose, every drawable's points in canvas pixels, then opacities, then draw ranks).
// poses: [{ParamX: v, ...}] or {"clip": {"fps": 60, "frames": [{...}]}}: frames run through the model's own physics.
import { readFile, writeFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
const lib = process.env.MOCHI2D || `${process.env.HOME}/.cache/kirie/mochi-maker/node_modules/mochi2d/dist/lib/node.js`;
const { loadModelFromDisk } = await import(pathToFileURL(lib).href);
const [, , path, posesPath, out] = process.argv, m = await loadModelFromDisk(path), M = m.model, I = m.instance, C = M.canvas, P = M.parameters;
const job = JSON.parse(await readFile(posesPath, "utf8")), poses = Array.isArray(job) ? job : job.clip.frames, clip = Array.isArray(job) ? null : job.clip;
const n = M.meshes.ids.length, total = M.meshes.vertexCount.reduce((a, b) => a + b, 0), rows = [];
const outputs = new Set(Object.keys(Object.fromEntries((m.physicsDriven instanceof Map ? [...m.physicsDriven] : Object.entries(m.physicsDriven || {})))));
function dump() {
  const f = new Float32Array(total * 2 + n * 2); let k = 0;
  for (let d = 0; d < n; d++) { const v = I.drawableVertices[d]; for (let i = 0; i < v.length; i += 2) { f[k++] = v[i] * C.pixelsPerUnit + C.originX; f[k++] = C.originY - v[i + 1] * C.pixelsPerUnit; } }
  for (let d = 0; d < n; d++) f[k++] = I.drawableVisible[d] ? I.drawableOpacity[d] : 0;
  for (let d = 0; d < n; d++) f[k++] = I.drawableRenderOrder[d];
  rows.push(Buffer.from(f.buffer));
}
// a clip that moves her eyelids or her breath itself does not get the player's own blinking and breathing on top
if (clip) for (const [id, e] of [["ParamEyeLOpen", "eyeBlink"], ["ParamBreath", "breath"]]) if (clip.frames.some((f) => id in f) && m.effectAvailable(e)) m.setEffect(e, false);
const read = []; const at = (id) => P.ids.indexOf(id);
for (const pose of poses) {
  if (clip) { for (const [k, v] of Object.entries(pose)) I.parameterValues[at(k)] = v; m.animator.physics?.evaluate?.(1 / clip.fps); for (const [k, v] of Object.entries(pose)) m.setParameter(k, v); m.update(1 / clip.fps); read.push(Object.fromEntries([...outputs].map((o) => [o, I.parameterValues[at(o)]]))); }
  else { for (let i = 0; i < P.ids.length; i++) I.parameterValues[i] = pose[P.ids[i]] ?? P.defaults[i]; I.evaluate ? I.evaluate() : m.evaluate(); }
  dump();
}
const tex = JSON.parse(await readFile(path, "utf8")).FileReferences.Textures;
await writeFile(out + ".json", JSON.stringify({ ids: M.meshes.ids, verts: [...M.meshes.vertexCount], uvs: M.meshes.uvs.map((u) => [...u]), tris: M.meshes.triangles.map((t) => [...t]), texture: [...M.meshes.texture], masks: M.meshes.masks.map((x) => [...x]), flags: [...M.meshes.flags], textures: tex, canvas: [C.width, C.height], params: P.ids.map((id, i) => ({ id, min: P.min[i], max: P.max[i], def: P.defaults[i] })), physics: [...outputs], read }));
await writeFile(out + ".bin", Buffer.concat(rows));
