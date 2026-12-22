// The figure on the landing page: a picture first, then the real model, as soon as the page has nothing else to do.
const K = window.KIRIE, $ = (q) => document.querySelector(q), box = $("#figure"), note = (t) => ($("#note").textContent = t), on = {};
let who = "suzu", Mochi = null, stop = null;
const SAY = { happy: "laugh", smile: "smile", angry: "angry", sad: "sad", smug: "smug", blush: "blush", wink: "wink" };

function still(n) {                                                                       // the same frame as the live one, so nothing jumps when it takes over
  if (on[n]) return on[n];
  const d = document.createElement("div"), i = new Image(); d.hidden = true; i.alt = `${K[n].name}, whole figure from the hips up`; i.src = K[n].still; d.append(i); d.style.cssText = "position:absolute;inset:0"; box.append(d);
  return (on[n] = { d, i });
}

async function live(n) {
  const o = still(n), k = K[n];
  if (o.model || o.busy) return o.busy;
  return (o.busy = (async () => {
    Mochi ??= (await import("./lib/mochi2d.min.js")).MochiView;
    const c = document.createElement("canvas"); c.hidden = true; c.setAttribute("aria-label", `${k.name}, moving`); o.d.append(c);
    const view = new Mochi(c, { look: false, zoom: false, pan: false, fit: 1 }), model = await view.load(k.model), [W, H] = k.size, R = () => c.getBoundingClientRect(), unit = () => { const r = R(), t = view.viewTransform; return (Math.min(r.width / W, r.height / H) * t.zoom) / t.pixelsPerUnit; };
    const frame = () => { const f = k.frame, r = R(); if (!r.width) return; view.resetView(); const u = unit(); view.setView({ zoom: r.height / (f[2] * H * Math.min(r.width / W, r.height / H)), x: (f[0] - .5) * W * u, y: (.5 - f[1]) * H * u }); };
    Object.assign(o, { view, model, frame, look(e) { const r = R(), t = view.viewTransform, u = unit(), s = t.pixelsPerUnit, x = r.left + r.width / 2 + ((k.head[0] - .5) * W * u - t.x) * s, y = r.top + r.height / 2 - ((.5 - k.head[1]) * H * u - t.y) * s, q = .5 * Math.min(innerWidth, innerHeight), l = (v) => Math.max(-1, Math.min(1, v)); model.lookAt(l((e.clientX - x) / q), l((y - e.clientY) / q)); } });
    new ResizeObserver(frame).observe(c); await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))); frame(); await new Promise((r) => setTimeout(r, 120)); c.hidden = false; o.i.hidden = true;
  })().catch((e) => { o.busy = null; console.warn("kirie: the picture stays a picture:", e); }));
}

function faces(n) {
  const b = $("#faces"); b.replaceChildren(...K[n].expressions.map((e) => { const x = document.createElement("button"); x.textContent = SAY[e] ?? e; x.onclick = async () => { await live(n); const m = on[n].model, was = x.classList.contains("on"); b.querySelectorAll("button").forEach((y) => y.classList.remove("on")); if (!m) return; was ? m.clearExpression() : (x.classList.add("on"), m.setExpression(e)); }; return x; }));
}

async function show(n, now = false) {
  if (stop) { stop(); stop = null; $("#cam").classList.remove("on"); }
  who = n; document.body.dataset.who = n; const from = $("#ref"); if (from) { from.src = K[n].ref; from.alt = `The drawing ${K[n].name} was made from`; } document.querySelectorAll(".who button").forEach((b) => b.setAttribute("aria-selected", b.dataset.c === n));
  still(n); for (const [k, o] of Object.entries(on)) o.d.hidden = k !== n; on[n].model?.clearExpression(); faces(n); if (now) await live(n);
}

document.querySelectorAll(".who button").forEach((b) => (b.onclick = () => show(b.dataset.c, true)));
const inView = () => { const r = box.getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight; };
addEventListener("pointermove", (e) => { if (!stop && inView()) on[who]?.look?.(e); }, { passive: true });
document.documentElement.addEventListener("pointerleave", () => on[who]?.model?.stopLooking());
$("#cam").onclick = async () => {
  const b = $("#cam"); if (stop) { stop(); stop = null; return b.classList.remove("on"); }
  b.classList.add("on"); try { await live(who); const { follow } = await import("./track.js"); window.kirieLive = on[who].model; stop = await follow(on[who].model, { note }); } catch (e) { b.classList.remove("on"); note(e.name === "NotAllowedError" ? "The camera was not allowed" : "No camera: " + e.message); }
};
show("suzu");
const thrifty = navigator.connection?.saveData || matchMedia("(prefers-reduced-motion: reduce)").matches;
if (!thrifty) (window.requestIdleCallback ?? ((f) => setTimeout(f, 400)))(() => live("suzu"));   // 7 MB; whoever saves data gets it when a button is pressed

$("#copy").onclick = async () => { const b = $("#copy"); try { await navigator.clipboard.writeText($("#ask").textContent); b.textContent = "Copied"; } catch { getSelection().selectAllChildren($("#ask")); b.textContent = "Selected"; } setTimeout(() => (b.textContent = "Copy"), 1800); };
const st = $("#stack"); if (st) { const L = [...st.children], g = $("#gap"), y = $("#yaw"), lay = () => { const W = L.map((e) => +e.dataset.w); let z = -W.reduce((a, b) => a + b) / 2; st.style.setProperty("--y", y.value); L.forEach((e, i) => { z += W[i]; e.style.transform = `translateZ(${z * g.value * .62 * Math.min(1, st.parentNode.clientWidth / 950)}px)`; }); }; g.oninput = y.oninput = lay; lay(); }
const seen = new IntersectionObserver((E) => E.forEach((e) => (e.isIntersecting ? e.target.play().catch(() => {}) : e.target.pause())), { rootMargin: "100px" }); document.querySelectorAll("video").forEach((v) => seen.observe(v));
