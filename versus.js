// Two pictures of one thing, cut by a line that can be dragged. The line is a range input laid over the pictures, so fingers, mouse and arrow keys all work.
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
for (const box of document.querySelectorAll(".versus")) {
  const r = box.querySelector("input"), set = () => box.style.setProperty("--v", r.value / 1000); r.addEventListener("input", set);
  if (box.id === "first") {                                                              // the line comes to rest in the middle of her, wherever the window puts that
    const rest = () => { const W = box.clientWidth, c = parseFloat(getComputedStyle(box).getPropertyValue("--c")) / 100; return Math.round(((c * W - 22) / (W - 44)) * 1000); };
    let mine = false; r.addEventListener("pointerdown", () => (mine = true)); r.addEventListener("keydown", () => (mine = true)); new ResizeObserver(() => { if (!mine && !going) { r.value = rest(); set(); } }).observe(box);
    let going = !calm; if (going) { const t0 = performance.now(), from = 1000; requestAnimationFrame(function go(t) { if (mine) return (going = false); const k = Math.min(1, Math.max(0, (t - t0 - 250) / 1100)), e = 1 - (1 - k) ** 4; r.value = from + (rest() - from) * e; set(); k < 1 ? requestAnimationFrame(go) : (going = false); }); }
  }
}
for (const look of document.querySelectorAll(".look")) {                                  // the list of places beside a viewer
  const [a, b] = look.querySelectorAll(".side img"), B = [...look.querySelectorAll(".places button")], load = (x) => ["cloud", "home"].forEach((k) => { new Image().src = x.dataset[k]; });
  B.forEach((x) => { x.addEventListener("pointerenter", () => load(x)); x.addEventListener("click", () => { B.forEach((y) => y.setAttribute("aria-pressed", y === x)); a.src = x.dataset.cloud; b.src = x.dataset.home; a.alt = `${x.dataset.name}, painted in the cloud`; b.alt = `${x.dataset.name}, painted at home`; look.querySelector(".what").textContent = x.dataset.say; }); });
}
const seen = new IntersectionObserver((E) => E.forEach((e) => (e.isIntersecting ? e.target.play().catch(() => {}) : e.target.pause())), { rootMargin: "100px" }); document.querySelectorAll("video").forEach((v) => seen.observe(v));
document.querySelector("#copy").onclick = async (e) => { const b = e.target, t = document.querySelector("#ask"); try { await navigator.clipboard.writeText(t.textContent); b.textContent = "Copied"; } catch { getSelection().selectAllChildren(t); b.textContent = "Selected"; } setTimeout(() => (b.textContent = "Copy"), 1800); };
