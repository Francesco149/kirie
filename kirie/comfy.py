"""Local image models, through a ComfyUI that runs on this machine or another one. Two models share the parts, a third draws the master (docs/LOCAL.md):

    klein3   FLUX 3 Image Klein (5.6B)   changes a whole picture and leaves every line it keeps in its place; no transparency
    qwen21   Qwen-Image 2.1 (7B)         lifts one thing out of a picture, with real transparency
    anima    Anima Aesthetic with SnapRef  the first drawing: the character of one picture, seen from the front (`first`); it takes tags, not sentences
    qwen2511 Qwen-Image-Edit-2511 (20B)  if it is there: keeps what it keeps to a tenth of a pixel and to the colour, invents less well; for the steps marked `exact`

What makes them usable is arithmetic round the model, not the prompt:

- The reference goes in at exactly the size that comes out, both sides multiples of 32. A node that resizes it on its own is what moves a drawing by 8 px.
- The answer goes back to the size of the reference by the same two factors, colours premultiplied, so nothing shifts and no backdrop runs into an edge.
- Every pass leaves a little grain on flat colour and bends the colours a little; the next pass makes more of it. So after every pass the grain is smoothed (`calm`), the backdrop made
  even (`flat`), the drawing laid back on the picture it came from (`onto`) and its colours brought back to that picture's (`tone`)."""
import argparse, io, json, math, pathlib, time, urllib.error, urllib.request, uuid
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .ground import ground

FILES = dict(                                                                              # the names ComfyUI knows them by; a painter in kirie.toml may say others: [painter.local.files.klein3] unet = "..."
    klein3=dict(unet="flux3-image-klein-int8-convrot.safetensors", clip="qwen3vl_4b_int8_convrot.safetensors", vae="flux2-vae.safetensors", steps=16),
    qwen21=dict(unet="qwen_image_2.1_int8_convrot.safetensors", clip="qwen3vl_8b_int8_convrot.safetensors", vae="qwen_image_2.1_vae_bf16.safetensors", steps=12, kv_dtype="default"),
    qwen2511=dict(unet="qwen_image_edit_2511_int8_convrot.safetensors", clip="qwen_2.5_vl_7b_fp8_scaled.safetensors", vae="qwen_image_vae.safetensors", lora="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", steps=4),
    anima=dict(unet="anima-aesthetic-v1.1.safetensors", clip="qwen_3_06b_base.safetensors", vae="qwen_image_vae.safetensors", ref="snapref_v3.safetensors", up="4x-AnimeSharp.pth", steps=30, cfg=4.5))
ALPHA = {"qwen21"}                                                                         # they return transparency themselves


# -- the server ----------------------------------------------------------------------------------------------------------
def call(server, path, data=None, headers=None, raw=False, timeout=60):
    try: b = urllib.request.urlopen(urllib.request.Request(server + path, data=data, headers=headers or {}), timeout=timeout).read()
    except urllib.error.HTTPError as e: raise RuntimeError(f"ComfyUI says {e.code}: {e.read().decode(errors='replace')[:900]}") from None
    except (urllib.error.URLError, TimeoutError) as e: raise RuntimeError(f"no ComfyUI answers at {server} ({getattr(e, 'reason', e)})") from None
    return b if raw else json.loads(b or b"null")


def upload(server, im):
    b = io.BytesIO(); im.save(b, "PNG", compress_level=1); B, n = uuid.uuid4().hex, f"kirie_{uuid.uuid4().hex[:12]}.png"
    return call(server, "/upload/image", f'--{B}\r\nContent-Disposition: form-data; name="image"; filename="{n}"\r\nContent-Type: image/png\r\n\r\n'.encode() + b.getvalue() + f"\r\n--{B}--\r\n".encode(), {"Content-Type": f"multipart/form-data; boundary={B}"}, timeout=120)["name"]


def run(server, g, timeout=1500):
    pid = call(server, "/prompt", json.dumps(dict(prompt=g, client_id=uuid.uuid4().hex)).encode(), {"Content-Type": "application/json"})["prompt_id"]; t = time.time()
    while time.time() - t < timeout:
        time.sleep(1)
        try: j = call(server, f"/history/{pid}", timeout=20).get(pid)
        except RuntimeError: continue                                                      # (a busy server misses a question now and then)
        if not j: continue
        if j["status"].get("status_str") == "error": raise RuntimeError("ComfyUI: " + next((f'{m[1].get("node_type")}: {m[1].get("exception_message")}' for m in j["status"]["messages"] if m[0] == "execution_error"), "failed")[:600])
        i = next(i for o in j["outputs"].values() for i in o.get("images", [])); im = Image.open(io.BytesIO(call(server, f"/view?filename={i['filename']}&subfolder={i['subfolder']}&type={i['type']}", raw=True, timeout=120))); im.load(); return im
    raise RuntimeError("ComfyUI: timed out")


def missing(server, files):
    """what this server lacks for these models: files or nodes"""
    out = []
    for m, f in files.items():
        for node, key, name in ((("UnetLoaderGGUF" if f["unet"].endswith(".gguf") else "UNETLoader"), "unet_name", f["unet"]), ("CLIPLoader", "clip_name", f["clip"]), ("VAELoader", "vae_name", f["vae"])):
            o = call(server, f"/object_info/{node}").get(node)
            if not o: out.append(f"{m}: the node {node} (ComfyUI-GGUF)" if "GGUF" in node else f"{m}: the node {node}"); continue
            v = o["input"]["required"][key]; v = v[0] if isinstance(v[0], list) else (v[1] if len(v) > 1 else {}).get("options", [])
            if name not in v: out.append(f"{m}: {name}")
    if "qwen21" in files and not call(server, "/object_info/TextEncodeQwenImage21"): out.append("qwen21: ComfyUI 0.36 or newer")
    if "anima" in files:
        f = files["anima"]; o = call(server, "/object_info/SnapRef").get("SnapRef"); v = o and o["input"]["required"]["adapter"]; v = v and (v[0] if isinstance(v[0], list) else (v[1] if len(v) > 1 else {}).get("options", []))
        if not o: out.append("anima: the node SnapRef")
        elif f["ref"] not in v: out.append(f"anima: {f['ref']}")
        if f.get("up"):
            v = call(server, "/object_info/UpscaleModelLoader").get("UpscaleModelLoader", {}).get("input", {}).get("required", {}).get("model_name", [[]]); v = v[0] if isinstance(v[0], list) else (v[1] if len(v) > 1 else {}).get("options", [])
            if f["up"] not in v: out.append(f"anima: {f['up']}")
    return out


# -- the graphs ----------------------------------------------------------------------------------------------------------
def node(t, **k): return dict(class_type=t, inputs=k)


def klein3(f, names, w, h, prompt, seed):
    g = dict(u=node("UnetLoaderGGUF", unet_name=f["unet"]) if f["unet"].endswith(".gguf") else node("UNETLoader", unet_name=f["unet"], weight_dtype="default"), c=node("CLIPLoader", clip_name=f["clip"], type="flux3", device="default"), v=node("VAELoader", vae_name=f["vae"]), p=node("CLIPTextEncode", clip=["c", 0], text=prompt), n=node("ConditioningZeroOut", conditioning=["p", 0])); pos, neg = ["p", 0], ["n", 0]
    for i, n in enumerate(names):
        g |= {f"i{i}": node("LoadImage", image=n), f"e{i}": node("VAEEncode", pixels=[f"i{i}", 0], vae=["v", 0]), f"p{i}": node("ReferenceLatent", conditioning=pos, latent=[f"e{i}", 0]), f"n{i}": node("ReferenceLatent", conditioning=neg, latent=[f"e{i}", 0])}; pos, neg = [f"p{i}", 0], [f"n{i}", 0]
    return g | dict(l=node("EmptyFlux2LatentImage", width=w, height=h, batch_size=1), s=node("KSampler", model=["u", 0], positive=pos, negative=neg, latent_image=["l", 0], seed=seed, steps=f["steps"], cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0))


def qwen21(f, names, w, h, prompt, seed):
    g = dict(u=node("UNETLoader", unet_name=f["unet"], weight_dtype="default"), c=node("CLIPLoader", clip_name=f["clip"], type="qwen_image", device="default"), v=node("VAELoader", vae_name=f["vae"]), k=node("QwenImage21Cache", model=["u", 0], device="auto", dtype=f.get("kv_dtype", "default")))      # (kv_dtype = "int8" where memory is short)
    for i, n in enumerate(names): g[f"i{i}"] = node("LoadImage", image=n)
    g["t"] = node("TextEncodeQwenImage21", clip=["c", 0], prompt=prompt, negative_prompt="", resolution=0, vae=["v", 0], **{f"images.image_{i + 1}": [f"i{i}", 0] for i in range(len(names))})      # resolution 0: the picture is taken as it is
    return g | dict(s=node("KSampler", model=["k", 0], positive=["t", 0], negative=["t", 1], latent_image=["t", 2], seed=seed, steps=f["steps"], cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0))


def qwen2511(f, names, w, h, prompt, seed):
    """the text encoder sees the pictures small; the model gets them at their own size, through ReferenceLatent: the stock node would scale them to one megapixel behind our back"""
    g = dict(u=node("UnetLoaderGGUF", unet_name=f["unet"]) if f["unet"].endswith(".gguf") else node("UNETLoader", unet_name=f["unet"], weight_dtype="default"), lo=node("LoraLoaderModelOnly", model=["u", 0], lora_name=f["lora"], strength_model=1.0), sh=node("ModelSamplingAuraFlow", model=["lo", 0], shift=3.1), cn=node("CFGNorm", model=["sh", 0], strength=1.0), c=node("CLIPLoader", clip_name=f["clip"], type="qwen_image", device="default"), v=node("VAELoader", vae_name=f["vae"])); last = {}
    for i, n in enumerate(names): g |= {f"i{i}": node("LoadImage", image=n), f"e{i}": node("VAEEncode", pixels=[f"i{i}", 0], vae=["v", 0])}
    for k, t in (("p", prompt), ("n", "")):
        g[k] = node("TextEncodeQwenImageEditPlus", clip=["c", 0], prompt=t, **{f"image{i + 1}": [f"i{i}", 0] for i in range(len(names))}); last[k] = [k, 0]
        for i in range(len(names)): g[f"{k}r{i}"] = node("ReferenceLatent", conditioning=last[k], latent=[f"e{i}", 0]); last[k] = [f"{k}r{i}", 0]
        g[f"{k}m"] = node("FluxKontextMultiReferenceLatentMethod", conditioning=last[k], reference_latents_method="index_timestep_zero"); last[k] = [f"{k}m", 0]
    return g | dict(l=node("EmptySD3LatentImage", width=w, height=h, batch_size=1), s=node("KSampler", model=["cn", 0], positive=last["p"], negative=last["n"], latent_image=["l", 0], seed=seed, steps=f["steps"], cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0))


NOT = "worst quality, low quality, artist name, signature, text, blurry, jpeg artifacts, chromatic aberration, shaded face, shadow over eyes, drop shadow, gradient background, border, frame"


def anima(f, names, w, h, prompt, seed, start=None, denoise=1.0):
    """the character of names[0] in the pose the tags ask for. start: a drawing to begin from, gone over again at `denoise`"""
    g = dict(u=node("UNETLoader", unet_name=f["unet"], weight_dtype="default"), c=node("CLIPLoader", clip_name=f["clip"], type="stable_diffusion", device="default"), v=node("VAELoader", vae_name=f["vae"]), p=node("CLIPTextEncode", clip=["c", 0], text=prompt), n=node("CLIPTextEncode", clip=["c", 0], text=NOT), i=node("LoadImage", image=names[0]), l=node("EmptyLatentImage", width=w, height=h, batch_size=1))
    g["r"] = node("SnapRef", model=["u", 0], clip=["c", 0], vae=["v", 0], image=["i", 0], adapter=f["ref"], mode="cs", ref_in_uncond=False, ref_megapixels=1.0)      # cs: who she is and how she is drawn, both from the picture
    if start: g |= dict(a=node("LoadImage", image=start), l=node("VAEEncode", pixels=["a", 0], vae=["v", 0]))
    return g | dict(s=node("KSampler", model=["r", 0], positive=["p", 0], negative=["n", 0], latent_image=["l", 0], seed=seed, steps=f["steps"], cfg=f["cfg"], sampler_name="er_sde", scheduler="simple", denoise=denoise))


# -- sizes and backdrops -------------------------------------------------------------------------------------------------
def fit(w, h, mp, step=32):
    """a size of about mp million pixels, sides multiples of `step`, as close to the proportions as they allow"""
    s = math.sqrt(mp * 1e6 / (w * h)); C = [(a, max(step, round(a * h / w / step) * step)) for a in range(max(step, int(w * s / step - 2) * step), int(w * s / step + 3) * step, step)]
    return min(C, key=lambda c: abs(math.log(c[0] * h / (c[1] * w))) * 20 + abs(math.log(c[0] * c[1] / (mp * 1e6))))


def calm(im, ref=None, t=13):
    """the grain a model leaves on flat colour goes, ink edges stay, and so does every faint stroke (a blush) that the reference has at the same place"""
    a = np.asarray(im); c = a[..., :3].copy()
    for _ in range(2): c = cv2.bilateralFilter(c, 7, t, 3)
    if ref is not None:
        hp = lambda i: cv2.GaussianBlur(i.astype(np.float32), (0, 0), 1.0) - cv2.GaussianBlur(i.astype(np.float32), (0, 0), 9.0); h, r = hp(a[..., :3]), hp(np.asarray(ref.convert("RGB").resize(im.size, Image.LANCZOS))); real = (np.abs(r).max(-1) > 2.5) & ((h * r).sum(-1) > .5 * (r * r).sum(-1)); k = np.clip(cv2.GaussianBlur(cv2.morphologyEx(real.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 2) * 2, 0, 1)[..., None]; c = (c * (1 - k) + a[..., :3] * k).round().astype(np.uint8)
    return Image.fromarray(np.dstack([c, a[..., 3]]) if a.shape[-1] == 4 else c)


def flat(im, tol=26):
    """the backdrop made one even colour again, also in the gaps between locks. A picture without a flat backdrop (a face tile) stays as it is"""
    a = np.asarray(im.convert("RGB")).astype(np.int16); b = max(4, min(a.shape[:2]) // 100); t = a.shape[0] // 3; rim = np.concatenate([a[:b].reshape(-1, 3), a[:t, :b].reshape(-1, 3), a[:t, -b:].reshape(-1, 3)]); bg = ground(a); q = max(1, round(min(a.shape[:2]) / 1152))
    if (np.abs(rim - bg).max(-1) < 14).mean() < .4: return im                               # (a sheet of legs: the hips fill half of the top edge)
    d = np.abs(a - bg).max(-1).astype(np.float32); near = cv2.blur(d, (2 * q + 1, 2 * q + 1)) < tol; lab, _ = nd.label(near); ids = np.unique(np.concatenate([lab[0], lab[:, 0], lab[:, -1]])); z = np.isin(lab, ids[ids > 0]); k = a.mean(-1) / bg.mean(); hue = cv2.blur(np.abs(a - k[..., None] * bg).max(-1).astype(np.float32), (2 * q + 1, 2 * q + 1)) < 6; lab, _ = nd.label(near & ~z & (nd.uniform_filter(d, 4 * q + 1) < 15) & hue); z |= np.isin(lab, np.flatnonzero(np.bincount(lab.ravel()) > 150 * q * q)) & (lab > 0)
    k = np.clip(cv2.GaussianBlur(nd.binary_erosion(z).astype(np.float32), (0, 0), .8), 0, 1)[..., None]; return Image.fromarray((a * (1 - k) + bg * k).round().clip(0, 255).astype(np.uint8))


def paper(im, far=34):
    """a master whose backdrop is too near a colour of the character (warm grey behind pale hair and a lilac sweater): it gets another quiet one, as far from all her colours as there is, because everything later tells her from the backdrop by its colour. -> (picture, the colour, or None where the old one is good)"""
    a = np.asarray(im.convert("RGB")).astype(np.float32); bg = np.median(a[:40].reshape(-1, 3), 0); d = np.abs(a - bg).max(-1); k = a.mean(-1) / bg.mean(); lab, _ = nd.label((d < 8) | (cv2.blur(d, (5, 5)) < 18) & (cv2.blur(np.abs(a - k[..., None] * bg).max(-1), (5, 5)) < 6)); n = np.bincount(lab[d < 8], minlength=lab.max() + 1); z = np.isin(lab, np.flatnonzero(n > 400)) & (lab > 0);      # (a little uneven where something was mended)
    p = a[::6, ::6][~nd.binary_dilation(z, iterations=4)[::6, ::6]]
    _, l, cen = cv2.kmeans(p, 16, None, (3, 30, .5), 2, cv2.KMEANS_PP_CENTERS); cen = cen[np.bincount(l.ravel(), minlength=16) > .004 * len(p)]; gap = lambda c: float(np.abs(cen - c).max(-1).min())
    if gap(bg) >= far: return im, None
    c = max((np.float32([x, y, v]) for x in range(150, 211, 6) for y in range(150, 211, 6) for v in range(150, 211, 6) if max(x, y, v) - min(x, y, v) <= 18 and v >= x), key=lambda c: min(gap(c), 60) - .15 * float(np.ptp(c)))
    ring = nd.binary_dilation(z, iterations=4) & ~z; w = np.where(z, 1, np.where(ring, (a / bg).min(-1).clip(0, 1), 0))[..., None]; w = np.where(ring[..., None] & (d[..., None] > 12) & (a.mean(-1, keepdims=True) > .97 * bg.mean()), 0, w)      # (a thin edge of ink takes its share of the new colour; a pale thing without a line keeps its own)
    return Image.fromarray((a + (c - np.where(z[..., None], a, bg)) * w).round().clip(0, 255).astype(np.uint8)), [int(v) for v in c]


def unshade(im):
    """a soft shadow under a thing that floats: it is the backdrop, only darker (never lighter: that is pale hair, where its outline has a gap), joined to it, and nowhere has an edge, so a flood that only takes small steps finds it"""
    o = np.asarray(im.convert("RGB")).copy(); a = cv2.GaussianBlur(o, (0, 0), 1.2); h, w = a.shape[:2]; m = np.zeros((h + 2, w + 2), np.uint8); bg = ground(o)
    for p in ((2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3)): cv2.floodFill(a.copy(), m, p, 0, (3, 3, 3), (3, 3, 3), 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY)
    k = a.mean(-1) / bg.mean(); z = (m[1:-1, 1:-1] > 0) & (k > .42) & (k < 1.04) & (np.abs(a - k[..., None] * bg).max(-1) < 7); g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY); K = np.ones((5, 5), np.uint8); z &= cv2.dilate(cv2.subtract(cv2.dilate(g, K), cv2.erode(g, K)), K) < 24      # (not along a thin line: that has an edge)
    o[cv2.morphologyEx(z.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0] = bg; return Image.fromarray(o)


def key(im):
    """transparency from a flat backdrop, for a picture that holds one part and nothing else: what is joined to the backdrop goes, and at the edge the backdrop's share is taken out of the colour. The edge of an inked part is its ink, however thin: between the backdrop and the
    first line everything is a mixture of those two, and behind the line everything is solid. Nothing is cut out of a drawing here"""
    a = np.asarray(flat(im.convert("RGB"))).astype(np.float32); q = max(1, min(a.shape[:2]) / 1152); bg = ground(a); d = np.abs(a - bg).max(-1); lab, _ = nd.label(d < 5); clear = np.isin(lab, np.flatnonzero(np.bincount(lab.ravel()) > 60 * q * q)) & (lab > 0)
    r = int(round(1.6 * q)) + 1; K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); peak = d >= .9 * cv2.dilate(d, K); peak &= ~clear; rim = clear.copy(); k3 = np.ones((3, 3), np.uint8)
    for _ in range(r + 1): rim |= (cv2.dilate(rim.astype(np.uint8), k3) > 0) & ~peak      # from the backdrop inwards, until the first line
    rim &= ~clear; i = nd.distance_transform_edt(~peak, return_distances=False, return_indices=True); F = a[i[0], i[1]]; v = F - bg; al = np.where(rim, ((a - bg) * v).sum(-1) / np.maximum((v * v).sum(-1), 1), np.where(clear, 0, 1)).clip(0, 1); return Image.fromarray(np.dstack([np.where((rim | clear)[..., None], F, a).clip(0, 255), al * 255]).round().astype(np.uint8), "RGBA")


def back(im, size):
    """the answer at the size of the reference, premultiplied so nothing bleeds"""
    if im.mode != "RGBA": return im.convert("RGB").resize(size, Image.LANCZOS)
    a = np.asarray(im).astype(np.float32); a[..., :3] *= a[..., 3:] / 255; a = cv2.resize(a, size, interpolation=cv2.INTER_LANCZOS4 if size[0] > im.width else cv2.INTER_AREA); al = a[..., 3:].clip(0, 255); return Image.fromarray(np.dstack([np.where(al > 1, a[..., :3] * 255 / np.maximum(al, 1), 0), al]).round().clip(0, 255).astype(np.uint8), "RGBA")


# -- back on the picture it came from ------------------------------------------------------------------------------------
def tone(a, m):
    """the colours of m again. Where a still shows what m shows, the two are compared: one smooth change for all colours, then a small one for every flat colour by itself -> (a, [off before, off after])"""
    f = max(1, round(max(a.shape[:2]) / 1100)); A, M = (cv2.resize(i, (a.shape[1] // f, a.shape[0] // f), interpolation=cv2.INTER_AREA).astype(np.float32) for i in (a, m)); g = lambda i: cv2.dilate(np.abs(cv2.Laplacian(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), cv2.CV_32F)), np.ones((3, 3))); same = (np.abs(A - M).max(-1) < 60) & (g(A) < 10) & (g(M) < 10)
    pa, pm = (np.abs(i - ground(i)).max(-1) < 10 for i in (A, M)); same &= pa == pm      # paper is compared with paper: where something went, or where legs were drawn on empty paper, the two have nothing to say to each other
    x, y = A[same], M[same]
    if len(x) < 2000: return a, None
    r = np.random.default_rng(1).permutation(len(x))[:60000]; x, y = x[r], y[r]; B = lambda v: np.c_[v / 255, (v / 255) ** 2, np.ones(len(v))]; k = np.ones(len(x)); off = lambda v: float(np.median(np.abs(v - y).max(-1)))
    for _ in range(6): W = np.sqrt(k)[:, None]; X = B(x) * W; C = np.linalg.solve(X.T @ X + 1e-5 * len(x) * np.diag([1, 1, 1, 1, 1, 1, 0]), X.T @ ((y - x) * W)); k = 1 / (1 + (np.abs(x + B(x) @ C - y).max(-1) / 8) ** 2)
    z = x + B(x) @ C; was, now = off(x), off(z)
    if now > .9 * was: return a, [round(was, 1), round(was, 1)]
    _, lab, cen = cv2.kmeans(z.astype(np.float32), 28, None, (3, 30, .5), 2, cv2.KMEANS_PP_CENTERS); lab = lab.ravel(); d = np.array([np.median((y - z)[lab == i], 0) if (lab == i).sum() > 60 else np.zeros(3) for i in range(len(cen))]); far = np.array([np.abs(np.median((z - x)[lab == i], 0)) if (lab == i).any() else np.zeros(3) for i in range(len(cen))]); d = np.clip(d, -14 - far, 14 + far)      # (a rare colour, one green streak on a girl in lilac, has no say in the smooth change: it may go all the way back)
    s = np.arange(0, 256, 8); L = np.stack(np.meshgrid(s, s, s, indexing="ij"), -1).reshape(-1, 3).astype(np.float32); v = L + (B(L) @ C).clip(-60, 60); w = np.exp(-((v[:, None] - cen[None]) ** 2).sum(-1) / 450); T = (v + (w[..., None] * d[None]).sum(1) / (w.sum(1, keepdims=True) + .15)).reshape(32, 32, 32, 3)      # one table for every colour
    i = a.astype(np.float32) / 8; j = np.floor(i).astype(int).clip(0, 30); t = i - j; o = np.zeros_like(i)
    for c in range(8): b = [(c >> n) & 1 for n in range(3)]; o += T[j[..., 0] + b[0], j[..., 1] + b[1], j[..., 2] + b[2]] * np.prod([t[..., n] if b[n] else 1 - t[..., n] for n in range(3)], 0)[..., None]
    return o.round().clip(0, 255).astype(np.uint8), [round(was, 1), round(now, 1)]


def tint(im, ref):
    """the colours of the first picture again, for a part that stands alone or a step that draws something new. Every flat colour by itself, and only where the places that show it in both pictures agree about the difference; where they do not, it was drawn elsewhere, and nothing is changed"""
    a = np.asarray(im).copy(); m = np.asarray(ref.convert("RGB")); solid = a[..., 3] > 250 if a.shape[-1] == 4 else np.ones(a.shape[:2], bool); f = max(1, round(max(a.shape[:2]) / 1100)); S = lambda i: cv2.resize(i, (a.shape[1] // f, a.shape[0] // f), interpolation=cv2.INTER_AREA).astype(np.float32); A, M = S(a[..., :3]), S(m); z = cv2.erode((S(solid.astype(np.uint8) * 255) > 250).astype(np.uint8), np.ones((3, 3))) > 0; g = lambda i: cv2.dilate(np.abs(cv2.Laplacian(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), cv2.CV_32F)), np.ones((3, 3)))
    if z.sum() < 300: return im
    p = A[z]; calm_ = (g(A) < 12) & (g(M) < 12) & z; _, _, cen = cv2.kmeans(p[np.random.default_rng(3).permutation(len(p))[:40000]], min(14, len(p) // 60), None, (3, 30, .5), 2, cv2.KMEANS_PP_CENTERS); lab = ((A[calm_][:, None] - cen[None]) ** 2).sum(-1).argmin(1); d = (M - A)[calm_]; off = np.zeros_like(cen)
    for i in range(len(cen)):
        e = d[lab == i]
        if len(e) > 60: v = np.median(e, 0); off[i] = v if np.median(np.abs(e - v).max(-1)) < 6 and np.abs(v).max() < 50 else 0
    if not off.any(): return im
    q = np.arange(0, 256, 8); L = np.stack(np.meshgrid(q, q, q, indexing="ij"), -1).reshape(-1, 3).astype(np.float32); w = np.exp(-((L[:, None] - cen[None]) ** 2).sum(-1) / 350); T = ((w[..., None] * off[None]).sum(1) / (w.sum(1, keepdims=True) + .1)).reshape(32, 32, 32, 3); i = np.clip(np.round(a[..., :3] / 8).astype(int), 0, 31); D = cv2.GaussianBlur(T[i[..., 0], i[..., 1], i[..., 2]].astype(np.float32), (0, 0), 1.0); a[..., :3] = np.where((a[..., 3:] if a.shape[-1] == 4 else 255) > 0, (a[..., :3] + D).clip(0, 255), 0).astype(np.uint8); return Image.fromarray(a)


def threads(im):
    """a solid thing has no threads: a line that runs out of it into the empty is left over from what was taken away"""
    a = np.asarray(im).copy(); al = (a[..., 3] > 60).astype(np.uint8); r = max(3, round(min(al.shape) / 260)); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); core = cv2.dilate(cv2.morphologyEx(al, cv2.MORPH_OPEN, k), k); lab, _ = nd.label((al > 0) & (core == 0)); n = np.bincount(lab.ravel()); a[np.isin(lab, np.flatnonzero(n > 8 * r * r)) & (lab > 0)] = 0; return Image.fromarray(a, "RGBA")


def seen(im, ref, bare=None, blank=None):
    """for a part on which nothing lies: all of it shows in the picture it came from. What does not (the inside of the hair, drawn where the face was) is no part of it. bare: the same picture without the part; where the two are the same (lashes, the line of the jaw) it is not there either. blank: the bare one without eyes and brows; where a brow or a lash is drawn over the hair, the hair goes on under it"""
    a = np.asarray(im).copy(); H, W = a.shape[:2]; f = max(1, round(max(H, W) / 1560)); S = lambda i: cv2.GaussianBlur(cv2.resize(i, (W // f, H // f), interpolation=cv2.INTER_AREA), (0, 0), .8).astype(np.int16); al = cv2.resize(a[..., 3], (W // f, H // f), interpolation=cv2.INTER_AREA) > 128; A, M = S(a[..., :3]), S(np.asarray(ref.convert("RGB").resize((W, H)) if ref.size != (W, H) else ref.convert("RGB"))); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    def off(x, y): return np.min([np.abs(x - np.roll(y, (dy, dx), (0, 1))).max(-1) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)], 0)
    same = al & (off(A, M) < 30)
    if bare is not None: B = S(np.asarray(bare.convert("RGB"))); over = cv2.morphologyEx((off(M, B) > 22).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); same &= cv2.morphologyEx(over, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0      # (wide enough for a lash that a lock crosses)
    same = nd.uniform_filter(same.astype(np.float32), 5) > .5; same = cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0; gone = al & ~same; lab, _ = nd.label(gone); n = np.bincount(lab.ravel()); gone = np.isin(lab, np.flatnonzero(n > 4e-4 * al.size)) & (lab > 0)      # small differences are drawing, not inside
    if bare is not None and blank is not None and gone.any():
        over = cv2.dilate((off(B, S(np.asarray(blank.convert("RGB")))) > 22).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; kept = al & ~gone; lab, n = nd.label(gone)
        for i, b in enumerate(nd.find_objects(lab), 1):
            b = tuple(slice(max(q.start - 2, 0), q.stop + 2) for q in b); z = lab[b] == i; ring = nd.binary_dilation(z, iterations=2) & ~z
            if over[b][z].mean() > .5 and kept[b][ring].mean() > .4: gone[b] &= ~z
    paper = ground(M); lit = A.mean(-1) / max(paper.mean(), 1); gap = al & (cv2.erode(((np.abs(M - paper).max(-1) < 9) | (off(M, B) <= 22 if bare is not None else False)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (np.abs(A - lit[..., None] * paper).max(-1) < 9) & (lit < 1.04) & (lit > .7); lab, _ = nd.label(gap); gone |= np.isin(lab, np.flatnonzero(np.bincount(lab.ravel()) > 25)) & (lab > 0)      # the backdrop in a loop of hair, where this picture has shaded it
    if not gone.any(): return im
    rest = al & ~gone; lab, _ = nd.label(rest); n = np.bincount(lab.ravel()); n[0] = 0; gone |= np.isin(lab, np.flatnonzero(n < 1.2e-4 * al.size)) & (lab > 0); z = np.clip((cv2.resize(cv2.GaussianBlur(gone.astype(np.float32), (0, 0), .9), (W, H), interpolation=cv2.INTER_CUBIC) - .5) * 5 + .5, 0, 1); a[..., 3] = (a[..., 3] * (1 - z)).astype(np.uint8); a[a[..., 3] == 0] = 0; return Image.fromarray(a, "RGBA")


def lowlid(im, white):
    """a lower lash line is ink in the lower half of the eye. Small models leave the whole frame of the eye standing, and the blush under it; the upper part would stay in the air when the lid comes down"""
    a = np.asarray(im).copy(); w = np.asarray(white)[..., 3] > 128; xs = np.flatnonzero(w.any(0)); l = a[..., :3].astype(np.float32) @ np.float32([.3, .59, .11])
    if len(xs) < 20 or w.shape != a.shape[:2]: return im
    mid = (xs[0] + xs[-1]) // 2; y = np.arange(a.shape[0], dtype=np.float32); k = np.zeros(a.shape[:2], np.float32)
    for s in (np.s_[:, :mid], np.s_[:, mid:]):
        ys = np.flatnonzero(w[s].any(1))
        if len(ys): t, h = ys[0], max(ys[-1] - ys[0], 1); k[s] = (np.clip(((y - t) / h - .36) / .14, 0, 1) * (y < t + 1.85 * h))[:, None]
    ink = a[..., 3] > 60; dark = np.percentile(l[ink], 30) if ink.any() else 0; lab, n = nd.label(ink); m = nd.median(l, lab, range(1, n + 1)) if n else []; pale = np.isin(lab, [i + 1 for i, v in enumerate(m) if v > dark + 70]) ; a[..., 3] = (a[..., 3] * k * ~nd.binary_dilation(pale, iterations=2)).astype(np.uint8);
    for s in (np.s_[:, :mid], np.s_[:, mid:]):                                             # the inner end of the upper lash, hanging by itself: it never comes down to the lower lid
        ys = np.flatnonzero(w[s].any(1)); lab, n = nd.label(a[s][..., 3] > 40)
        for i, b in enumerate(nd.find_objects(lab) if len(ys) else [], 1):
            if b[0].stop < ys[0] + .82 * (ys[-1] - ys[0]): a[s][b][lab[b] == i] = 0
    a[a[..., 3] == 0] = 0; return Image.fromarray(a, "RGBA")


def gaze(im, face, bare):
    """both irises laid back where she looks from: a model that draws the covered part of an iris likes to put it in the middle of the eye. face: the enlarged face; bare: the same one without irises, so what differs between the two is what was seen of each -> (picture, [[dx, dy, size] of each])"""
    a = np.asarray(im); H, W = a.shape[:2]; f = max(1, round(W / 512)); S = lambda i: cv2.resize(i, (W // f, H // f), interpolation=cv2.INTER_AREA).astype(np.float32); F, B = (S(np.asarray(i.convert("RGB").resize((W, H)))) for i in (face, bare)); out = np.zeros_like(a); moved = []
    see = cv2.morphologyEx((np.abs(F - B).max(-1) > 40).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); lab, n = nd.label(cv2.morphologyEx(see, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))); size = np.bincount(lab.ravel(), minlength=n + 1); size[0] = 0; L, k = nd.label(a[..., 3] > 100); big = np.bincount(L.ravel(), minlength=k + 1); big[0] = 0
    if n < 2 or k < 2: return im, None
    V = sorted(np.argsort(size)[-2:], key=lambda i: nd.center_of_mass(lab == i)[1]); P = sorted(np.argsort(big)[-2:], key=lambda i: nd.center_of_mass(L == i)[1])
    for v, q in zip(V, P):
        m = lab == v; ink = B.mean(-1) < 70; y, x = np.nonzero(m); r = 16; y0, y1, x0, x1 = max(y.min() - r, 0), y.max() + r, max(x.min() - r, 0), x.max() + r; one = np.where((nd.binary_dilation(L == q, iterations=4))[..., None], a, 0); low = S(one); cy, cx = nd.center_of_mass(low[..., 3]); t = m[y0:y1, x0:x1]; free = ~ink[y0:y1, x0:x1]; T = F[y0:y1, x0:x1]; best = (1e9, 0, 0, 1)
        for z in (.52, .56, .6, .64, .68, .72, .76, .8, .84, .88, .92, .96, 1, 1.04):
            for dy in range(-16, 17):
                for dx in range(-14, 15):
                    w = cv2.warpAffine(low, np.float32([[z, 0, cx + dx - z * cx - x0], [0, z, cy + dy - z * cy - y0]]), (x1 - x0, y1 - y0)); on = w[..., 3] > 128; c = float(((on ^ t) & free).sum() + 1.5 * (np.abs(w[..., :3] - T).max(-1) / 255 * (on & t)).sum()) + .02 * (abs(dx) + abs(dy))
                    if c < best[0]: best = (c, dx, dy, z)
        _, dx, dy, z = best; pre = one.astype(np.float32); pre[..., :3] *= pre[..., 3:] / 255; X, Y = cx * f, cy * f; w = cv2.warpAffine(pre, np.float32([[z, 0, X + dx * f - z * X], [0, z, Y + dy * f - z * Y]]), (W, H), flags=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR); al = w[..., 3:]; w = np.dstack([np.where(al > 1, w[..., :3] * 255 / np.maximum(al, 1), 0), al]).clip(0, 255).astype(np.uint8); out = np.where(w[..., 3:] > out[..., 3:], w, out); moved.append([dx * f, dy * f, z])
    return Image.fromarray(out, "RGBA"), moved


def jaw(im, bald):
    """the line of the jaw as it was: lifting the head off its neck draws it a little anew, but the picture before has it, closed. The face is filled up to its ink, the line is taken with it, and below the ears that is the head. -> (picture, share of the rows that changed or None where the face is not closed there)"""
    a = np.asarray(im).copy(); b = np.asarray(bald.convert("RGB").resize(im.size) if bald.size != im.size else bald.convert("RGB")); al = a[..., 3] > 128; ys, xs = np.nonzero(al); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); cx = (x0 + x1) // 2; g = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY); skin = np.median(b[y0 + (y1 - y0) // 4:y0 + (y1 - y0) // 2, cx - 60:cx + 60].reshape(-1, 3), 0)
    ink = g < .55 * float(skin @ [.299, .587, .114]); lab, _ = nd.label(~ink); i = lab[y0 + (y1 - y0) // 3, cx]; face = nd.binary_fill_holes(lab == i) if i else np.zeros_like(al)
    if not .55 * al.sum() < face.sum() < 1.08 * al.sum(): return im, None                  # it runs out somewhere, or is cut in two
    rim = nd.binary_dilation(face) & ~face; low = rim.copy(); low[:y0 + int(.75 * (y1 - y0))] = False; wide = 2 * nd.maximum_filter(nd.distance_transform_edt(ink), 25)[low]
    if not len(wide): return im, None
    t = float(np.percentile(wide, 35)); far = nd.distance_transform_edt(~face); n = face.sum(1); r = np.arange(y0 + int(.5 * (y1 - y0)), y0 + int(.9 * (y1 - y0))); q = max(6, (y1 - y0) // 120); drop = np.maximum(n[r - q] - n[r + q], 0) / np.maximum(n[r], 1); e = r[int(drop.argmax())] if drop.max() > .05 else y0 + int(.6 * (y1 - y0)); top = int(e + q + t)      # (below the lobes of the ears the face grows narrower all at once)
    line = np.clip(t + .5 - far, 0, 1); dark = np.median(b[ink & (far > 2) & (far < .7 * t) & (np.arange(a.shape[0])[:, None] > top)], 0); col = np.where(face[..., None], b, dark); k = np.clip((np.arange(a.shape[0]) - top) / 14, 0, 1)[:, None]; new = np.where(face, 1, line) * 255      # the line gets one width: where the ink of the neck runs into it, it has none of its own
    a[..., :3] = np.where((k > 0)[..., None] & (new > 0)[..., None], a[..., :3] * (1 - k[..., None]) * (a[..., 3:] > 0) + col * np.where(a[..., 3:] > 0, k[..., None], 1), a[..., :3]).round().astype(np.uint8); a[..., 3] = (new * k + a[..., 3] * (1 - k)).round().astype(np.uint8); a[a[..., 3] == 0] = 0; return Image.fromarray(a, "RGBA"), round(float((y1 - top) / (y1 - y0)), 2)


def apart(im, others):
    """a fine thing (the fold of a lid) that came with its neighbours: what the other parts have already goes, and so do the crumbs"""
    a = np.asarray(im).copy(); z = np.zeros(a.shape[:2], bool); q = max(1, round(a.shape[1] / 1024))
    for o in others: z |= np.asarray(o.resize(im.size) if o.size != im.size else o)[..., 3] > 60
    a[cv2.dilate(z.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8 * q + 1, 8 * q + 1))) > 0] = 0; a[(a[..., 3] > 0) & (a[..., :3].mean(-1) > 150)] = 0; lab, _ = nd.label(a[..., 3] > 40, np.ones((3, 3))); n = np.bincount(lab.ravel()); n[0] = 0; a[~np.isin(lab, np.flatnonzero(n > max(90 * q * q, .12 * n.max())))] = 0; return Image.fromarray(a, "RGBA")


def noink(im):
    """an eye white has no outline of its own: the lashes are that. Ink round it would stay standing when the lid comes down"""
    a = np.asarray(im).copy(); z = a[..., 3] > 100; l = a[..., :3].astype(np.float32) @ np.float32([.3, .59, .11])
    if z.sum() < 200: return im
    m = float(np.median(l[z & (l > 90)])) if (z & (l > 90)).any() else 255; lab, _ = nd.label(z & (l > .55 * m)); n = np.bincount(lab.ravel()); n[0] = 0; keep = nd.binary_fill_holes(np.isin(lab, np.flatnonzero(n > .12 * n.max()))); soft = np.clip(cv2.GaussianBlur(nd.binary_dilation(keep, iterations=1).astype(np.float32), (0, 0), 1.2) * 1.6 - .3, 0, 1); i = nd.distance_transform_edt(~(keep & (l > .55 * m)), return_distances=False, return_indices=True); c = a[i[0], i[1], :3]; a[..., :3] = np.where((keep & (l > .55 * m))[..., None], a[..., :3], c); a[..., 3] = np.minimum(np.where(keep, 255, a[..., 3]), soft * 255).astype(np.uint8); a[a[..., 3] == 0] = 0; return Image.fromarray(a, "RGBA")


def unveil(im):
    """an even veil of the old skin over everything, with the part solid in it: the transparency is levelled until the veil is gone"""
    a = np.asarray(im).copy(); al = a[..., 3].astype(np.float32); v = float(np.percentile(al[al < 200], 70)) if (al < 200).any() else 0
    if v > 6: a[..., 3] = ((al - v - 14) * 255 / (241 - v)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(a, "RGBA")


def haze(im):
    """how much of the picture is neither there nor gone, away from any line: the soft rim of a thin lash is no veil"""
    al = np.asarray(im.getchannel("A")); return float(((al > 12) & (al < 200) & (cv2.distanceTransform((al < 200).astype(np.uint8), cv2.DIST_L2, 5) > .004 * max(al.shape))).mean())


def probe(a, al, m):
    """how badly a picture fits on another at a given place and size: cost(s, dx, dy), 0 to 70, over points on its lines, on a small copy. A pixel that does not fit costs no more than a limit, so what is gone does not vote. -> cost, the middle of the points, the size of the copy, its factor; or None: too few lines"""
    H, W = al.shape; f = max(1, round(max(H, W) / 420)); A, M = (cv2.resize(i, (W // f, H // f), interpolation=cv2.INTER_AREA).astype(np.int16) for i in (a, m)); z = cv2.resize(al, (W // f, H // f), interpolation=cv2.INTER_AREA) > 200; h, w = z.shape; q = np.argwhere(z & (np.abs(cv2.Laplacian(A.astype(np.float32), cv2.CV_32F)).max(-1) > 25))
    if len(q) < 150: return None
    q = q[np.random.default_rng(2).permutation(len(q))[:900]]; c = A[q[:, 0], q[:, 1]]; mid = q.mean(0)
    def cost(s, dx, dy): y, x = np.round((q - mid) * s + mid + [dy, dx]).astype(int).T; ok = (y >= 0) & (y < h) & (x >= 0) & (x < w); return float(np.where(ok, np.minimum(np.abs(M[y.clip(0, h - 1), x.clip(0, w - 1)] - c).max(-1), 70), 70).mean())
    return cost, mid, (h, w), f


def slip(a, al, m, far=.09, sizes=(.85, .9, .94, .97, 1, 1.03, 1.06, 1.1, 1.15)):
    """where a picture belongs that slipped as a whole or came back at another size: x -> s x + tx, y -> s y + ty, or None where it lies as it should"""
    if not (p := probe(a, al, m)): return None
    cost, mid, (h, w), f = p; r = int(far * max(h, w)); here = cost(1, 0, 0); v, s, dx, dy = min((cost(s, x, y) + 15 * abs(s - 1), s, x, y) for s in sizes for y in range(-r, r + 1, 2) for x in range(-r, r + 1, 2))
    if v > .8 * here: return None
    v, s, dx, dy = min((cost(s_, x, y), s_, x, y) for s_ in np.arange(s - .02, s + .021, .005) for y in np.arange(dy - 2, dy + 2.1, .5) for x in np.arange(dx - 2, dx + 2.1, .5)); return float(s), float((mid[1] * (1 - s) + dx) * f), float((mid[0] * (1 - s) + dy) * f)


def lines(a, al, m):
    """how far the lines of a lie from the nearest line of m: (the 75th percentile, how far apart the lines of m stand within a), in pixels. Patches slide along a long smooth outline without a price, this does not; where lines stand close it sees nothing, there is always another one near"""
    f = max(1, round(max(al.shape) / 1800)); S = lambda i: cv2.resize(i, (al.shape[1] // f, al.shape[0] // f), interpolation=cv2.INTER_AREA); E = lambda i: cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(S(i), cv2.COLOR_RGB2GRAY), (0, 0), 1.2), 40, 110) > 0; z = S(al) > 200; e = E(a) & cv2.dilate(z.astype(np.uint8), np.ones((5, 5))).astype(bool); d = cv2.distanceTransform((~E(m)).astype(np.uint8), cv2.DIST_L2, 5)
    return (float(np.percentile(np.minimum(d[e], 40), 75) * f), float(np.median(d[z]) * f)) if e.sum() > 200 else (99.0, 0.0)


def onto(im, ref):
    """the answer laid back on the picture it came from, as far as both show the same: a slip of the whole, then a shift and a scale through kirie's own drift, then the colours. -> (picture, what was found). off: what is left, in pixels; large where the drawing was bent or drawn anew. misfit: the same over all its lines, 0 to 1, for pictures too dark or too plain to measure"""
    from .cels import drift
    a = np.asarray(im.convert("RGB")); m = np.asarray(ref.convert("RGB")); bg = ground(a); al = np.where(np.abs(a.astype(int) - bg).max(-1) > 12, 255, 0).astype(np.uint8); size = (a.shape[1], a.shape[0]); info = {}
    if (s := slip(a, al, m)): T = np.float32([[s[0], 0, s[1]], [0, s[0], s[2]]]); a = cv2.warpAffine(a, T, size, flags=cv2.INTER_CUBIC, borderValue=tuple(float(v) for v in bg)); al = cv2.warpAffine(al, T, size); info["slipped"] = [round(v, 3) for v in s]
    d = np.array(drift(np.dstack([a, al]), m, cells=12)).reshape(-1, 5); info["regions"] = len(d)
    if len(d) >= 4:
        x, y, u, v = d[:, 0], d[:, 1], d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]; k = np.ones(len(d))
        for _ in range(12): W = np.sqrt(k); (sx, tx), (sy, ty) = (np.linalg.lstsq(np.c_[p, np.ones_like(p)] * W[:, None], q * W, rcond=None)[0] for p, q in ((x, u), (y, v))); r = np.hypot(sx * x + tx - u, sy * y + ty - v); k = 1 / (1 + (r / 1.5) ** 2)      # regions that disagree lose their vote
        info["before"] = round(float(np.percentile(np.hypot(d[:, 2], d[:, 3]), 80)), 2)
        if max(abs(sx - 1), abs(sy - 1)) <= .03: a = cv2.warpAffine(a, np.float32([[sx, 0, tx], [0, sy, ty]]), size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); info["off"] = round(float(np.percentile(r, 80)), 2)
    near, apart = lines(a, al, m)
    if apart > 20 and near < info.get("off", 99): info["off"] = round(near, 2)
    a, info["colour"] = tone(a, m); info["misfit"] = round(p[0](1, 0, 0) / 70, 2) if (p := probe(a, al, m)) else 1; return Image.fromarray(a), info


# -- one picture ---------------------------------------------------------------------------------------------------------
def paint(server, model, prompt, refs, mp=1.77, seed=0, files=None, alpha=None, raw=None):
    """one request, answered at the size of the first reference. alpha: None (a whole picture), "own" (the model's) or "key" (from the flat backdrop)"""
    f = {**FILES[model], **(files or {})}; R = [Image.open(r).convert("RGB") for r in refs]; size = R[0].size; w, h = fit(*size, mp); g = globals()[model](f, [upload(server, flat(im.resize(fit(*im.size, mp), Image.LANCZOS))) for im in R], w, h, prompt, seed); g |= dict(d=node("VAEDecode", samples=["s", 0], vae=["v", 0]), o=node("SaveImage", images=["d", 0], filename_prefix="kirie/p")); im = run(server, g)
    if raw: im.save(raw)
    im = calm(im, R[0])
    if alpha == "own" and (im.mode != "RGBA" or (np.asarray(im)[..., 3] > 200).mean() > .9): im = key(unshade(im.convert("RGB")))      # it put the part on a flat backdrop instead
    elif alpha == "own": im = unveil(im)
    return back(key(im) if alpha == "key" else im if alpha and im.mode == "RGBA" else flat(im.convert("RGB")), size)



def room(im, size, share=.92):
    """a drawing on a larger sheet of its own backdrop, standing on the lower edge: space above and beside it"""
    a = np.asarray(im.convert("RGB")); t = a.shape[0] // 3; bg = tuple(int(x) for x in np.median(np.concatenate([a[:t, :12].reshape(-1, 3), a[:t, -12:].reshape(-1, 3)]), 0)); w = round(size[0] * share); h = round(im.height * w / im.width)
    o = Image.new("RGB", size, bg); o.paste(im.convert("RGB").resize((w, h), Image.LANCZOS), ((size[0] - w) // 2, size[1] - h)); return o


def enlarge(server, im, up, size):
    """a small clean drawing at working size, by a network that knows line art"""
    if up: im = run(server, dict(i=node("LoadImage", image=upload(server, im.convert("RGB"))), m=node("UpscaleModelLoader", model_name=up), u=node("ImageUpscaleWithModel", upscale_model=["m", 0], image=["i", 0]), o=node("SaveImage", images=["u", 0], filename_prefix="kirie/m")))
    return flat(im.convert("RGB").resize(size, Image.LANCZOS))


def first(server, tags, ref, seed=0, files=None, size=(3504, 4672)):
    """the first drawing, in two passes. The model always draws up to the upper edge and cuts off what is there; so the drawing is put on a larger sheet and drawn again, which finishes what was cut and
    gives it twice the pixels. Then it is enlarged by a network that knows line art"""
    f = {**FILES["anima"], **(files or {})}; n = upload(server, Image.open(ref).convert("RGB")); end = dict(d=node("VAEDecode", samples=["s", 0], vae=["v", 0]), o=node("SaveImage", images=["d", 0], filename_prefix="kirie/m"))
    a = run(server, anima(f, [n], 896, 1184, tags, seed) | end); b = run(server, anima(f, [n], 1056, 1408, tags, seed, upload(server, room(a, (1056, 1408))), .7) | end)
    return enlarge(server, b, f.get("up"), size)


if __name__ == "__main__":                                                                 # by hand, with the servers and file names of the first painter of this kind: python -m kirie.comfy --model klein3 --out x.png "Make her completely bald ..." master.png
    from .painter import config
    c = next((s for s in config().get("painter", {}).values() if s.get("kind") == "comfy"), {}); p = argparse.ArgumentParser(); a = p.add_argument; a("prompt", help="the request, or a .txt file with it"); a("refs", nargs="+"); a("--server"); a("--model", default="klein3", choices=FILES); a("--out", required=True); a("--mp", type=float, default=1.77); a("--seed", type=int, default=0); a("--alpha", choices=("own", "key")); o = p.parse_args()
    M = [m if isinstance(m, dict) else dict(url=m) for m in c.get("servers", ["http://127.0.0.1:8188"])]; m = next((m for m in M if m["url"] == o.server), None) or (dict(url=o.server) if o.server else next((m for m in M if o.model in m.get("models", ("klein3", "qwen21"))), M[0]))
    paint(m["url"], o.model, pathlib.Path(o.prompt).read_text() if o.prompt.endswith(".txt") else o.prompt, o.refs, o.mp, o.seed, {**c.get("files", {}).get(o.model, {}), **m.get("files", {}).get(o.model, {})}, o.alpha).save(o.out)
