"""kirie view: the exported model in a page: pointer, camera, microphone, expressions, sliders. Nothing leaves the machine."""
import http.server, json, pathlib, webbrowser
from .cast import ROOT
from .model import TOOL

LIB = TOOL / "node_modules/mochi2d/dist/lib"


def serve(cast, port=8641, show=True):
    ex = cast.run / "model/export"; m3 = next(ex.glob("*.model3.json")); j = json.loads(m3.read_text()); from .look import Shot
    S = Shot(m3, [{}]); h = json.loads((cast.run / "face.json").read_text())["head"]; R = h["R"]; x0, y0, x1, y1 = S.full; W, H = x1 - x0, y1 - y0; box = lambda top, low: [(h["cx"] - x0) / W, ((top + low) / 2 - y0) / H, (low - top) / H]      # middle and height of a frame, as shares of the model
    frames = dict(Half=box(h["crown"] - .95 * R, h["chin"] + 5.0 * R), Face=box(h["crown"] - .8 * R, h["chin"] + .9 * R)) if H > 1.2 * S.H else dict(Face=box(h["crown"] - .8 * R, h["chin"] + .9 * R))
    parts = json.loads((cast.run / "model/parts.json").read_text()); info = json.dumps(dict(name=cast.t.get("name", cast.name), model=f"/model/{m3.name}", size=[W, H], head=[(h["cx"] - x0) / W, (h["chin"] - .55 * R - y0) / H], frames=frames, start="Half" if H > 1.2 * S.H else "All", expressions=[e["Name"] for e in j["FileReferences"].get("Expressions", []) if not e["Name"].startswith(("pose_", "hand_"))], hanging={s: {h: o["param"] for h, o in q["hands"].items() if h != q["hand"]} for s, q in parts.get("hanging", {}).items()}, arms=[dict(name=n, param=q["param"], side=q["side"], both=bool(q.get("both")), hand=q["hand"], hands={h: o["param"] for h, o in q["hands"].items() if h != q["hand"]}) for n, q in parts.get("arms", {}).items() if not (q.get("both") and q["side"] == "l")], params=S.j["params"]))

    class H(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, p):
            p = p.split("?")[0].split("#")[0]
            for a, d in (("/lib/", LIB), ("/model/", ex), ("/", ROOT / "web")):
                if p.startswith(a):
                    f = (d / p[len(a):].lstrip("/")).resolve(); f = f / "index.html" if f == d.resolve() else f; return str(f) if str(f).startswith(str(d.resolve())) else "/nonexistent"
        def do_GET(self):
            if self.path == "/model.json": b = info.encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
            super().do_GET()
        def end_headers(self): self.send_header("Cache-Control", "no-store"); super().end_headers()
        def log_message(self, *a): pass
    H.extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".mjs": "text/javascript", ".moc3": "application/octet-stream"}
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), H) as s:
        u = f"http://127.0.0.1:{port}/"; print(f"{u}  (Ctrl+C stops it)"); show and webbrowser.open(u); s.serve_forever()
