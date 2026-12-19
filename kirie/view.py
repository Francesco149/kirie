"""kirie view: the exported model in a page: pointer, camera, microphone, expressions, sliders. Nothing leaves the machine."""
import http.server, json, pathlib, webbrowser
from .cast import ROOT
from .model import TOOL

LIB = TOOL / "node_modules/mochi2d/dist/lib"


def serve(cast, port=8641, show=True):
    ex = cast.run / "model/export"; m3 = next(ex.glob("*.model3.json")); j = json.loads(m3.read_text()); from .look import Shot
    info = json.dumps(dict(name=cast.t.get("name", cast.name), model=f"/model/{m3.name}", expressions=[e["Name"] for e in j["FileReferences"].get("Expressions", [])], params=Shot(m3, [{}]).j["params"]))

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
