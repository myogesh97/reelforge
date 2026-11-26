#!/usr/bin/env python3
"""Local viewer: serves the project root and an /api/runs listing. Usage: python3 viewer/serve.py [port]"""
import json, sys, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def do_GET(self):
        if self.path.startswith("/api/runs"):
            runs = []
            for d in sorted((ROOT / "output").glob("*/"), key=lambda p: p.stat().st_mtime, reverse=True):
                vids = sorted((d / "renders").glob("*.mp4")) if (d / "renders").exists() else []
                if not vids:
                    continue
                rep = {}
                if (d / "report.json").exists():
                    try:
                        rep = json.loads((d / "report.json").read_text()).get("reels", {})
                    except Exception:
                        pass
                runs.append({"name": d.name, "reels": [{"name": v.stem, "url": f"/output/{d.name}/renders/{v.name}",
                                                        "stats": rep.get(v.stem, {})} for v in vids]})
            body = json.dumps(runs).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        if self.path in ("/", "/index.html"):
            self.path = "/viewer/index.html"
        return super().do_GET()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"ReelForge viewer on http://127.0.0.1:{port}  (Ctrl+C to stop)")
    webbrowser.open(f"http://127.0.0.1:{port}")
    srv.serve_forever()
