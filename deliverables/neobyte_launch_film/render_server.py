"""Serve the NeoByte launch-film renderer and receive its local export."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parent
BRAND = ROOT.parent.parent / "frontend" / "public" / "brand"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route = unquote(self.path.split("?", 1)[0])
        if route in ("/", "/index.html"):
            path, content_type = ROOT / "index.html", "text/html; charset=utf-8"
        elif route.startswith("/brand/"):
            name = Path(route).name
            path, content_type = BRAND / name, "image/png"
        else:
            self.send_error(404)
            return
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path not in ("/save", "/save-thumbnail"):
            self.send_error(404)
            return
        if self.path == "/save-thumbnail":
            target = ROOT / "NeoByte_Promotional_Thumbnail.png"
        else:
            suffix = ".mp4" if self.headers.get("X-Render-Format") == "mp4" else ".webm"
            target = ROOT / ("NeoByte_Your_Campus_Reimagined" + suffix)
        payload = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        target.write_bytes(payload)
        body = f"Saved {target.name} ({len(payload):,} bytes)".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        print(body.decode(), flush=True)

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith("5"):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    print("NeoByte film renderer at http://127.0.0.1:8765", flush=True)
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
