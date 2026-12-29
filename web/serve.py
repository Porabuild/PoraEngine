#!/usr/bin/env python3
"""Local dev server for Pora Engine Browser WebGPU target with COOP/COEP headers."""
import http.server
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765


class PoraWebHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def guess_type(self, path):
        if path.endswith(".wasm"):
            return "application/wasm"
        if path.endswith(".wgsl"):
            return "text/plain; charset=utf-8"
        return super().guess_type(path)


if __name__ == "__main__":
    print(f"Pora Engine WebGPU dev server: http://127.0.0.1:{PORT}/web/")
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), PoraWebHandler).serve_forever()
