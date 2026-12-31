"""Local HTTP server for the LoDoPaB-CT Reconstruction Lab static viewer."""
import argparse
import functools
import http.server
import os
import socketserver


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml",
        ".gz": "application/octet-stream",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


class ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = os.name != "nt"  # on Windows it would let two servers share one port
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=4330)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    dist = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist")
    handler = functools.partial(NoCacheHandler, directory=dist)
    with ReusableTCPServer((args.host, args.port), handler) as httpd:
        print(f"LoDoPaB-CT Reconstruction Lab running at http://{args.host}:{args.port}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
