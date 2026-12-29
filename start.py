"""Start the PXL Restore mixer on loopback. Keep the terminal open while listening."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import webbrowser
from session import Session

ROOT = Path(__file__).resolve().parent / "dist"


class Mixer(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self.send_error(403)
            return
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            self.send_error(403)
            return
        src = self.server.source
        media = "application/octet-stream"
        if self.path in ("/", "/index.html"):
            data, media = (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8"
        elif self.path == "/engine09.js":
            data, media = (ROOT / "engine09.js").read_bytes(), "text/javascript"
        elif self.path == "/session.js":
            data = ("const info=" + json.dumps(src.info, allow_nan=False)).encode()
            media = "text/javascript"
        elif match := re.fullmatch(r"/packet/([0-9]{1,6})", self.path):
            try:
                data = src.packet(int(match[1]))
            except IndexError:
                self.send_error(404)
                return
        elif src.archive and (match := re.fullmatch(r"/trial/([0-3])", self.path)):
            data = src.archive.read(src.fixtures[int(match[1])])
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; worker-src 'self'; frame-ancestors 'none'; connect-src 'self'")
        self.end_headers()
        if self.command == "GET":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    do_HEAD = do_GET

    def log_message(self, fmt, *args):
        if len(args) > 1 and not str(args[1]).startswith("2"):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="48 kHz WAV or trusted original V09 ZIP")
    parser.add_argument("--layers", type=Path, help="Local directory of V07, H08 and V08 WAVs")
    parser.add_argument("--stems", type=Path, help="Open a previously rendered 48 kHz boom/lav stem folder")
    parser.add_argument("--list-tracks", action="store_true", help="Show file and recorder channel numbers, then exit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pair", nargs=2, metavar=("BOOM", "LAV"), help="Calibrate and render a boom/lav pair")
    mode.add_argument("--trio", nargs=3, metavar=("BOOM", "LAV_A", "LAV_B"), help="Render V06–V08 and open the layers")
    mode.add_argument("--lavs", nargs=2, metavar=("LAV_A", "LAV_B"), help="Render a two-lav V06 mix")
    for key in ["speech", "background", "region"]:
        parser.add_argument("--" + key, type=float, nargs=2, metavar=("START_SEC", "END_SEC"))
    parser.add_argument("--out", type=Path, help="New folder for local polyWAV renders")
    parser.add_argument("--no-browser", action="store_true", help="Print the local address only")
    args = parser.parse_args()
    if sum(value is not None for value in (args.source, args.layers, args.stems)) > 1:
        parser.error("Choose a single input")
    if not args.pair and (args.speech or args.background or args.region):
        parser.error("--speech, --background and --region apply only to --pair")
    render = args.pair or args.trio or args.lavs
    if render and (not args.source or not args.out):
        parser.error("Choose a source polyWAV and a new --out directory")
    if args.out and not render:
        parser.error("Choose --pair, --trio or --lavs")
    try:
        if args.list_tracks:
            if not args.source or render:
                parser.error("Use --list-tracks with just a source WAV")
            from bench.preview import describe
            describe(args.source)
            return
        if args.pair:
            if not args.speech or not args.background:
                parser.error("--pair needs --speech START END and --background START END in seconds")
            from bench.preview import render as separate
            gain = separate(args.source, None, args.pair, args.speech, args.background,
                            args.out, args.region, progress=True)
            print(f"Rendered 48 kHz stems. Shared gain {gain:.6f}.")
            source = Session(stems=args.out)
        elif args.trio or args.lavs:
            if args.out.exists():
                parser.error("Choose a fresh --out directory")
            mix = args.out / "mix.wav"
            cmd = [sys.executable, str(ROOT.parent / "research/boom/restore.py"),
                   str(args.source), str(mix), "--channels", *render]
            if args.trio:
                cmd.extend(["--layers", str(args.out / "layers")])
            subprocess.run(cmd, check=True)
            source = Session(layers=args.out / "layers") if args.trio else Session(mix)
        else:
            source = Session(args.source, args.layers, args.stems)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as e:
        parser.error(str(e))
    with ThreadingHTTPServer(("127.0.0.1", 0), Mixer) as server:
        server.source = source
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"PXL Restore V09    {url}\nKeep this window open. Press Ctrl-C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
