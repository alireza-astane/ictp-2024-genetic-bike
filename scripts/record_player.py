"""Record the web player as an animated GIF/MP4 (used for the README).

    python scripts/record_player.py --theme light --out docs/assets/player_light
    python scripts/record_player.py --theme dark  --out docs/assets/player_dark

Serves docs/player locally, takes headless-Chrome screenshots of the player at
evenly spaced simulation times (via its ``?t=`` URL parameter) and assembles
them with ffmpeg.  Needs Google Chrome/Chromium and ffmpeg on the PATH.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find(*names: str) -> str:
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    raise SystemExit(f"none of {names} found on PATH")


def serve(directory: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    handler.log_message = lambda *a, **k: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def shoot(chrome: str, url: str, path: Path, size: tuple[int, int]) -> None:
    subprocess.run(
        [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
         f"--window-size={size[0]},{size[1]}", "--virtual-time-budget=6000",
         f"--screenshot={path}", url],
        check=True, capture_output=True, timeout=120,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="showcase.json")
    parser.add_argument("--preset", default="spread")
    parser.add_argument("--theme", default="light", choices=["light", "dark"])
    parser.add_argument("--t-max", type=float, default=36.0, help="simulated seconds to cover")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--width", type=int, default=1100, help="browser window size")
    parser.add_argument("--height", type=int, default=1200)
    parser.add_argument("--scale", type=int, default=820, help="output width in pixels")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", default="docs/assets/player", help="output path without extension")
    args = parser.parse_args()

    chrome = find("google-chrome", "chromium", "chromium-browser")
    ffmpeg = find("ffmpeg")
    server, port = serve(ROOT / "docs" / "player")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        times = [args.t_max * i / (args.frames - 1) for i in range(args.frames)]
        jobs = []
        for i, t in enumerate(times):
            url = (f"http://127.0.0.1:{port}/index.html?run={args.run}&preset={args.preset}"
                   f"&theme={args.theme}&t={t:.3f}")  # fmt: skip
            jobs.append((url, tmp / f"f{i:04d}.png"))
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda j: shoot(chrome, j[0], j[1], (args.width, args.height)), jobs))
        server.shutdown()
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        frames = str(tmp / "f%04d.png")
        scale = f"scale={args.scale}:-2:flags=lanczos"
        subprocess.run(
            [ffmpeg, "-loglevel", "error", "-y", "-framerate", str(args.fps), "-i", frames,
             "-vf", f"{scale},split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
                    "[b][p]paletteuse=dither=none:diff_mode=rectangle",
             str(out.with_suffix(".gif"))],
            check=True,
        )  # fmt: skip
        # a still frame from the middle of the clip, e.g. for social previews
        shutil.copy(jobs[len(jobs) // 2][1], out.with_suffix(".png"))
    print(f"wrote {out.with_suffix('.gif')} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
