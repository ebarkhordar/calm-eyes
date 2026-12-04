"""calm-eyes: take the nervous blinking out of a talking-head video.

    calm-eyes talk.mp4 -o talk-calm.mp4
    calm-eyes talk.mp4 --list-faces            # writes talk.faces.jpg with face numbers
    calm-eyes talk.mp4 -o out.mp4 --face 2 --compare before-after.mp4
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .model import cache_dir, model_path
from .plan import plan_track
from .render import render, smooth_landmarks
from .track import VideoFaces, track_faces


def _progress(label):
    def show(i, total):
        pct = f"{100 * i / total:3.0f}%" if total else f"{i} frames"
        print(f"\r{label} {pct}", end="", file=sys.stderr, flush=True)
    return show


def _tracks_for(video: Path, refresh: bool) -> VideoFaces:
    st = video.stat()
    key = hashlib.sha1(f"{video.resolve()}|{st.st_size}|{st.st_mtime_ns}|{__version__}".encode()).hexdigest()[:16]
    cached = cache_dir() / "tracks" / f"{key}.npz"
    if cached.exists() and not refresh:
        return VideoFaces.load(cached)
    faces = track_faces(video, model_path(), progress=_progress("finding faces"))
    print(file=sys.stderr)
    cached.parent.mkdir(parents=True, exist_ok=True)
    faces.save(cached)
    return faces


def _warn_if_hdr(video: Path):
    if not shutil.which("ffprobe"):
        return
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=color_transfer", "-of", "json", str(video)], capture_output=True, text=True)
    try:
        transfer = json.loads(r.stdout)["streams"][0].get("color_transfer", "")
    except (ValueError, IndexError, KeyError):
        return
    if transfer in ("arib-std-b67", "smpte2084"):
        print(f"warning: {video.name} is HDR ({transfer}); the output is 8-bit SDR and colours will shift. "
              "Export an SDR copy first.", file=sys.stderr)


def _face_sheet(video: Path, faces: VideoFaces, out: Path):
    want = {}
    for i, t in enumerate(faces.tracks):
        j = len(t.frames) // 2
        want.setdefault(int(t.frames[j]), []).append((i, t.pts[j]))
    tiles, cap, f = [], cv2.VideoCapture(str(video)), 0
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        for i, P in want.pop(f, []):
            x0, y0 = P.min(0)
            x1, y1 = P.max(0)
            m = (x1 - x0) * 0.3
            crop = frame[int(max(y0 - m, 0)):int(y1 + m), int(max(x0 - m, 0)):int(x1 + m)]
            crop = cv2.resize(crop, (180, 220))
            cv2.putText(crop, f"face {i}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(crop, f"face {i}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append((i, crop))
        f += 1
    tiles = [c for _, c in sorted(tiles, key=lambda x: x[0])]
    if not tiles:
        return
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))


def _choose(faces: VideoFaces, wanted: list) -> list:
    tracks = faces.tracks
    if not tracks:
        return []
    if wanted == ["all"]:
        return [i for i, t in enumerate(tracks) if t.width >= 110 and len(t.frames) >= faces.fps]
    if wanted == ["auto"]:
        return [max(range(len(tracks)), key=lambda i: len(tracks[i].frames) * tracks[i].width)]
    try:
        ids = [int(x) for x in wanted]
    except ValueError:
        raise SystemExit("--face takes auto, all, or face numbers from --list-faces")
    bad = [i for i in ids if not 0 <= i < len(tracks)]
    if bad:
        raise SystemExit(f"no face {bad}; run with --list-faces to see the numbers")
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(prog="calm-eyes", description="Remove nervous blinking and eyelid flutter from a "
                                 "talking-head video, keeping a natural blink every few seconds.")
    ap.add_argument("video", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="where to write the result (default: <video>.calm.mp4)")
    ap.add_argument("--face", nargs="+", default=["auto"],
                    help="auto (the main face, default), all, or face numbers from --list-faces")
    ap.add_argument("--blink-every", type=float, default=4.0, metavar="SEC",
                    help="keep one clean natural blink about this often (default 4)")
    ap.add_argument("--list-faces", action="store_true", help="write <video>.faces.jpg with face numbers and stop")
    ap.add_argument("--compare", type=Path, help="also write a before/after close-up video")
    ap.add_argument("--report", type=Path, help="write the list of blinks and what was done with each")
    ap.add_argument("--crf", type=int, default=15, help="x264 quality, lower is better (default 15)")
    ap.add_argument("--preset", default="medium", help="x264 preset (default medium)")
    ap.add_argument("--refresh", action="store_true", help="find faces again instead of using the cache")
    ap.add_argument("--version", action="version", version=f"calm-eyes {__version__}")
    args = ap.parse_args(argv)

    video = args.video
    if not video.exists():
        raise SystemExit(f"no such file: {video}")
    _warn_if_hdr(video)
    faces = _tracks_for(video, args.refresh)

    if args.list_faces:
        sheet = video.with_suffix(".faces.jpg")
        _face_sheet(video, faces, sheet)
        for i, t in enumerate(faces.tracks):
            print(f"face {i}: {t.frames[0] / faces.fps:6.2f}s to {t.frames[-1] / faces.fps:6.2f}s, "
                  f"{int(t.width)} px wide")
        print(f"pictures: {sheet}" if faces.tracks else "no faces found")
        return

    chosen = _choose(faces, args.face)
    if not chosen:
        raise SystemExit("no face found to work on")
    cuts = faces.cuts()
    jobs, lines = {}, []
    for ti in chosen:
        t = faces.tracks[ti]
        t.spts = smooth_landmarks(t.pts, t.frames, cuts)
        plan = plan_track(t.frames, t.blink, faces.fps, cuts, blink_every=args.blink_every)
        for e in plan.events:
            lines.append(f"face {ti}  {t.frames[e.start] / faces.fps:7.2f}s  "
                         f"{e.end - e.start + 1:3d} frames  {e.kind}")
        for j, (a, b, w) in plan.morph.items():
            jobs.setdefault(int(t.frames[j]), []).append((t, j, a, b, w))
        kinds = [e.kind for e in plan.events]
        print(f"face {ti}: {kinds.count('removed')} blinks removed, {kinds.count('kept')} kept, "
              f"{kinds.count('look-down')} look-downs left as filmed", file=sys.stderr)

    if args.report:
        args.report.write_text("\n".join(lines) + "\n")
    out = args.output or video.with_suffix(".calm.mp4")
    render(video, out, faces, jobs, crf=args.crf, preset=args.preset, compare=args.compare,
           progress=_progress("writing"))
    print(file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
