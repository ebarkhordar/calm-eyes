"""Paint the planned eye areas into the video and encode it with ffmpeg.

For a morphed frame, the eye area of the keyframe before and the keyframe after is aligned to
the current head position with a similarity transform fitted on landmarks that do not move
when the eyelids do (brows, eye corners, cheeks, the bridge of the nose), cross-faded, colour
matched to the skin around it and blended in with a soft edge. Nothing outside the two eye
areas changes, and the audio is copied untouched.
"""

import shutil
import subprocess

import cv2
import numpy as np

EYES = {
    "right": dict(
        region=[113, 225, 224, 223, 222, 221, 189, 244, 233, 232, 231, 230, 229, 228, 31, 226],
        stable=[35, 124, 46, 53, 52, 65, 143, 111, 117, 118, 119, 120, 121, 128, 245, 33, 133, 168, 6],
        corners=(33, 133),
    ),
    "left": dict(
        region=[342, 445, 444, 443, 442, 441, 413, 464, 453, 452, 451, 450, 449, 448, 261, 446],
        stable=[265, 353, 276, 283, 282, 295, 372, 340, 346, 347, 348, 349, 350, 357, 465, 362, 263, 168, 6],
        corners=(362, 263),
    ),
}


def similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares rotation + uniform scale + shift taking src points onto dst (Umeyama).

    Deterministic on purpose: a RANSAC fit picks different point subsets on every frame and the
    pasted eyes jitter.
    """
    src, dst = src.astype(np.float64), dst.astype(np.float64)
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    U, S, Vt = np.linalg.svd(d0.T @ s0 / len(src))
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / s0.var(0).sum()
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = md - scale * R @ ms
    return M


def smooth_landmarks(pts: np.ndarray, frames: np.ndarray, cuts, half: int = 3) -> np.ndarray:
    """Moving average over +-half frames, never across a gap or a cut."""
    out = pts.copy()
    for j in range(len(frames)):
        lo = hi = j
        while lo > 0 and j - lo < half and frames[lo - 1] == frames[lo] - 1 and frames[lo] not in cuts:
            lo -= 1
        while hi < len(frames) - 1 and hi - j < half and frames[hi + 1] == frames[hi] + 1 and frames[hi + 1] not in cuts:
            hi += 1
        out[j] = pts[lo:hi + 1].mean(0)
    return out


def frame_rate(fps: float) -> str:
    """Phone footage often averages 59.995 fps; write it as the standard rate it is meant to be."""
    rates = ((24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (50, 1), (60000, 1001), (60, 1))
    num, den = min(rates, key=lambda r: abs(fps - r[0] / r[1]))
    if abs(fps - num / den) / (num / den) < 0.0005:
        return f"{num}/{den}"
    return f"{fps:.6f}"


def _encoder(path, width, height, fps, source, crf, preset):
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed on PATH")
    return subprocess.Popen([
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", frame_rate(fps), "-i", "-",
        "-i", str(source), "-map", "0:v", "-map", "1:a?", "-c:a", "copy",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ], stdin=subprocess.PIPE)


def render(video, out, faces, jobs, crf=15, preset="medium", compare=None, progress=None):
    """jobs: {frame number: [(track, j, key_a, key_b, weight), ...]} with indices into track arrays."""
    W, H, fps = faces.width, faces.height, faces.fps

    # keyframes needed, kept as face crops only
    need = {}
    for lst in jobs.values():
        for t, j, a, b, w in lst:
            for k in (a, b):
                P = t.pts[k]
                m = np.ptp(P[:, 0]) * 0.35
                need[int(t.frames[k])] = (int(max(P[:, 0].min() - m, 0)), int(max(P[:, 1].min() - m, 0)),
                                          int(min(P[:, 0].max() + m, W)), int(min(P[:, 1].max() + m, H)))
    keyframes = {}
    if need:
        cap = cv2.VideoCapture(str(video))
        for i in range(max(need) + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if i in need:
                x0, y0, x1, y1 = need[i]
                keyframes[i] = (frame[y0:y1, x0:x1].copy(), x0, y0)
        cap.release()

    enc = _encoder(out, W, H, fps, video, crf, preset)
    cmp = _encoder(compare, 1072, 960, fps, video, 18, "veryfast") if compare else None
    boxes = {}
    if cmp:
        for t in {id(x[0]): x[0] for lst in jobs.values() for x in lst}.values():
            for j, f in enumerate(t.frames):
                P = t.pts[j]
                boxes[int(f)] = (float(P[:, 0].mean()), float(P[:, 1].mean()), float(np.ptp(P[:, 0])))

    cap = cv2.VideoCapture(str(video))
    i, box = 0, (W / 2, H / 3, min(W, H) / 4)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        filmed = frame
        if i in jobs:
            frame = frame.copy()
            for t, j, a, b, w in jobs[i]:
                for eye in EYES.values():
                    _paint_eye(frame, t, j, ((a, 1 - w), (b, w)), eye, keyframes, W, H)
        enc.stdin.write(frame.tobytes())
        if cmp:
            box = boxes.get(i, box)
            cmp.stdin.write(_side_by_side(filmed, frame, box, W, H, i in jobs).tobytes())
        i += 1
        if progress and i % 60 == 0:
            progress(i, faces.n_frames)
    for p in (enc, cmp):
        if p:
            p.stdin.close()
            p.wait()
    return i


def _paint_eye(frame, t, j, parts, eye, keyframes, W, H):
    P_t = t.spts[j]
    ew = float(np.linalg.norm(P_t[eye["corners"][0]] - P_t[eye["corners"][1]]))
    layers = []
    for k, wk in parts:
        if wk <= 1e-3:
            continue
        M = similarity(t.spts[k][eye["stable"]], P_t[eye["stable"]])
        poly = cv2.transform(t.spts[k][eye["region"]][None].astype(np.float32), M)[0]
        c = poly.mean(0)
        layers.append((wk, k, M, (poly - c) * np.array([1.18, 1.35]) + c))
    if not layers:
        return
    allpoly = np.vstack([l[3] for l in layers])
    pad = int(ew * 0.5) + 4
    x0, y0 = int(max(allpoly[:, 0].min() - pad, 0)), int(max(allpoly[:, 1].min() - pad, 0))
    x1, y1 = int(min(allpoly[:, 0].max() + pad, W)), int(min(allpoly[:, 1].max() + pad, H))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    acc = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for wk, k, M, poly in layers:
        crop, ox, oy = keyframes[int(t.frames[k])]
        Mr = M.copy()
        Mr[:, 2] += M[:, :2] @ np.array([ox, oy], float) - (x0, y0)
        acc += cv2.warpAffine(crop, Mr, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT).astype(np.float32) * wk
        cv2.fillConvexPoly(mask, cv2.convexHull((poly - (x0, y0)).astype(np.int32)), 255)
    acc /= sum(l[0] for l in layers)
    k = max(3, int(ew * 0.3) | 1)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255, (k, k), 0)[..., None]
    filmed = frame[y0:y1, x0:x1].astype(np.float32)
    ring = (cv2.dilate(mask, np.ones((k, k), np.uint8)) > 0) & (mask == 0)
    if ring.sum() > 30:  # match brightness/colour to the skin just around the patch
        acc += np.clip(filmed[ring].mean(0) - acc[ring].mean(0), -12, 12)
    frame[y0:y1, x0:x1] = np.clip(filmed * (1 - alpha) + acc * alpha, 0, 255).astype(np.uint8)


def _side_by_side(filmed, fixed, box, W, H, changed):
    cx, cy, s = box
    side = int(min(max(s * 1.5, 200), W, H))
    x0 = int(min(max(cx - side / 2, 0), W - side))
    y0 = int(min(max(cy - side * 0.45, 0), H - side))
    top = np.hstack([cv2.resize(filmed[y0:y0 + side, x0:x0 + side], (536, 536)),
                     cv2.resize(fixed[y0:y0 + side, x0:x0 + side], (536, 536))])
    for text, x in (("before", 10), ("after", 546)):
        cv2.putText(top, text, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(top, text, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    if changed:
        cv2.circle(top, (1050, 22), 9, (0, 0, 255), -1)
    th = 424
    tw = int(round(th * W / H / 2) * 2)
    tw = min(tw, 536)
    bottom = np.zeros((th, 1072, 3), np.uint8)
    bottom[:, 268 - tw // 2:268 - tw // 2 + tw] = cv2.resize(filmed, (tw, th))
    bottom[:, 804 - tw // 2:804 - tw // 2 + tw] = cv2.resize(fixed, (tw, th))
    return np.vstack([top, bottom])
