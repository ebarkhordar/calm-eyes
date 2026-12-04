"""Find every face in a video and follow it frame by frame.

MediaPipe's face landmarker only finds faces that fill a good part of the picture, so a person
sitting a few metres from the camera is missed. Every few frames we search the frame in
overlapping tiles; once a face is found we follow it with a square crop around it, so the
landmark model always sees a big face. Each face becomes a Track: its frame numbers, the 478
landmarks per frame and MediaPipe's eyeBlinkLeft/eyeBlinkRight scores.
"""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

TILE, STRIDE, SEARCH_EVERY = 520, 260, 6


@dataclass
class Track:
    frames: np.ndarray  # (T,) frame numbers, consecutive
    pts: np.ndarray  # (T, 478, 2) landmarks in pixels
    blink: np.ndarray  # (T, 2) eyeBlinkLeft, eyeBlinkRight

    @property
    def width(self) -> float:
        return float(np.median(np.ptp(self.pts[:, :, 0], axis=1)))


@dataclass
class VideoFaces:
    tracks: list
    diffs: np.ndarray  # mean frame-to-frame change, to find cuts
    fps: float
    width: int
    height: int
    n_frames: int

    def cuts(self, threshold: float = 25.0) -> set:
        return set(int(c) for c in np.where(self.diffs > threshold)[0])

    def save(self, path) -> None:
        arrays = dict(diffs=self.diffs, meta=np.array([self.fps, self.width, self.height, self.n_frames]))
        for i, t in enumerate(self.tracks):
            arrays[f"frames_{i}"], arrays[f"pts_{i}"], arrays[f"blink_{i}"] = t.frames, t.pts, t.blink
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path) -> "VideoFaces":
        z = np.load(path)
        fps, w, h, n = z["meta"]
        tracks = []
        i = 0
        while f"frames_{i}" in z:
            tracks.append(Track(z[f"frames_{i}"], z[f"pts_{i}"], z[f"blink_{i}"]))
            i += 1
        return cls(tracks, z["diffs"], float(fps), int(w), int(h), int(n))


def _landmarker(model, num_faces):
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=num_faces,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        output_face_blendshapes=True,
    ))


def _size(pts):
    return float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1])) / 2


def _center(pts):
    return np.array([pts[:, 0].mean(), pts[:, 1].mean()])


def track_faces(video, model, min_track_frames: int = 15, progress=None) -> VideoFaces:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    many, one = _landmarker(model, 3), _landmarker(model, 2)

    tile = min(TILE, W, H)
    xs = sorted(set(list(range(0, W - tile + 1, STRIDE)) + [W - tile]))
    ys = sorted(set(list(range(0, H - tile + 1, STRIDE)) + [H - tile]))
    tiles = [(x, y, tile) for y in ys for x in xs]
    side_full = min(W, H)
    tiles.append(((W - side_full) // 2, (H - side_full) // 2, side_full))

    def run(lmk, rgb, x0, y0, side):
        crop = np.zeros((side, side, 3), np.uint8)
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
        if xb <= xa or yb <= ya:
            return []
        crop[ya - y0:yb - y0, xa - x0:xb - x0] = rgb[ya:yb, xa:xb]
        scale = 1.0
        if side < 384:
            scale = 384 / side
            crop = cv2.resize(crop, (384, 384), interpolation=cv2.INTER_CUBIC)
        res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
        found = []
        for k, face in enumerate(res.face_landmarks):
            pts = np.array([(p.x * crop.shape[1] / scale + x0, p.y * crop.shape[0] / scale + y0) for p in face],
                           np.float32)
            bs = {c.category_name: c.score for c in res.face_blendshapes[k]}
            found.append((pts, (bs["eyeBlinkLeft"], bs["eyeBlinkRight"])))
        return found

    raw = []  # dict(frames, pts, blink) lists
    active, diffs, prev_small = [], [], None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small = cv2.cvtColor(cv2.resize(frame, (134, 240)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        diffs.append(0.0 if prev_small is None else float(np.abs(small - prev_small).mean()))
        prev_small = small

        found = []
        for ti in active:
            pts = raw[ti]["pts"][-1]
            c = _center(pts)
            side = int(max(_size(pts) * 2.6, 200))
            found += run(one, rgb, int(c[0] - side / 2), int(c[1] - side / 2), side)
        if i % SEARCH_EVERY == 0 or not active:
            for x, y, s in tiles:
                found += run(many, rgb, x, y, s)

        faces = []  # the same face seen in several crops: keep the first (the tracking crop)
        for pts, bl in found:
            c, s = _center(pts), _size(pts)
            if s < 40:
                continue
            if any(np.linalg.norm(c - _center(q)) < 0.35 * max(s, _size(q)) for q, _ in faces):
                continue
            faces.append((pts, bl))

        new_active, used = [], set()
        for pts, bl in faces:
            c, s = _center(pts), _size(pts)
            best, best_d = None, 1e9
            for ti in active:
                if ti in used:
                    continue
                q = raw[ti]["pts"][-1]
                dist = np.linalg.norm(c - _center(q))
                if dist < 0.5 * max(s, _size(q)) and dist < best_d:
                    best, best_d = ti, dist
            if best is None:
                raw.append(dict(frames=[], pts=[], blink=[]))
                best = len(raw) - 1
            used.add(best)
            raw[best]["frames"].append(i)
            raw[best]["pts"].append(pts)
            raw[best]["blink"].append(bl)
            new_active.append(best)
        active = new_active
        i += 1
        if progress and i % 60 == 0:
            progress(i, total)

    tracks = [Track(np.array(r["frames"]), np.array(r["pts"], np.float32), np.array(r["blink"], np.float32))
              for r in raw if len(r["frames"]) >= min_track_frames]
    return VideoFaces(tracks, np.array(diffs), fps, W, H, i)
