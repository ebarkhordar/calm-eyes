"""The MediaPipe face landmark model, downloaded once into a cache folder."""

import os
import tempfile
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


def cache_dir() -> Path:
    d = Path(os.environ.get("CALM_EYES_CACHE", Path.home() / ".cache" / "calm-eyes"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_path() -> Path:
    path = cache_dir() / "face_landmarker.task"
    if not path.exists():
        print(f"downloading the face landmark model to {path}")
        # a file of our own, so two runs started together don't trip over each other
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
        os.close(fd)
        try:
            urllib.request.urlretrieve(MODEL_URL, tmp)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return path
