"""Decide, for one face, which frames keep their eyes and which get new ones.

Input is MediaPipe's per-frame blink score (0 open, 1 closed). Output:
  - kept blinks: one clean, complete blink about every `blink_every` seconds stays as filmed;
  - look-downs: eyes lowered for longer than `look_down` seconds (reading, glancing at a laptop)
    stay as filmed;
  - keyframes: the most open frames, at least `key_spacing` frames apart, stay as filmed;
  - every other frame gets its eye area morphed from the keyframe before to the keyframe after.

Replacing only the closed frames is not enough for people who blink in quick bursts: between two
blinks the lids never open fully, and leaving those half-open frames alone makes the lids
tremble several times a second. Morphing between fully open keyframes removes that too.
"""

from dataclasses import dataclass, field

import numpy as np

OPEN_MAX = 0.40  # blink score of an open eye
CLOSED_MIN = 0.45  # blink score that counts as closing
RISE = 0.20  # a blink rises this much above the person's own resting score
RAMP = 0.07  # frames this far above resting belong to the blink's closing/opening ramp


@dataclass
class Event:
    start: int  # index into the track
    end: int
    kind: str  # "removed", "kept", "look-down"


@dataclass
class TrackPlan:
    events: list = field(default_factory=list)
    # frame index in the track -> (keyframe before, keyframe after, weight of the one after)
    morph: dict = field(default_factory=dict)


def resting_level(score: np.ndarray, window: int) -> np.ndarray:
    """30th percentile of the score around each frame: the person's own 'eyes open' level."""
    return np.array([np.percentile(score[max(0, j - window):j + window + 1], 30) for j in range(len(score))])


def runs(mask: np.ndarray) -> list:
    out, j = [], 0
    while j < len(mask):
        if mask[j]:
            s = j
            while j < len(mask) and mask[j]:
                j += 1
            out.append((s, j - 1))
        j += 1
    return out


def plan_track(frames: np.ndarray, blink: np.ndarray, fps: float, cuts=frozenset(),
               blink_every: float = 4.0, look_down: float = 0.45, key_spacing: int | None = None) -> TrackPlan:
    n = len(frames)
    score = blink.max(1) if blink.ndim == 2 else blink
    rest = resting_level(score, int(fps))
    rel = score - rest
    key_spacing = key_spacing or max(2, int(round(0.4 * fps)))
    is_open = (score < OPEN_MAX) & (rel < 0.15)

    def joined(a, b):  # consecutive frames, same shot
        return frames[b] == frames[a] + 1 and frames[b] not in cuts

    plan = TrackPlan()
    protected = np.zeros(n, bool)

    # look-downs: eyes lowered for longer than `look_down` seconds. Measured against the person's
    # open level over the whole track, not the local one, which a long look-down drags up.
    open_level = float(np.percentile(score, 20)) if n else 0.0
    lowered = score > max(CLOSED_MIN, open_level + 0.15)
    bridge = max(1, int(round(fps / 60)))
    for s, e in runs(~lowered):  # a one-frame dip does not end a look-down
        if s > 0 and e < n - 1 and e - s + 1 <= bridge:
            lowered[s:e + 1] = True
    ramp_max = int(0.2 * fps)
    for s, e in runs(lowered):
        if e - s + 1 <= look_down * fps:
            continue
        k = 0
        while s > 0 and k < ramp_max and score[s - 1] > open_level + 0.1 and joined(s - 1, s):
            s, k = s - 1, k + 1
        k = 0
        while e < n - 1 and k < ramp_max and score[e + 1] > open_level + 0.1 and joined(e, e + 1):
            e, k = e + 1, k + 1
        protected[s:e + 1] = True
        plan.events.append(Event(s, e, "look-down"))
    looks = protected.copy()

    # blink-like events, widened over their ramps, touching ones merged
    spans = []
    for s, e in runs((score > CLOSED_MIN) & (rel > RISE)):
        while s > 0 and rel[s - 1] > RAMP and joined(s - 1, s):
            s -= 1
        while e < n - 1 and rel[e + 1] > RAMP and joined(e, e + 1):
            e += 1
        if spans and s <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])

    last_kept = -1e9
    margin = max(2, int(round(fps * 0.13)))  # ~8 frames at 60 fps
    for s, e in spans:
        length = e - s + 1
        t0 = frames[s] / fps
        if looks[s:e + 1].any():  # part of a look-down: left as filmed with it
            continue
        if length > look_down * fps:
            protected[s:e + 1] = True
            plan.events.append(Event(s, e, "look-down"))
            continue
        clean =(s >= margin and e + margin < n
                 and is_open[s - margin:s - 2].all() and is_open[e + 3:e + margin + 1].all()
                 and score[s:e + 1].max() > 0.6 and length <= 0.24 * fps)
        if clean and t0 - last_kept >= blink_every:
            last_kept = t0
            protected[max(0, s - 2):e + 3] = True
            plan.events.append(Event(s, e, "kept"))
        else:
            plan.events.append(Event(s, e, "removed"))

    plan.events.sort(key=lambda ev: ev.start)

    # keyframes: the most open frames, spaced out, greedy from the most open
    key = np.zeros(n, bool)
    taken = []
    for j in sorted((j for j in range(n) if is_open[j] and not protected[j]), key=lambda j: score[j]):
        if all(abs(j - k) >= key_spacing for k in taken):
            key[j] = True
            taken.append(j)
    # anchors: the filmed frame next to every protected stretch, shot cut and track end
    for s, e in runs(protected):
        if s > 0:
            key[s - 1] = True
        if e < n - 1:
            key[e + 1] = True
    if n:
        key[0] = key[-1] = True
    for j in range(1, n):
        if not joined(j - 1, j):
            key[j - 1] = key[j] = True

    keys = np.where(key)[0]
    for j in range(n):
        if protected[j] or key[j]:
            continue
        i = np.searchsorted(keys, j)
        a, b = int(keys[i - 1]), int(keys[i])
        if protected[a + 1:b].any():
            continue
        w = (j - a) / (b - a)
        plan.morph[j] = (a, b, float(w * w * (3 - 2 * w)))  # ease in and out
    return plan
