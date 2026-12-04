import numpy as np

from calm_eyes.plan import plan_track

FPS = 60


def blink_signal(seconds, blinks, look_downs=(), rest=0.2):
    """Synthetic MediaPipe blink score: blinks are (time, frames) bumps, look-downs (start, end) plateaus."""
    n = int(seconds * FPS)
    s = np.full(n, rest)
    for t, length in blinks:
        a = int(t * FPS)
        s[a - 2:a] = 0.35  # closing ramp
        s[a:a + length] = 0.8
        s[a + length:a + length + 2] = 0.35  # opening ramp
    for a, b in look_downs:
        s[int(a * FPS):int(b * FPS)] = 0.6
    return np.arange(n), np.stack([s, s], 1)


def test_bursts_removed_and_one_clean_blink_kept_per_gap():
    # a burst of fast blinks every 0.25 s, plus isolated blinks at 6 s and 13 s
    burst = [(1 + 0.25 * i, 6) for i in range(8)]
    frames, blink = blink_signal(16, burst + [(6.0, 7), (13.0, 7)])
    plan = plan_track(frames, blink, FPS, blink_every=4.0)
    kept = [frames[e.start] / FPS for e in plan.events if e.kind == "kept"]
    removed = [e for e in plan.events if e.kind == "removed"]
    # burst blinks are never "clean"; the isolated ones are, and they are 7 s apart
    assert [round(t) for t in kept] == [6, 13]
    assert len(removed) >= 7
    for e in removed:  # every frame of a removed blink gets new eyes
        assert all(j in plan.morph for j in range(e.start, e.end + 1))


def test_look_down_left_as_filmed():
    frames, blink = blink_signal(8, [(1.0, 6)], look_downs=[(3.0, 5.0)])
    plan = plan_track(frames, blink, FPS)
    looks = [e for e in plan.events if e.kind == "look-down"]
    assert len(looks) == 1
    assert not any(looks[0].start <= j <= looks[0].end for j in plan.morph)


def test_long_look_down_at_the_start_with_blinks_on_top():
    # reading from a laptop for 5 s right from the first frame, blinking now and then while reading
    frames, blink = blink_signal(9, [(6.5, 6), (7.5, 6)], look_downs=[(0.0, 5.0)])
    for t in (1.0, 2.2, 3.4):
        a = int(t * FPS)
        blink[a:a + 6] = 0.78
    plan = plan_track(frames, blink, FPS)
    assert not any(j < 5 * FPS for j in plan.morph), "eyes must not be opened while looking down"
    assert any(e.kind == "removed" for e in plan.events)


def test_morph_weights_and_keys():
    frames, blink = blink_signal(10, [(1 + 0.3 * i, 6) for i in range(20)])
    plan = plan_track(frames, blink, FPS)
    for j, (a, b, w) in plan.morph.items():
        assert a < j < b
        assert 0.0 <= w <= 1.0
        assert blink[a].max() < 0.4 or a == 0  # keyframes are open frames (or the track's first frame)


def test_cut_splits_morphs():
    frames, blink = blink_signal(6, [(1.0 + 0.3 * i, 6) for i in range(12)])
    cut = 3 * FPS
    plan = plan_track(frames, blink, FPS, cuts={cut})
    for j, (a, b, w) in plan.morph.items():
        assert not (a < cut <= b), "a morph must not blend across a shot cut"
