import numpy as np

from calm_eyes.render import similarity, smooth_landmarks


def test_similarity_recovers_rotation_scale_shift():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 300, (19, 2))
    a, s, t = np.deg2rad(7), 1.08, np.array([12.0, -5.0])
    R = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = src @ R.T + t
    M = similarity(src, dst)
    assert np.allclose(M[:, :2], R, atol=1e-9)
    assert np.allclose(M[:, 2], t, atol=1e-6)


def test_smoothing_stops_at_cuts():
    frames = np.arange(10)
    pts = np.zeros((10, 1, 2))
    pts[5:] = 100.0  # a jump at a cut
    out = smooth_landmarks(pts, frames, cuts={5}, half=3)
    assert np.allclose(out[:5], 0) and np.allclose(out[5:], 100)


def test_frame_rate_snaps_to_standard_rates():
    from calm_eyes.render import frame_rate
    assert frame_rate(59.995) == "60/1"
    assert frame_rate(29.97) == "30000/1001"
    assert frame_rate(25.0) == "25/1"
    assert frame_rate(12.5) == "12.500000"
