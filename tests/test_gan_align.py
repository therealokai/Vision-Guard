import cv2
import numpy as np

from src.gan.build import align


def test_align_maps_points_after_180_rotation_and_shift():
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.random((384, 384)).astype(np.float32) * 255, (9, 9), 0)
    b = np.roll(a[::-1, ::-1], (10, -7), (0, 1)).copy()
    a0, b0 = a.copy(), b.copy()
    f, _ = align(a, b)
    assert np.array_equal(a, a0) and np.array_equal(b, b0), "align must not modify its inputs"
    for p in [(150, 200), (250, 120), (60, 300)]:
        y2, x2 = (int(round(v)) for v in f(*p))
        assert (y2, x2) == (383 - p[0] + 10, 383 - p[1] - 7)
        assert a[p] == b[y2, x2]
