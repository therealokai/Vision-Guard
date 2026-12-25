"""Realistic manufacturing-style corruptions on uint8 RGB images (camera / lighting / compression).
Used for corruption-robust training (at 384 px) and for evaluation (at full resolution, before preprocessing).
NOT an adversarial defense: these are random, not optimised, perturbations."""
import cv2
import numpy as np


def brightness(img, delta):          # delta in grey levels (e.g. +40 / -40)
    return np.clip(img.astype(np.int16) + int(delta), 0, 255).astype(np.uint8)


def blur(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def jpeg(img, quality):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def noise(img, sigma, rng):          # sigma on [0,1] scale
    return np.clip(img + rng.normal(0, sigma * 255, img.shape), 0, 255).astype(np.uint8)


# evaluation set (full resolution, one severity each) — pre-registered in reports/phase4_preregistration.md
EVAL = {
    "bright+40": lambda im, rng: brightness(im, 40),
    "bright-40": lambda im, rng: brightness(im, -40),
    "blur_s3": lambda im, rng: blur(im, 3.0),
    "jpeg_q20": lambda im, rng: jpeg(im, 20),
    "noise_s10": lambda im, rng: noise(im, 10 / 255, rng),
}


def random_train_corruption(img, rng):
    """One random corruption for training at 384 px (blur sigma scaled ~1/3.3 from full resolution)."""
    k = rng.integers(4)
    if k == 0:
        return brightness(img, rng.uniform(-0.15, 0.15) * 255)
    if k == 1:
        return blur(img, rng.uniform(0.3, 1.2))
    if k == 2:
        return jpeg(img, rng.integers(20, 61))
    return noise(img, rng.uniform(0.0, 0.04), rng)


if __name__ == "__main__":  # self-check
    rng = np.random.default_rng(0)
    im = (np.arange(64 * 64 * 3) % 256).astype(np.uint8).reshape(64, 64, 3)
    for name, f in EVAL.items():
        out = f(im, rng)
        assert out.shape == im.shape and out.dtype == np.uint8, name
    assert brightness(im, 300).min() == 255 and brightness(im, -300).max() == 0
    assert np.abs(jpeg(im, 95).astype(int) - im).mean() < np.abs(jpeg(im, 10).astype(int) - im).mean()
    print("corruptions self-check OK")
