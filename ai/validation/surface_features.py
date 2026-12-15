"""Classical image features for public surface-defect screening (CPU-only)."""
from __future__ import annotations

import numpy as np
from skimage.feature import local_binary_pattern


def _resize_gray(image: np.ndarray, size: tuple[int, int] = (128, 64)) -> np.ndarray:
    import cv2

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def extract_features(image: np.ndarray) -> np.ndarray:
    """Return a fixed-length feature vector for an RGB/BGR or gray image."""
    import cv2

    gray = _resize_gray(image)
    g = gray.astype(np.float32) / 255.0
    feats: list[float] = []

    # Global intensity / contrast
    feats.extend([float(g.mean()), float(g.std()), float(np.median(g)), float(g.min()), float(g.max())])
    hist, _ = np.histogram(g, bins=16, range=(0.0, 1.0), density=True)
    feats.extend(hist.astype(np.float64).tolist())

    # Gradient energy (scratches / edges)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    feats.extend([float(mag.mean()), float(mag.std()), float(np.percentile(mag, 90)), float(mag.max())])

    # Local binary pattern histogram (texture)
    lbp = local_binary_pattern((g * 255).astype(np.uint8), P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    feats.extend(lbp_hist.astype(np.float64).tolist())

    # Patch-wise residual energy (anomaly proxy without labels)
    ph, pw = 16, 16
    means = []
    stds = []
    for i in range(0, g.shape[0] - ph + 1, ph):
        for j in range(0, g.shape[1] - pw + 1, pw):
            patch = g[i : i + ph, j : j + pw]
            means.append(float(patch.mean()))
            stds.append(float(patch.std()))
    means_a = np.asarray(means, dtype=np.float64)
    stds_a = np.asarray(stds, dtype=np.float64)
    if len(means_a):
        feats.extend(
            [
                float(means_a.std()),
                float(stds_a.mean()),
                float(stds_a.max()),
                float(np.percentile(stds_a, 90)),
                float((stds_a > (stds_a.mean() + stds_a.std())).mean()) if stds_a.std() > 0 else 0.0,
            ]
        )
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0, 0.0])

    return np.asarray(feats, dtype=np.float64)


def defect_area_proxy(image: np.ndarray) -> float:
    """Heuristic relative area of high-gradient / high-residual patches in [0, 1]."""
    import cv2

    gray = _resize_gray(image)
    g = gray.astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(g, (5, 5), 0)
    resid = np.abs(g - blur)
    thr = float(resid.mean() + 2.0 * resid.std()) if resid.std() > 0 else 1.0
    return float((resid > thr).mean())
