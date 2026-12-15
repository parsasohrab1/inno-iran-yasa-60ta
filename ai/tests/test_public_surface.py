"""Unit tests for public surface-defect screening helpers."""
import numpy as np

from ai.validation.public_surface_eval import _best_f1_threshold, _inspection_capture_curve, _risk_scores
from ai.validation.surface_features import defect_area_proxy, extract_features


def test_extract_features_fixed_length():
    rng = np.random.default_rng(0)
    img = (rng.random((200, 100, 3)) * 255).astype(np.uint8)
    f1 = extract_features(img)
    f2 = extract_features(img[:, :, 0])
    assert f1.ndim == 1 and f1.shape == f2.shape
    assert np.isfinite(f1).all()
    assert 0.0 <= defect_area_proxy(img) <= 1.0


def test_risk_scores_and_capture():
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.05, 0.3, 0.4])
    areas = np.array([0.02, 0.0, 0.01, 0.0, 0.03, 0.0, 0.0, 0.0])
    risk = _risk_scores(scores, areas)
    assert risk.shape == scores.shape
    assert (risk >= 0).all() and (risk <= 1).all()
    capt = _inspection_capture_curve(y, risk, budgets=(0.25,))
    assert capt["budget_25pct"]["defects_caught"] >= 1
    thr, f1 = _best_f1_threshold(y, scores)
    assert 0 <= thr <= 1 and 0 <= f1 <= 1
