"""Maturity level 5 public-data evaluation for Iran Yasa inspection analytics.

Risk-ranked *visual* surface-defect screening on KolektorSDD2 (held-out) with
Magnetic Tile as an external domain transfer check.

One command:
  python -m ai.validation.public_surface_eval

Differentiates from techinco-RBI (tabular API-style RBI matrices) and
corrosion-60ta (corrosion remaining-life tables): this study is image-based
QC triage / inspection prioritization, not integrity RBI certification.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ai.validation.surface_features import defect_area_proxy, extract_features

ROOT = Path(__file__).resolve().parents[2]
KSDD2 = ROOT / "data" / "real" / "kolektorsdd2"
MTILE = ROOT / "data" / "real" / "magnetic-tile"
RESULTS = ROOT / "results" / "maturity5"
SEED = 42


@dataclass
class Sample:
    path: str
    label: int  # 1 = defective, 0 = OK
    split: str
    domain: str
    area: float  # GT mask area fraction when available, else proxy


def _load_ksdd2_split(split: str) -> list[Sample]:
    folder = KSDD2 / split
    out: list[Sample] = []
    for img_path in sorted(folder.glob("*.png")):
        if img_path.name.endswith("_GT.png"):
            continue
        gt_path = img_path.with_name(img_path.stem + "_GT.png")
        mask = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) if gt_path.exists() else None
        if mask is None:
            label, area = 0, 0.0
        else:
            pos = mask > 0
            label = int(pos.any())
            area = float(pos.mean())
        out.append(Sample(str(img_path), label, split, "kolektorsdd2", area))
    return out


def _load_magnetic_tile() -> list[Sample]:
    out: list[Sample] = []
    if not MTILE.exists():
        return out
    for class_dir in sorted(MTILE.glob("MT_*")):
        imgs_dir = class_dir / "Imgs"
        if not imgs_dir.exists():
            continue
        label = 0 if class_dir.name == "MT_Free" else 1
        for jpg in sorted(imgs_dir.glob("*.jpg")):
            png = jpg.with_suffix(".png")
            area = 0.0
            if label and png.exists():
                mask = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    area = float((mask > 0).mean())
            out.append(Sample(str(jpg), label, "all", "magnetic-tile", area))
    return out


def _featurize(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, areas = [], [], []
    for s in samples:
        img = cv2.imread(s.path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(s.path)
        xs.append(extract_features(img))
        ys.append(s.label)
        areas.append(s.area if s.area > 0 else defect_area_proxy(img))
    return np.vstack(xs), np.asarray(ys, dtype=int), np.asarray(areas, dtype=float)


def _bootstrap_auc(y_true: np.ndarray, scores: np.ndarray, n: int = 400) -> dict:
    rng = np.random.default_rng(SEED)
    if len(np.unique(y_true)) < 2:
        return {"auc_mean": float("nan"), "auc_lo": float("nan"), "auc_hi": float("nan")}
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], scores[idx]))
    arr = np.asarray(vals, dtype=float)
    return {
        "auc_mean": float(arr.mean()),
        "auc_lo": float(np.percentile(arr, 2.5)),
        "auc_hi": float(np.percentile(arr, 97.5)),
        "n_boot": int(len(arr)),
    }


def _best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thr = precision_recall_curve(y_true, scores)
    f1s = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    # precision_recall_curve returns thr of len n-1; align to f1s[:-1]
    if len(thr) == 0:
        return 0.5, float(f1s.max() if len(f1s) else 0.0)
    i = int(np.nanargmax(f1s[:-1]))
    return float(thr[i]), float(f1s[i])


def _inspection_capture_curve(y_true: np.ndarray, scores: np.ndarray, budgets=(0.05, 0.1, 0.2, 0.3)) -> dict:
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    n = len(y_true)
    n_pos = int(y_true.sum())
    out = {}
    for b in budgets:
        k = max(1, int(round(b * n)))
        caught = int(y_sorted[:k].sum())
        out[f"budget_{int(b*100)}pct"] = {
            "inspected": k,
            "defects_caught": caught,
            "capture_rate": float(caught / n_pos) if n_pos else float("nan"),
            "precision_at_budget": float(caught / k),
        }
    # full curve for plotting
    cum = np.cumsum(y_sorted) / max(n_pos, 1)
    frac = np.arange(1, n + 1) / n
    out["_curve"] = {"inspected_frac": frac.tolist(), "capture_rate": cum.tolist()}
    return out


def _risk_scores(proba: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Product-style severity: P(defect) * (0.5 + 0.5 * clipped area proxy)."""
    sev = 0.5 + 0.5 * np.clip(areas * 20.0, 0.0, 1.0)
    return np.clip(proba * sev, 0.0, 1.0)


def _fit_models(X_train: np.ndarray, y_train: np.ndarray):
    models = {}
    # IsolationForest: score higher = more anomalous (negate decision_function)
    if_neg = IsolationForest(n_estimators=200, contamination="auto", random_state=SEED)
    X_ok = X_train[y_train == 0]
    if_neg.fit(X_ok if len(X_ok) else X_train)
    models["isolation_forest"] = ("anomaly", if_neg)

    pipe_lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
        ]
    )
    pipe_lr.fit(X_train, y_train)
    models["logistic_regression"] = ("proba", pipe_lr)

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    models["random_forest"] = ("proba", rf)

    gb = GradientBoostingClassifier(random_state=SEED)
    gb.fit(X_train, y_train)
    models["gradient_boosting"] = ("proba", gb)
    return models


def _score_model(kind: str, model, X: np.ndarray) -> np.ndarray:
    if kind == "anomaly":
        return -model.decision_function(X)
    proba = model.predict_proba(X)[:, 1]
    return proba


def _eval_split(name: str, models, X: np.ndarray, y: np.ndarray, areas: np.ndarray, thr_map: dict | None) -> dict:
    report = {"n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()), "models": {}}
    thr_map = thr_map or {}
    for mname, (kind, model) in models.items():
        scores = _score_model(kind, model, X)
        if kind == "proba":
            risk = _risk_scores(scores, areas)
        else:
            # normalize anomaly scores to [0,1] via rank for risk curve
            ranks = scores.argsort().argsort().astype(float) / max(len(scores) - 1, 1)
            risk = _risk_scores(ranks, areas)

        metrics = {
            "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else float("nan"),
            "pr_auc": float(average_precision_score(y, scores)) if len(np.unique(y)) > 1 else float("nan"),
            "bootstrap_roc_auc": _bootstrap_auc(y, scores),
        }
        if mname in thr_map:
            thr = thr_map[mname]
        else:
            thr, _ = _best_f1_threshold(y, scores)
        pred = (scores >= thr).astype(int)
        metrics["threshold"] = float(thr)
        metrics["f1"] = float(f1_score(y, pred, zero_division=0))
        metrics["precision"] = float(((pred == 1) & (y == 1)).sum() / max(pred.sum(), 1))
        metrics["recall"] = float(((pred == 1) & (y == 1)).sum() / max(y.sum(), 1))
        capt = _inspection_capture_curve(y, risk)
        metrics["inspection_capture"] = {k: v for k, v in capt.items() if not k.startswith("_")}
        metrics["random_capture_at_10pct"] = 0.10
        report["models"][mname] = metrics
        report.setdefault("_curves", {})[mname] = capt.get("_curve")
    return report


def _plot_all_figures(models, X_test, y_test, test_report: dict, transfer: dict, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for mname, (kind, model) in models.items():
        scores = _score_model(kind, model, X_test)
        fpr, tpr, _ = roc_curve(y_test, scores)
        auc = roc_auc_score(y_test, scores)
        ax.plot(fpr, tpr, label=f"{mname} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC — KolektorSDD2 official test set")
    ax.legend(fontsize=8)
    p = out_dir / "fig1_ksdd2_roc.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)))

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    proposed = "gradient_boosting"
    curve = test_report.get("_curves", {}).get(proposed) or {"inspected_frac": [0, 1], "capture_rate": [0, 1]}
    ax.plot(curve["inspected_frac"], curve["capture_rate"], label="GB risk-ranked", lw=2)
    ax.plot([0, 1], [0, 1], "k--", label="random inspection", lw=1)
    ax.set_xlabel("Inspection budget (fraction of parts)")
    ax.set_ylabel("Defect capture rate")
    ax.set_title("Risk-ranked visual inspection planning (KSDD2 test)")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    p = out_dir / "fig2_inspection_capture.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)))

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    budgets = ["budget_5pct", "budget_10pct", "budget_20pct", "budget_30pct"]
    x = np.arange(len(budgets))
    width = 0.2
    for i, mname in enumerate(["isolation_forest", "logistic_regression", "random_forest", "gradient_boosting"]):
        vals = [test_report["models"][mname]["inspection_capture"][b]["capture_rate"] for b in budgets]
        ax.bar(x + (i - 1.5) * width, vals, width, label=mname)
    ax.set_xticks(x)
    ax.set_xticklabels(["5%", "10%", "20%", "30%"])
    ax.set_ylabel("Defect capture rate")
    ax.set_xlabel("Inspection budget")
    ax.set_title("Capture vs budget — KSDD2 held-out")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    p = out_dir / "fig3_budget_bars.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)))

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    names = list(transfer.get("models", {}))
    aucs = [transfer["models"][n]["roc_auc"] for n in names]
    ax.barh(names, aucs, color="#2a6f97")
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("ROC-AUC")
    ax.set_title("External domain transfer → Magnetic Tile")
    p = out_dir / "fig4_external_transfer_auc.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)))
    return paths


def run(skip_download: bool = False) -> dict:
    t0 = time.perf_counter()
    if not skip_download:
        if not (KSDD2 / "train").exists() or not (MTILE / "MT_Free").exists():
            import importlib.util

            spec = importlib.util.spec_from_file_location(
                "download_public_data", ROOT / "scripts" / "download_public_data.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            mod.main()

    if not (KSDD2 / "train").exists():
        raise FileNotFoundError("KolektorSDD2 missing; run scripts/download_public_data.py")

    train_s = _load_ksdd2_split("train")
    test_s = _load_ksdd2_split("test")
    mt_s = _load_magnetic_tile()

    # Calibration holdout from train for threshold selection (no test leakage)
    y_train_all = np.asarray([s.label for s in train_s])
    idx = np.arange(len(train_s))
    fit_idx, cal_idx = train_test_split(
        idx, test_size=0.2, random_state=SEED, stratify=y_train_all
    )
    fit_s = [train_s[i] for i in fit_idx]
    cal_s = [train_s[i] for i in cal_idx]

    print(f"featurize fit={len(fit_s)} cal={len(cal_s)} test={len(test_s)} mt={len(mt_s)}")
    X_fit, y_fit, a_fit = _featurize(fit_s)
    X_cal, y_cal, a_cal = _featurize(cal_s)
    X_test, y_test, a_test = _featurize(test_s)

    models = _fit_models(X_fit, y_fit)

    # thresholds from calibration only
    thr_map = {}
    for mname, (kind, model) in models.items():
        scores = _score_model(kind, model, X_cal)
        thr, _ = _best_f1_threshold(y_cal, scores)
        thr_map[mname] = thr

    cal_report = _eval_split("ksdd2_calibration", models, X_cal, y_cal, a_cal, thr_map)
    test_report = _eval_split("ksdd2_heldout_test", models, X_test, y_test, a_test, thr_map)

    transfer_report = {"n": 0, "models": {}}
    mt_indomain = {"n": 0, "models": {}}
    if mt_s:
        X_mt, y_mt, a_mt = _featurize(mt_s)
        transfer_report = _eval_split("magnetic_tile_zeroshot", models, X_mt, y_mt, a_mt, thr_map)
        # in-domain MT stratified split (same software stack, different domain)
        mt_fit_i, mt_te_i = train_test_split(
            np.arange(len(mt_s)), test_size=0.3, random_state=SEED, stratify=y_mt
        )
        mt_models = _fit_models(X_mt[mt_fit_i], y_mt[mt_fit_i])
        mt_thr = {}
        # small cal from train
        sub_fit, sub_cal = train_test_split(
            mt_fit_i, test_size=0.2, random_state=SEED, stratify=y_mt[mt_fit_i]
        )
        for mname, (kind, model) in mt_models.items():
            scores = _score_model(kind, model, X_mt[sub_cal])
            mt_thr[mname], _ = _best_f1_threshold(y_mt[sub_cal], scores)
        mt_indomain = _eval_split(
            "magnetic_tile_indomain", mt_models, X_mt[mt_te_i], y_mt[mt_te_i], a_mt[mt_te_i], mt_thr
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    fig_dir = RESULTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_paths = _plot_all_figures(
        models, X_test, y_test, test_report, transfer_report if transfer_report.get("n") else test_report, fig_dir
    )
    # drop ephemeral plot curves from persisted JSON
    for rep in (cal_report, test_report, transfer_report, mt_indomain):
        rep.pop("_curves", None)

    # Load provenance if present
    prov_path = ROOT / "data" / "real" / "provenance.json"
    provenance = json.loads(prov_path.read_text()) if prov_path.exists() else {}

    proposed = "gradient_boosting"
    headline = test_report["models"][proposed]
    results = {
        "product": "iran-yasa",
        "maturity_level": 5,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "seed": SEED,
        "claim_scope": (
            "Offline visual surface-defect screening and risk-ranked inspection planning "
            "on public industrial images. Not plant deployment, not closed-loop reject control, "
            "not API 580/581 RBI certification, not corrosion remaining-life estimation."
        ),
        "differentiation": {
            "techinco-RBI": "tabular integrity/RBI risk-matrix screening — not used here",
            "corrosion-60ta": "corrosion rate / remaining-life prioritization — not used here",
            "iran-yasa": "image-based surface-defect detection + risk-ranked visual QC triage",
        },
        "datasets": {
            "primary": {
                "name": "KolektorSDD2",
                "path": "data/real/kolektorsdd2",
                "licence": "CC BY-NC-SA 4.0",
                "url": "https://go.vicos.si/kolektorsdd2",
                "page": "https://www.vicos.si/resources/kolektorsdd2/",
                "n_train": len(train_s),
                "n_test": len(test_s),
                "n_fit": len(fit_s),
                "n_calibration": len(cal_s),
            },
            "external": {
                "name": "Magnetic Tile Defect",
                "path": "data/real/magnetic-tile",
                "licence": "Research use (repository terms); cite Huang et al.",
                "url": "https://github.com/abin24/Magnetic-tile-defect-datasets.",
                "n": len(mt_s),
            },
            "provenance": provenance,
        },
        "baselines": ["isolation_forest", "logistic_regression", "random_forest"],
        "proposed_model": proposed,
        "ksdd2_calibration": cal_report,
        "ksdd2_heldout_test": test_report,
        "magnetic_tile_zeroshot_transfer": transfer_report,
        "magnetic_tile_indomain": mt_indomain,
        "headline_metrics": {
            "heldout_roc_auc": headline["roc_auc"],
            "heldout_pr_auc": headline["pr_auc"],
            "heldout_f1": headline["f1"],
            "heldout_bootstrap_roc_auc_95ci": headline["bootstrap_roc_auc"],
            "capture_at_10pct_budget": headline["inspection_capture"]["budget_10pct"]["capture_rate"],
            "capture_at_20pct_budget": headline["inspection_capture"]["budget_20pct"]["capture_rate"],
            "external_zeroshot_roc_auc": transfer_report.get("models", {}).get(proposed, {}).get("roc_auc"),
            "external_indomain_roc_auc": mt_indomain.get("models", {}).get(proposed, {}).get("roc_auc"),
        },
        "figures": fig_paths,
        "limits": [
            "KolektorSDD2 and Magnetic Tile are not Iran Yasa rubber compounds; domain shift remains.",
            "Classical texture features + tree/linear classifiers — not a substitute for fine-tuned YOLO on plant images.",
            "Zero-shot transfer AUC is expected to degrade; report both zeroshot and in-domain MT results.",
            "No line-pace PLC/camera integration, no 72 h shadow mode, no closed-loop reject actuation.",
            "CC BY-NC-SA restricts commercial redistribution of KolektorSDD2; research evaluation only.",
        ],
        "reproduce": "python -m ai.validation.public_surface_eval",
    }

    out_json = RESULTS / "results.json"
    # strip heavy curve arrays from nested copies for a lean headline file? keep full for manuscript match
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["headline_metrics"], indent=2))
    print(f"wrote {out_json}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    # ensure repo root on path when run as module
    os.chdir(ROOT)
    run(skip_download=args.skip_download)


if __name__ == "__main__":
    main()
