"""
Scientific 4-Arm Research Evaluation Framework for Hybrid Clinical AI.

Compares:
1. ML-only baseline (`ml_only`)
2. Secondary AI-only (`ai_only`)
3. Agreement-only subset (`agreement_only`: ML positive AND AI supports)
4. Full Hybrid Evidence policy (`hybrid_policy`: positive OR disagreement routed for review)

Enforces patient-level dataset split validation and cluster bootstrapping by `patient_id`.
Never claims improvement empirically unless supported by held-out metrics.
"""

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np


def enforce_patient_level_separation(
    development_patient_ids: Iterable[str],
    evaluation_patient_ids: Iterable[str],
) -> None:
    """Fails closed if any patient appears in both development and held-out evaluation splits."""
    overlap = set(development_patient_ids) & set(evaluation_patient_ids)
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(
            f"Patient leakage detected between splits ({len(overlap)} shared IDs, sample={sample})."
        )


def _safe_div(num: float, den: float) -> Optional[float]:
    return (num / den) if den > 0 else None


def compute_binary_confusion_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Optional[Sequence[float]] = None,
) -> Dict[str, Optional[float]]:
    """Computes diagnostic contingency table metrics + AUROC/AUPRC/ECE when continuous probabilities exist."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.size == 0 or yt.size != yp.size:
        return {
            "n": 0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "sensitivity": None,
            "specificity": None,
            "precision": None,
            "npv": None,
            "fpr": None,
            "fnr": None,
            "auroc": None,
            "auprc": None,
            "brier_score": None,
            "ece": None,
        }

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    auroc: Optional[float] = None
    auprc: Optional[float] = None
    brier: Optional[float] = None
    ece: Optional[float] = None

    if y_prob is not None and len(y_prob) == len(yt):
        probs = np.asarray(y_prob, dtype=float)
        if np.all(np.isfinite(probs)):
            brier = float(np.mean((probs - yt) ** 2))
            ece = _compute_ece(yt, probs, n_bins=10)
            if np.any(yt == 1) and np.any(yt == 0):
                auroc = _compute_auroc(yt, probs)
                auprc = _compute_auprc(yt, probs)

    return {
        "n": int(yt.size),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "precision": _safe_div(tp, tp + fp),
        "npv": _safe_div(tn, tn + fn),
        "fpr": _safe_div(fp, fp + tn),
        "fnr": _safe_div(fn, fn + tp),
        "auroc": auroc,
        "auprc": auprc,
        "brier_score": brier,
        "ece": ece,
    }


def _compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    n_pos = float(np.sum(yt == 1))
    n_neg = float(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    tps = np.cumsum(yt == 1) / n_pos
    fps = np.cumsum(yt == 0) / n_neg
    tps = np.concatenate(([0.0], tps))
    fps = np.concatenate(([0.0], fps))
    return float(np.trapezoid(tps, fps) if hasattr(np, "trapezoid") else np.trapz(tps, fps))


def _compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    n_pos = float(np.sum(yt == 1))
    if n_pos == 0:
        return 0.0
    tps = np.cumsum(yt == 1)
    precisions = tps / np.arange(1, yt.size + 1)
    recalls = tps / n_pos
    prev_r = 0.0
    area = 0.0
    for r, p in zip(recalls, precisions):
        area += (r - prev_r) * p
        prev_r = float(r)
    return float(area)


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y_true.size)
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        if b_idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def compute_cohens_kappa(y_a: Sequence[int], y_b: Sequence[int]) -> Optional[float]:
    """Computes inter-rater agreement Cohen's kappa between ML binary call and secondary AI."""
    a = np.asarray(y_a, dtype=int)
    b = np.asarray(y_b, dtype=int)
    n = a.size
    if n == 0 or n != b.size:
        return None
    po = float(np.mean(a == b))
    p_a_pos = float(np.mean(a == 1))
    p_b_pos = float(np.mean(b == 1))
    pe = (p_a_pos * p_b_pos) + ((1.0 - p_a_pos) * (1.0 - p_b_pos))
    if abs(1.0 - pe) < 1e-12:
        return None
    return float((po - pe) / (1.0 - pe))


def patient_cluster_bootstrap_ci(
    records: Sequence[Dict[str, Any]],
    metric_fn: Callable[[Sequence[Dict[str, Any]]], Optional[float]],
    *,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    """Resamples patient clusters with replacement to produce 95% empirical confidence intervals."""
    if not records:
        return {"estimate": None, "ci_lower": None, "ci_upper": None}

    estimate = metric_fn(records)
    by_patient: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        pid = str(rec["patient_id"])
        by_patient.setdefault(pid, []).append(rec)

    patient_ids = sorted(by_patient.keys())
    if len(patient_ids) < 2:
        return {"estimate": estimate, "ci_lower": estimate, "ci_upper": estimate}

    rng = np.random.default_rng(seed)
    boot_vals: List[float] = []
    for _ in range(n_bootstrap):
        sampled_pids = rng.choice(patient_ids, size=len(patient_ids), replace=True)
        boot_sample: List[Dict[str, Any]] = []
        for pid in sampled_pids:
            boot_sample.extend(by_patient[str(pid)])
        val = metric_fn(boot_sample)
        if val is not None and math.isfinite(val):
            boot_vals.append(float(val))

    if not boot_vals:
        return {"estimate": estimate, "ci_lower": None, "ci_upper": None}

    return {
        "estimate": estimate,
        "ci_lower": float(np.percentile(boot_vals, 2.5)),
        "ci_upper": float(np.percentile(boot_vals, 97.5)),
    }


def evaluate_four_arm_hybrid_study(
    records: Sequence[Dict[str, Any]],
    *,
    dev_patient_ids: Optional[Iterable[str]] = None,
    n_bootstrap: int = 200,
) -> Dict[str, Any]:
    """
    Evaluates a held-out adjudicated dataset across the 4 comparative research arms.

    Expected record keys:
      - patient_id: str
      - disease: str
      - y_true: int (0 or 1, adjudicated ground truth)
      - ml_positive: int (0 or 1)
      - ml_prob: Optional[float] (probability from eligible ML model, if available)
      - ai_supports: int (0 or 1; qualitative SUPPORTS -> 1)
      - subgroup: Optional[str] (e.g. 'AP', 'PA', 'portable')
    """
    if dev_patient_ids is not None:
        enforce_patient_level_separation(
            dev_patient_ids, [str(r["patient_id"]) for r in records]
        )

    arms = {
        "ml_only": lambda rs: [int(r["ml_positive"]) for r in rs],
        "ai_only": lambda rs: [int(r["ai_supports"]) for r in rs],
        "agreement_only": lambda rs: [
            1 if (int(r["ml_positive"]) == 1 and int(r["ai_supports"]) == 1) else 0
            for r in rs
        ],
        "full_hybrid_policy": lambda rs: [
            1 if (int(r["ml_positive"]) == 1 or int(r["ai_supports"]) == 1) else 0
            for r in rs
        ],
    }

    arm_results: Dict[str, Any] = {}
    yt = [int(r["y_true"]) for r in records]
    ml_probs = [float(r["ml_prob"]) for r in records] if all("ml_prob" in r and r["ml_prob"] is not None for r in records) else None

    for arm_name, pred_builder in arms.items():
        yp = pred_builder(records)
        summary_metrics = compute_binary_confusion_metrics(
            yt, yp, y_prob=(ml_probs if arm_name == "ml_only" else None)
        )
        sens_ci = patient_cluster_bootstrap_ci(
            records,
            lambda sub, fn=pred_builder: compute_binary_confusion_metrics(
                [int(r["y_true"]) for r in sub], fn(sub)
            )["sensitivity"],
            n_bootstrap=n_bootstrap,
        )
        spec_ci = patient_cluster_bootstrap_ci(
            records,
            lambda sub, fn=pred_builder: compute_binary_confusion_metrics(
                [int(r["y_true"]) for r in sub], fn(sub)
            )["specificity"],
            n_bootstrap=n_bootstrap,
        )
        arm_results[arm_name] = {
            "metrics": summary_metrics,
            "bootstrap_95ci": {
                "sensitivity": sens_ci,
                "specificity": spec_ci,
            },
        }

    # Agreement statistics between ML-only and Secondary AI-only
    kappa = compute_cohens_kappa(
        [int(r["ml_positive"]) for r in records],
        [int(r["ai_supports"]) for r in records],
    )

    # Disease-specific breakdown
    diseases = sorted({str(r["disease"]) for r in records})
    per_disease: Dict[str, Any] = {}
    for disease in diseases:
        sub = [r for r in records if str(r["disease"]) == disease]
        sub_yt = [int(r["y_true"]) for r in sub]
        per_disease[disease] = {
            arm_name: compute_binary_confusion_metrics(sub_yt, pred_fn(sub))
            for arm_name, pred_fn in arms.items()
        }

    # Subgroup analysis
    subgroups = sorted({str(r.get("subgroup") or "unspecified") for r in records})
    per_subgroup: Dict[str, Any] = {}
    for sg in subgroups:
        sub = [r for r in records if str(r.get("subgroup") or "unspecified") == sg]
        sub_yt = [int(r["y_true"]) for r in sub]
        per_subgroup[sg] = {
            arm_name: compute_binary_confusion_metrics(sub_yt, pred_fn(sub))
            for arm_name, pred_fn in arms.items()
        }

    # Primary research question check: Agreement-only vs ML-only FPR/FNR deltas
    ml_fpr = arm_results["ml_only"]["metrics"]["fpr"]
    ag_fpr = arm_results["agreement_only"]["metrics"]["fpr"]
    ml_fnr = arm_results["ml_only"]["metrics"]["fnr"]
    ag_fnr = arm_results["agreement_only"]["metrics"]["fnr"]

    return {
        "n_records": len(records),
        "n_unique_patients": len({str(r["patient_id"]) for r in records}),
        "arms": arm_results,
        "inter_system_agreement": {"cohens_kappa": kappa},
        "per_disease": per_disease,
        "per_subgroup": per_subgroup,
        "research_question_tradeoff": {
            "agreement_vs_ml_fpr_delta": (
                (ag_fpr - ml_fpr) if (ag_fpr is not None and ml_fpr is not None) else None
            ),
            "agreement_vs_ml_fnr_delta": (
                (ag_fnr - ml_fnr) if (ag_fnr is not None and ml_fnr is not None) else None
            ),
            "interpretation_note": (
                "Empirical evaluation required on held-out external radiologist-adjudicated dataset; "
                "no clinical benefit is assumed without verified cohort results."
            ),
        },
    }
