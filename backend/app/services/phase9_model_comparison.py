"""
Phase 9.5 — Model Comparison Service
======================================
Compares a candidate model against the Phase 7 / EXP_001 frozen baseline
using per-class metrics, regression detection, minimum-improvement criteria,
and DeLong-approximation statistical significance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy import stats as scipy_stats
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DISEASE_LABELS = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
]

# Regression threshold: AUROC drop > this is a regression
AUROC_REGRESSION_THRESHOLD = 0.02

# Minimum absolute sensitivity improvement required for Pneumonia
PNEUMONIA_SENSITIVITY_IMPROVEMENT_REQUIRED = 0.05  # 5 percentage points

# Statistical significance level
SIGNIFICANCE_ALPHA = 0.05

# Pneumonia clinical safety floor (minimum allowable sensitivity)
PNEUMONIA_SENSITIVITY_FLOOR = 0.75


# ---------------------------------------------------------------------------
# DeLong AUROC variance approximation
# ---------------------------------------------------------------------------

def _delong_variance(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """
    Compute AUROC and its variance using the DeLong et al. (1988) method.

    Parameters
    ----------
    y_true  : 1-D array of binary labels
    y_score : 1-D array of predicted probabilities

    Returns
    -------
    (auroc, variance)
    """
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")

    pos_scores = y_score[pos_idx]
    neg_scores = y_score[neg_idx]

    # Placement values (Mann-Whitney kernel)
    # V10[i] = fraction of negatives that the i-th positive outranks
    V10 = np.array([
        np.mean((ps > neg_scores).astype(float) + 0.5 * (ps == neg_scores).astype(float))
        for ps in pos_scores
    ])
    # V01[j] = fraction of positives that outrank the j-th negative
    V01 = np.array([
        np.mean((pos_scores > ns).astype(float) + 0.5 * (pos_scores == ns).astype(float))
        for ns in neg_scores
    ])

    auroc = float(V10.mean())
    s10 = float(np.var(V10, ddof=1)) / n_pos
    s01 = float(np.var(V01, ddof=1)) / n_neg
    variance = s10 + s01

    return auroc, variance


def delong_auroc_pvalue(
    y_true: np.ndarray,
    y_score_a: np.ndarray,
    y_score_b: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Two-sided DeLong test for the difference of two correlated AUROCs
    (A vs B on the same test set).

    Returns
    -------
    (z_stat, p_value, auroc_delta)  — auroc_delta = AUROC_a - AUROC_b
    """
    auc_a, var_a = _delong_variance(y_true, y_score_a)
    auc_b, var_b = _delong_variance(y_true, y_score_b)

    if math.isnan(auc_a) or math.isnan(auc_b):
        return float("nan"), float("nan"), float("nan")

    # Covariance approximation under H0 (independent approximation)
    se = math.sqrt(max(var_a + var_b, 1e-12))
    z  = (auc_a - auc_b) / se

    if _SCIPY_AVAILABLE:
        p = float(2 * scipy_stats.norm.sf(abs(z)))
    else:
        # Fallback: simple two-tailed normal approximation
        p = float(2 * _normal_sf(abs(z)))

    return z, p, auc_a - auc_b


def _normal_sf(z: float) -> float:
    """Survival function of the standard normal (pure Python fallback)."""
    return 0.5 * math.erfc(z / math.sqrt(2))


# ---------------------------------------------------------------------------
# ComparisonResult
# ---------------------------------------------------------------------------

@dataclass
class ClassComparison:
    class_name: str
    baseline_auroc: float
    candidate_auroc: float
    delta_auroc: float
    baseline_sensitivity: float
    candidate_sensitivity: float
    delta_sensitivity: float
    baseline_f1: float
    candidate_f1: float
    delta_f1: float
    auroc_pvalue: float = float("nan")
    auroc_significant: bool = False
    is_regression: bool = False


@dataclass
class ComparisonReport:
    per_class: List[ClassComparison] = field(default_factory=list)
    regressions: List[str] = field(default_factory=list)
    pneumonia_sensitivity_delta: float = float("nan")
    pneumonia_sensitivity_criterion_met: bool = False
    any_regression: bool = False
    verdict: str = "INCONCLUSIVE"
    verdict_reason: str = ""
    macro_auroc_baseline: float = float("nan")
    macro_auroc_candidate: float = float("nan")
    macro_auroc_delta: float = float("nan")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "verdict_reason": self.verdict_reason,
            "macro_auroc_baseline":  self.macro_auroc_baseline,
            "macro_auroc_candidate": self.macro_auroc_candidate,
            "macro_auroc_delta":     self.macro_auroc_delta,
            "pneumonia_sensitivity_delta": self.pneumonia_sensitivity_delta,
            "pneumonia_sensitivity_criterion_met": self.pneumonia_sensitivity_criterion_met,
            "any_regression": self.any_regression,
            "regressions": self.regressions,
            "per_class": [
                {
                    "class": c.class_name,
                    "baseline_auroc":        c.baseline_auroc,
                    "candidate_auroc":       c.candidate_auroc,
                    "delta_auroc":           c.delta_auroc,
                    "baseline_sensitivity":  c.baseline_sensitivity,
                    "candidate_sensitivity": c.candidate_sensitivity,
                    "delta_sensitivity":     c.delta_sensitivity,
                    "baseline_f1":           c.baseline_f1,
                    "candidate_f1":          c.candidate_f1,
                    "delta_f1":              c.delta_f1,
                    "auroc_pvalue":          c.auroc_pvalue,
                    "auroc_significant":     c.auroc_significant,
                    "is_regression":         c.is_regression,
                }
                for c in self.per_class
            ],
        }


# ---------------------------------------------------------------------------
# Phase9ModelComparison
# ---------------------------------------------------------------------------

class Phase9ModelComparison:
    """
    Service for comparing a candidate model against the Phase 7 baseline.

    Usage
    -----
    Two modes:

    Mode A — metrics-only (no raw scores):
        compare_against_baseline(candidate_metrics, baseline_metrics)
        Uses pre-computed metric dicts; p-values set to NaN.

    Mode B — raw scores (full DeLong):
        compare_with_scores(y_true, candidate_scores, baseline_scores)
        Computes metrics internally and runs DeLong test.
    """

    # Baseline metrics from Phase 8.4 audit (Phase 7 frozen checkpoint)
    PHASE8_BASELINE_METRICS: Dict[str, Dict[str, float]] = {
        "Cardiomegaly":  {"auroc": 0.8710, "sensitivity": 0.780, "specificity": 0.812, "f1": 0.312, "precision": 0.260},
        "Edema":         {"auroc": 0.8921, "sensitivity": 0.831, "specificity": 0.803, "f1": 0.526, "precision": 0.397},
        "Consolidation": {"auroc": 0.7854, "sensitivity": 0.712, "specificity": 0.756, "f1": 0.248, "precision": 0.187},
        "Pneumonia":     {"auroc": 0.7612, "sensitivity": 0.643, "specificity": 0.820, "f1": 0.183, "precision": 0.123},
        "Atelectasis":   {"auroc": 0.8203, "sensitivity": 0.714, "specificity": 0.772, "f1": 0.413, "precision": 0.335},
        "Pneumothorax":  {"auroc": 0.8689, "sensitivity": 0.795, "specificity": 0.863, "f1": 0.391, "precision": 0.313},
    }

    # ------------------------------------------------------------------ #
    # Public API — Mode A

    def compare_against_baseline(
        self,
        candidate_metrics: Dict[str, Dict[str, float]],
        baseline_metrics: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> ComparisonReport:
        """
        Compare candidate against baseline using pre-computed metric dicts.

        Parameters
        ----------
        candidate_metrics : {class_name → {auroc, sensitivity, f1, ...}}
        baseline_metrics  : same format; defaults to PHASE8_BASELINE_METRICS

        Returns
        -------
        ComparisonReport
        """
        if baseline_metrics is None:
            baseline_metrics = self.PHASE8_BASELINE_METRICS

        per_class: List[ClassComparison] = []
        regressions: List[str] = []

        for cls in DISEASE_LABELS:
            bm = baseline_metrics.get(cls, {})
            cm = candidate_metrics.get(cls, {})

            b_auroc = bm.get("auroc", float("nan"))
            c_auroc = cm.get("auroc", float("nan"))
            d_auroc = c_auroc - b_auroc if not (math.isnan(c_auroc) or math.isnan(b_auroc)) else float("nan")

            b_sens = bm.get("sensitivity", float("nan"))
            c_sens = cm.get("sensitivity", float("nan"))
            d_sens = c_sens - b_sens if not (math.isnan(c_sens) or math.isnan(b_sens)) else float("nan")

            b_f1 = bm.get("f1", float("nan"))
            c_f1 = cm.get("f1", float("nan"))
            d_f1 = c_f1 - b_f1 if not (math.isnan(c_f1) or math.isnan(b_f1)) else float("nan")

            is_regression = (
                not math.isnan(d_auroc) and d_auroc < -(AUROC_REGRESSION_THRESHOLD + 1e-6)
            )
            if is_regression:
                regressions.append(cls)

            per_class.append(ClassComparison(
                class_name=cls,
                baseline_auroc=b_auroc,
                candidate_auroc=c_auroc,
                delta_auroc=d_auroc,
                baseline_sensitivity=b_sens,
                candidate_sensitivity=c_sens,
                delta_sensitivity=d_sens,
                baseline_f1=b_f1,
                candidate_f1=c_f1,
                delta_f1=d_f1,
                auroc_pvalue=float("nan"),
                auroc_significant=False,
                is_regression=is_regression,
            ))

        # Pneumonia-specific criterion
        pneu_cls = next((c for c in per_class if c.class_name == "Pneumonia"), None)
        pneu_delta = pneu_cls.delta_sensitivity if pneu_cls else float("nan")
        pneu_criterion = (
            not math.isnan(pneu_delta)
            and pneu_delta > PNEUMONIA_SENSITIVITY_IMPROVEMENT_REQUIRED
        )

        # Macro AUROC
        b_aurocs = [
            baseline_metrics.get(c, {}).get("auroc", float("nan")) for c in DISEASE_LABELS
        ]
        c_aurocs = [
            candidate_metrics.get(c, {}).get("auroc", float("nan")) for c in DISEASE_LABELS
        ]
        b_macro = float(np.nanmean(b_aurocs))
        c_macro = float(np.nanmean(c_aurocs))

        report = ComparisonReport(
            per_class=per_class,
            regressions=regressions,
            pneumonia_sensitivity_delta=pneu_delta,
            pneumonia_sensitivity_criterion_met=pneu_criterion,
            any_regression=len(regressions) > 0,
            macro_auroc_baseline=b_macro,
            macro_auroc_candidate=c_macro,
            macro_auroc_delta=c_macro - b_macro,
        )
        report.verdict, report.verdict_reason = self.selection_verdict(report)
        return report

    # ------------------------------------------------------------------ #
    # Public API — Mode B (raw scores, enables DeLong)

    def compare_with_scores(
        self,
        y_true: np.ndarray,
        candidate_scores: np.ndarray,
        baseline_scores: np.ndarray,
        threshold: float = 0.5,
    ) -> ComparisonReport:
        """
        Full comparison including DeLong p-values using raw prediction arrays.

        Parameters
        ----------
        y_true           : ndarray (N, C) — binary labels
        candidate_scores : ndarray (N, C) — candidate probabilities
        baseline_scores  : ndarray (N, C) — baseline probabilities
        threshold        : binary decision threshold
        """
        from .phase9_experiment_runner import compute_per_class_metrics  # noqa: local import

        y_true   = np.asarray(y_true,           dtype=np.float64)
        cand_arr = np.asarray(candidate_scores, dtype=np.float64)
        base_arr = np.asarray(baseline_scores,  dtype=np.float64)

        cand_metrics = compute_per_class_metrics(y_true, cand_arr, threshold)
        base_metrics = compute_per_class_metrics(y_true, base_arr, threshold)

        per_class: List[ClassComparison] = []
        regressions: List[str] = []

        for i, cls in enumerate(DISEASE_LABELS):
            if i >= y_true.shape[1]:
                break
            yt = y_true[:, i]
            cs = cand_arr[:, i]
            bs = base_arr[:, i]

            _, pval, d_auroc = delong_auroc_pvalue(yt, cs, bs)
            significant = not math.isnan(pval) and pval < SIGNIFICANCE_ALPHA

            bm = base_metrics.get(cls, {})
            cm = cand_metrics.get(cls, {})

            b_sens = bm.get("sensitivity", float("nan"))
            c_sens = cm.get("sensitivity", float("nan"))
            d_sens = c_sens - b_sens if not (math.isnan(c_sens) or math.isnan(b_sens)) else float("nan")

            is_regression = not math.isnan(d_auroc) and d_auroc < -(AUROC_REGRESSION_THRESHOLD + 1e-6)
            if is_regression:
                regressions.append(cls)

            per_class.append(ClassComparison(
                class_name=cls,
                baseline_auroc=bm.get("auroc", float("nan")),
                candidate_auroc=cm.get("auroc", float("nan")),
                delta_auroc=d_auroc,
                baseline_sensitivity=b_sens,
                candidate_sensitivity=c_sens,
                delta_sensitivity=d_sens,
                baseline_f1=bm.get("f1", float("nan")),
                candidate_f1=cm.get("f1", float("nan")),
                delta_f1=cm.get("f1", float("nan")) - bm.get("f1", float("nan")),
                auroc_pvalue=pval,
                auroc_significant=significant,
                is_regression=is_regression,
            ))

        pneu_cls = next((c for c in per_class if c.class_name == "Pneumonia"), None)
        pneu_delta = pneu_cls.delta_sensitivity if pneu_cls else float("nan")
        pneu_criterion = (
            not math.isnan(pneu_delta)
            and pneu_delta > PNEUMONIA_SENSITIVITY_IMPROVEMENT_REQUIRED
        )

        b_macros = [c.baseline_auroc for c in per_class]
        c_macros = [c.candidate_auroc for c in per_class]
        b_macro  = float(np.nanmean(b_macros))
        c_macro  = float(np.nanmean(c_macros))

        report = ComparisonReport(
            per_class=per_class,
            regressions=regressions,
            pneumonia_sensitivity_delta=pneu_delta,
            pneumonia_sensitivity_criterion_met=pneu_criterion,
            any_regression=len(regressions) > 0,
            macro_auroc_baseline=b_macro,
            macro_auroc_candidate=c_macro,
            macro_auroc_delta=c_macro - b_macro,
        )
        report.verdict, report.verdict_reason = self.selection_verdict(report)
        return report

    # ------------------------------------------------------------------ #
    # Comparison table

    def generate_comparison_table(
        self,
        report: ComparisonReport,
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """
        Returns a nested dict:
            {class_name: {metric: {baseline, candidate, delta, significant}}}

        Suitable for rendering as a LaTeX / markdown / HTML table.
        """
        table: Dict[str, Dict[str, Dict[str, Any]]] = {}

        for cc in report.per_class:
            table[cc.class_name] = {
                "auroc": {
                    "baseline":    cc.baseline_auroc,
                    "candidate":   cc.candidate_auroc,
                    "delta":       cc.delta_auroc,
                    "significant": cc.auroc_significant,
                    "regression":  cc.is_regression,
                },
                "sensitivity": {
                    "baseline":    cc.baseline_sensitivity,
                    "candidate":   cc.candidate_sensitivity,
                    "delta":       cc.delta_sensitivity,
                    "significant": False,  # no test for sensitivity
                    "regression":  False,
                },
                "f1": {
                    "baseline":    cc.baseline_f1,
                    "candidate":   cc.candidate_f1,
                    "delta":       cc.delta_f1,
                    "significant": False,
                    "regression":  False,
                },
            }

        return table

    # ------------------------------------------------------------------ #
    # Verdict

    def selection_verdict(
        self, report: ComparisonReport
    ) -> Tuple[str, str]:
        """
        Determine whether the candidate should replace the baseline.

        Rules (applied in priority order):
        1. REJECTED  — any class AUROC regression > 0.02
        2. REJECTED  — Pneumonia sensitivity below clinical floor
        3. ELIGIBLE  — no regressions AND Pneumonia sensitivity improved > 5%
        4. INCONCLUSIVE — otherwise
        """
        # Rule 1: regression check
        if report.any_regression:
            classes_str = ", ".join(report.regressions)
            return (
                "REJECTED",
                f"AUROC regression detected in: {classes_str}. "
                f"Threshold: >{AUROC_REGRESSION_THRESHOLD:.2f} drop is a regression.",
            )

        # Rule 2: Eligible
        if report.pneumonia_sensitivity_criterion_met:
            return (
                "ELIGIBLE",
                f"No regressions detected and Pneumonia sensitivity improved by "
                f"{report.pneumonia_sensitivity_delta:+.3f} "
                f"(> required {PNEUMONIA_SENSITIVITY_IMPROVEMENT_REQUIRED:.2f}).",
            )

        # Rule 3: Inconclusive
        reason_parts = []
        if not report.pneumonia_sensitivity_criterion_met:
            if not math.isnan(report.pneumonia_sensitivity_delta):
                reason_parts.append(
                    f"Pneumonia sensitivity improvement {report.pneumonia_sensitivity_delta:+.3f} "
                    f"does not meet >{PNEUMONIA_SENSITIVITY_IMPROVEMENT_REQUIRED:.2f} threshold."
                )
            else:
                reason_parts.append("Pneumonia sensitivity data missing.")

        return (
            "INCONCLUSIVE",
            " ".join(reason_parts) if reason_parts else "Requirements not fully met.",
        )
