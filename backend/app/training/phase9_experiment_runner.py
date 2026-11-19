"""
Phase 9.4 — Loss Function Experiment Runner
============================================
Design-only experiment framework (no actual GPU training).
Provides ExperimentConfig, pre-defined experiments, ExperimentRegistry,
and evaluation utilities (per-class metrics + bootstrap CIs).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy import stats as scipy_stats
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DISEASE_LABELS: List[str] = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
]

# NIH ChestX-ray14 class-imbalance positive weights for WeightedBCE (Phase 7)
# Computed as: (N_neg / N_pos) per class on the NIH training split used in Phase 7
NIH_POS_WEIGHTS: Dict[str, float] = {
    "Cardiomegaly":  39.4,
    "Edema":         47.7,
    "Consolidation": 23.0,
    "Pneumonia":     77.4,
    "Atelectasis":    8.7,
    "Pneumothorax":  20.1,
}

# Frozen Phase-7 baseline checkpoint (never retrain)
FROZEN_BASELINE_CHECKPOINT = (
    "models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth"
)
FROZEN_BASELINE_SHA256 = (
    "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class ExperimentStatus(str, Enum):
    DEFINED   = "DEFINED"
    RUNNING   = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED    = "FAILED"


# ---------------------------------------------------------------------------
# ExperimentConfig dataclass
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """Full specification for a single training experiment."""

    # Identity
    experiment_id: str                        # e.g. "EXP_001"
    loss_function: str                        # e.g. "WeightedBCE"
    loss_params: Dict[str, Any] = field(default_factory=dict)

    # Optimiser
    optimizer: str = "Adam"
    lr: float = 1e-4
    lr_schedule: Optional[str] = None        # None | "cosine_annealing"
    weight_decay: float = 1e-5

    # Data
    batch_size: int = 32
    preprocessing_variant: str = "direct_bilinear"   # Phase 9.1 variant IDs

    # Reproducibility
    random_seed: int = 42

    # Training
    max_epochs: int = 50
    early_stopping_patience: int = 5

    # Metadata
    notes: str = ""

    # Runtime state (populated by ExperimentRegistry)
    status: ExperimentStatus = ExperimentStatus.DEFINED
    best_val_checkpoint_path: Optional[str] = None
    final_metrics: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        d = dict(d)
        d["status"] = ExperimentStatus(d.get("status", "DEFINED"))
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, s: str) -> "ExperimentConfig":
        return cls.from_dict(json.loads(s))


# ---------------------------------------------------------------------------
# Pre-defined experiment configs
# ---------------------------------------------------------------------------

def _make_exp_001() -> ExperimentConfig:
    """
    EXP_001 — Weighted BCE Baseline
    Reproduction of Phase 7 configuration.
    **The frozen checkpoint IS the result; never retrain.**
    """
    return ExperimentConfig(
        experiment_id="EXP_001",
        loss_function="WeightedBCE",
        loss_params={
            "pos_weights": [
                NIH_POS_WEIGHTS[c] for c in DISEASE_LABELS
            ],
            # Per-class: [39.4, 47.7, 23.0, 77.4, 8.7, 20.1]
        },
        optimizer="Adam",
        lr=1e-4,
        lr_schedule=None,
        weight_decay=1e-5,
        batch_size=32,
        preprocessing_variant="direct_bilinear",
        random_seed=42,
        max_epochs=50,
        early_stopping_patience=5,
        status=ExperimentStatus.COMPLETED,
        best_val_checkpoint_path=FROZEN_BASELINE_CHECKPOINT,
        final_metrics={
            "val_auroc_macro": 0.819726,
            "sha256": FROZEN_BASELINE_SHA256,
        },
        notes=(
            "Phase 7 Weighted BCE baseline. Frozen checkpoint — do NOT retrain. "
            f"SHA-256: {FROZEN_BASELINE_SHA256}"
        ),
    )


def _make_exp_002() -> ExperimentConfig:
    """
    EXP_002 — Asymmetric Loss Experiment
    Ridnik et al. 2021 — ASL addresses the false-positive suppression problem
    through asymmetric gamma parameters (harder on negatives than positives).
    Requires letterbox preprocessing (Phase 9.1 finding).
    """
    return ExperimentConfig(
        experiment_id="EXP_002",
        loss_function="AsymmetricLoss",
        loss_params={
            "gamma_neg": 4.0,
            "gamma_pos": 0.0,
            "clip": 0.05,
        },
        optimizer="Adam",
        lr=3e-4,
        lr_schedule="cosine_annealing",
        weight_decay=1e-5,
        batch_size=32,
        preprocessing_variant="letterbox_bilinear",
        random_seed=42,
        max_epochs=50,
        early_stopping_patience=5,
        notes=(
            "Asymmetric Loss (Ridnik et al. 2021). "
            "gamma_neg=4 strongly suppresses easy negatives; gamma_pos=0 leaves "
            "positives unmodified. Clip=0.05 prevents probability-shifting from "
            "overwhelming the signal. Requires letterbox preprocessing."
        ),
    )


def _make_exp_003() -> ExperimentConfig:
    """
    EXP_003 — Focal Loss Experiment
    Lin et al. 2017 — FL down-weights easy examples by (1-p)^gamma factor.
    Standard alpha=0.25, gamma=2.0 from RetinaNet paper.
    Requires letterbox preprocessing (Phase 9.1 finding).
    """
    return ExperimentConfig(
        experiment_id="EXP_003",
        loss_function="FocalLoss",
        loss_params={
            "alpha": 0.25,
            "gamma": 2.0,
        },
        optimizer="Adam",
        lr=1e-4,
        lr_schedule="cosine_annealing",
        weight_decay=1e-5,
        batch_size=32,
        preprocessing_variant="letterbox_bilinear",
        random_seed=42,
        max_epochs=50,
        early_stopping_patience=5,
        notes=(
            "Focal Loss (Lin et al. 2017). alpha=0.25, gamma=2.0 (standard "
            "RetinaNet defaults). Cosine annealing LR schedule. "
            "Requires letterbox preprocessing."
        ),
    )


# Public accessors
EXP_001: ExperimentConfig = _make_exp_001()
EXP_002: ExperimentConfig = _make_exp_002()
EXP_003: ExperimentConfig = _make_exp_003()

PREDEFINED_EXPERIMENTS: List[ExperimentConfig] = [EXP_001, EXP_002, EXP_003]


# ---------------------------------------------------------------------------
# ExperimentRegistry
# ---------------------------------------------------------------------------

class ExperimentRegistry:
    """
    Persistent JSON registry for experiment configurations and results.
    Thread-safety: not thread-safe by design (single-process experiment manager).
    """

    _REGISTRY_VERSION = "1.0"

    def __init__(self, registry_path: str | Path = "phase9_experiment_registry.json"):
        self.registry_path = Path(registry_path)
        self._experiments: Dict[str, ExperimentConfig] = {}

        if self.registry_path.exists():
            self._load()
        else:
            # Seed with the three pre-defined experiments
            for exp in PREDEFINED_EXPERIMENTS:
                self._experiments[exp.experiment_id] = exp

    # ------------------------------------------------------------------ #
    # Persistence

    def _load(self) -> None:
        with open(self.registry_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        for exp_dict in data.get("experiments", []):
            cfg = ExperimentConfig.from_dict(exp_dict)
            self._experiments[cfg.experiment_id] = cfg

    def save(self) -> None:
        """Persist registry to disk as JSON."""
        payload = {
            "version": self._REGISTRY_VERSION,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "experiments": [exp.to_dict() for exp in self._experiments.values()],
        }
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.registry_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    # ------------------------------------------------------------------ #
    # CRUD

    def register(self, config: ExperimentConfig, overwrite: bool = False) -> None:
        if config.experiment_id in self._experiments and not overwrite:
            raise ValueError(
                f"Experiment '{config.experiment_id}' already registered. "
                "Pass overwrite=True to replace."
            )
        self._experiments[config.experiment_id] = config

    def get(self, experiment_id: str) -> ExperimentConfig:
        try:
            return self._experiments[experiment_id]
        except KeyError:
            raise KeyError(f"Experiment '{experiment_id}' not found in registry.")

    def list_experiments(self) -> List[ExperimentConfig]:
        return list(self._experiments.values())

    def list_by_status(self, status: ExperimentStatus) -> List[ExperimentConfig]:
        return [e for e in self._experiments.values() if e.status == status]

    # ------------------------------------------------------------------ #
    # Status updates

    def update_status(self, experiment_id: str, status: ExperimentStatus) -> None:
        self.get(experiment_id).status = status

    def record_checkpoint(self, experiment_id: str, checkpoint_path: str) -> None:
        self.get(experiment_id).best_val_checkpoint_path = checkpoint_path

    def record_final_metrics(
        self, experiment_id: str, metrics: Dict[str, Any]
    ) -> None:
        self.get(experiment_id).final_metrics = metrics

    # ------------------------------------------------------------------ #
    # Serialisation helpers for tests

    def to_json(self) -> str:
        payload = {
            "version": self._REGISTRY_VERSION,
            "experiments": [exp.to_dict() for exp in self._experiments.values()],
        }
        return json.dumps(payload, indent=2)

    @classmethod
    def from_json(cls, json_str: str, registry_path: str | Path = ":memory:") -> "ExperimentRegistry":
        """Create an in-memory registry from a JSON string (no disk I/O)."""
        inst = object.__new__(cls)
        inst.registry_path = Path(registry_path)
        inst._experiments = {}
        data = json.loads(json_str)
        for exp_dict in data.get("experiments", []):
            cfg = ExperimentConfig.from_dict(exp_dict)
            inst._experiments[cfg.experiment_id] = cfg
        return inst


# ---------------------------------------------------------------------------
# Per-class metrics
# ---------------------------------------------------------------------------

def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUROC with guard for single-class columns."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _safe_prauc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = 0.5,
    labels: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute per-class evaluation metrics.

    Parameters
    ----------
    y_true   : ndarray shape (N, C) — binary ground truth
    y_scores : ndarray shape (N, C) — predicted probabilities in [0, 1]
    threshold: decision threshold for binary predictions
    labels   : optional list of class names; defaults to DISEASE_LABELS

    Returns
    -------
    dict mapping class_name → {auroc, prauc, sensitivity, specificity,
                                precision, f1, brier_score}
    """
    if not _SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn is required for compute_per_class_metrics.")

    y_true   = np.asarray(y_true,   dtype=np.float64)
    y_scores = np.asarray(y_scores, dtype=np.float64)

    if y_true.ndim == 1:
        y_true   = y_true[:, None]
        y_scores = y_scores[:, None]

    n_classes = y_true.shape[1]
    if labels is None:
        labels = DISEASE_LABELS[:n_classes]

    results: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(labels):
        yt  = y_true[:, i]
        ys  = y_scores[:, i]
        yp  = (ys >= threshold).astype(int)

        tp = float(np.sum((yp == 1) & (yt == 1)))
        tn = float(np.sum((yp == 0) & (yt == 0)))
        fp = float(np.sum((yp == 1) & (yt == 0)))
        fn = float(np.sum((yp == 0) & (yt == 1)))

        sensitivity  = tp / (tp + fn)  if (tp + fn) > 0 else float("nan")
        specificity  = tn / (tn + fp)  if (tn + fp) > 0 else float("nan")
        precision    = tp / (tp + fp)  if (tp + fp) > 0 else float("nan")
        f1           = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
        brier        = float(np.mean((ys - yt) ** 2))

        results[name] = {
            "auroc":       _safe_auroc(yt, ys),
            "prauc":       _safe_prauc(yt, ys),
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision":   precision,
            "f1":          f1,
            "brier_score": brier,
        }

    return results


# ---------------------------------------------------------------------------
# Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------

def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    metric: str = "auroc",
    random_seed: int = 0,
    labels: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute per-class bootstrap confidence intervals for AUROC (or other metric).

    Parameters
    ----------
    y_true      : ndarray (N, C)
    y_scores    : ndarray (N, C)
    n_bootstrap : number of bootstrap samples
    ci          : confidence level (e.g. 0.95)
    metric      : currently supports "auroc"
    random_seed : for reproducibility
    labels      : class names

    Returns
    -------
    dict mapping class_name → {lower, upper, mean, std}
    """
    if not _SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn is required for bootstrap_confidence_intervals.")

    rng = np.random.default_rng(random_seed)

    y_true   = np.asarray(y_true,   dtype=np.float64)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    if y_true.ndim == 1:
        y_true   = y_true[:, None]
        y_scores = y_scores[:, None]

    n, n_classes = y_true.shape
    if labels is None:
        labels = DISEASE_LABELS[:n_classes]

    alpha = 1.0 - ci
    results: Dict[str, Dict[str, float]] = {}

    for i, name in enumerate(labels):
        yt = y_true[:, i]
        ys = y_scores[:, i]

        boot_scores: List[float] = []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            yt_b = yt[idx]
            ys_b = ys[idx]
            if len(np.unique(yt_b)) < 2:
                continue
            if metric == "auroc":
                boot_scores.append(float(roc_auc_score(yt_b, ys_b)))
            else:
                raise ValueError(f"Unsupported metric for bootstrap: {metric}")

        if len(boot_scores) == 0:
            results[name] = {"lower": float("nan"), "upper": float("nan"),
                             "mean": float("nan"), "std": float("nan")}
            continue

        arr = np.array(boot_scores)
        lower = float(np.percentile(arr, 100 * (alpha / 2)))
        upper = float(np.percentile(arr, 100 * (1 - alpha / 2)))
        results[name] = {
            "lower": lower,
            "upper": upper,
            "mean":  float(arr.mean()),
            "std":   float(arr.std()),
        }

    return results


# ---------------------------------------------------------------------------
# Phase9ExperimentRunner (design-only orchestration layer)
# ---------------------------------------------------------------------------

class Phase9ExperimentRunner:
    """
    Experiment orchestrator — design only.

    In production this class would launch training jobs on GPU infrastructure.
    Here it validates configs, manages registry state, and provides evaluation
    utilities.  It NEVER modifies the frozen EXP_001 / baseline checkpoint.
    """

    FROZEN_EXPERIMENTS = {"EXP_001"}

    def __init__(
        self,
        registry: Optional[ExperimentRegistry] = None,
        registry_path: str | Path = "phase9_experiment_registry.json",
    ) -> None:
        self.registry = registry or ExperimentRegistry(registry_path)

    # ------------------------------------------------------------------ #
    # Validation

    def validate_config(self, config: ExperimentConfig) -> List[str]:
        """Return list of validation errors (empty = valid)."""
        errors: List[str] = []
        if not config.experiment_id:
            errors.append("experiment_id must be non-empty.")
        if not config.loss_function:
            errors.append("loss_function must be non-empty.")
        if config.lr <= 0:
            errors.append("lr must be positive.")
        if config.batch_size <= 0:
            errors.append("batch_size must be positive.")
        if config.max_epochs <= 0:
            errors.append("max_epochs must be positive.")
        if config.experiment_id in self.FROZEN_EXPERIMENTS:
            errors.append(
                f"{config.experiment_id} is FROZEN — do not retrain."
            )
        return errors

    # ------------------------------------------------------------------ #
    # Evaluation

    def evaluate(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        threshold: float = 0.5,
        n_bootstrap: int = 1000,
        ci: float = 0.95,
    ) -> Dict[str, Any]:
        """
        Full evaluation: per-class metrics + bootstrap CIs.

        Returns
        -------
        {
          "per_class_metrics": {class → {metric → value}},
          "bootstrap_ci":      {class → {lower, upper, mean, std}},
          "macro_auroc":       float,
        }
        """
        per_class = compute_per_class_metrics(y_true, y_scores, threshold)
        boot_ci   = bootstrap_confidence_intervals(
            y_true, y_scores, n_bootstrap=n_bootstrap, ci=ci
        )

        auroc_values = [
            m["auroc"] for m in per_class.values()
            if not math.isnan(m["auroc"])
        ]
        macro_auroc = float(np.mean(auroc_values)) if auroc_values else float("nan")

        return {
            "per_class_metrics": per_class,
            "bootstrap_ci":      boot_ci,
            "macro_auroc":       macro_auroc,
        }

    # ------------------------------------------------------------------ #
    # Registry convenience

    def get_registry(self) -> ExperimentRegistry:
        return self.registry

    def list_pending_experiments(self) -> List[ExperimentConfig]:
        return self.registry.list_by_status(ExperimentStatus.DEFINED)

    def mark_running(self, experiment_id: str) -> None:
        if experiment_id in self.FROZEN_EXPERIMENTS:
            raise ValueError(f"Cannot re-run frozen experiment {experiment_id}.")
        self.registry.update_status(experiment_id, ExperimentStatus.RUNNING)

    def mark_completed(
        self,
        experiment_id: str,
        checkpoint_path: str,
        metrics: Dict[str, Any],
    ) -> None:
        self.registry.update_status(experiment_id, ExperimentStatus.COMPLETED)
        self.registry.record_checkpoint(experiment_id, checkpoint_path)
        self.registry.record_final_metrics(experiment_id, metrics)

    def mark_failed(self, experiment_id: str, reason: str) -> None:
        self.registry.update_status(experiment_id, ExperimentStatus.FAILED)
        cfg = self.registry.get(experiment_id)
        cfg.notes += f" [FAILED: {reason}]"
