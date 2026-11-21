"""
LungVision AI — Uncertainty Quantification & Clinical Abstention Framework.

Evaluates predictive margin to decision threshold, classifies prediction certainty,
and issues structured abstention or clinician review recommendations.
"""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional
import numpy as np


class DecisionMarginLevel(str, Enum):
    """
    Categorizes the geometric distance of a prediction probability from the decision boundary.
    Note: Decision margin measures boundary proximity, not epistemic or Bayesian uncertainty.
    """
    HIGH = "HIGH"
    MODERATE = "MODERATE"
    LOW = "LOW"
    BORDERLINE = "BORDERLINE"


# Backward compatibility alias
ConfidenceLevel = DecisionMarginLevel


class ClinicalRecommendation(str, Enum):
    STANDARD_READING = "STANDARD_READING"
    EXPERT_REVIEW_RECOMMENDED = "EXPERT_REVIEW_RECOMMENDED"
    HIGH_ACUITY_ALERT = "HIGH_ACUITY_ALERT"
    TECHNICAL_REPEAT_RECOMMENDED = "TECHNICAL_REPEAT_RECOMMENDED"


@dataclass
class DiseasePredictionDetail:
    disease: str
    probability: float
    threshold: float
    is_positive: bool
    margin: float
    confidence_level: ConfidenceLevel
    clinical_note: str
    decision_margin: float = 0.0
    threshold_separation: float = 0.0
    decision_margin_level: DecisionMarginLevel = DecisionMarginLevel.MODERATE

    def __post_init__(self):
        # Synchronize backward compatible fields if not explicitly initialized
        if self.decision_margin == 0.0 and self.margin != 0.0:
            self.decision_margin = self.margin
        if self.threshold_separation == 0.0 and self.margin != 0.0:
            self.threshold_separation = self.margin
        if self.decision_margin_level == DecisionMarginLevel.MODERATE and self.confidence_level != DecisionMarginLevel.MODERATE:
            self.decision_margin_level = self.confidence_level

    def to_dict(self) -> Dict:
        return {
            "disease": self.disease,
            "probability": round(self.probability, 4),
            "threshold": round(self.threshold, 4),
            "is_positive": self.is_positive,
            "margin": round(self.margin, 4),
            "confidence_level": self.confidence_level.value,
            "decision_margin": round(self.decision_margin, 4),
            "threshold_separation": round(self.threshold_separation, 4),
            "decision_margin_level": self.decision_margin_level.value,
            "clinical_note": self.clinical_note
        }


@dataclass
class UncertaintySummary:
    overall_confidence: ConfidenceLevel
    mean_margin: float
    borderline_diseases: List[str]
    positive_findings: List[str]
    recommendation: ClinicalRecommendation
    recommendation_reason: str
    overall_decision_margin_level: DecisionMarginLevel = DecisionMarginLevel.MODERATE
    mean_decision_margin: float = 0.0

    def __post_init__(self):
        if self.overall_decision_margin_level == DecisionMarginLevel.MODERATE and self.overall_confidence != DecisionMarginLevel.MODERATE:
            self.overall_decision_margin_level = self.overall_confidence
        if self.mean_decision_margin == 0.0 and self.mean_margin != 0.0:
            self.mean_decision_margin = self.mean_margin

    def to_dict(self) -> Dict:
        return {
            "overall_confidence": self.overall_confidence.value,
            "mean_margin": round(self.mean_margin, 4),
            "overall_decision_margin_level": self.overall_decision_margin_level.value,
            "mean_decision_margin": round(self.mean_decision_margin, 4),
            "borderline_diseases": self.borderline_diseases,
            "positive_findings": self.positive_findings,
            "recommendation": self.recommendation.value,
            "recommendation_reason": self.recommendation_reason,
            "disclaimer": "RESEARCH USE ONLY. Decision margin quantifies boundary proximity, not epistemic clinical certainty. Standard reading does not confirm absence of disease."
        }


class UncertaintyAnalyzer:
    """
    Analyzes prediction distributions relative to decision thresholds.
    
    Terminology Clarification:
    'decision_margin' (|p - tau|) quantifies geometric separation from the
    classification boundary. It reflects operational margin, not Bayesian epistemic
    credibility or radiologist subjective confidence.
    """

    # Decision margin boundaries
    BORDERLINE_MARGIN: float = 0.05
    LOW_MARGIN: float = 0.15
    MODERATE_MARGIN: float = 0.30

    # High-acuity critical conditions
    HIGH_ACUITY_DISEASES = {"Pneumothorax", "Edema", "Cardiomegaly"}

    def assess_disease(self, disease: str, prob: float, threshold: float) -> DiseasePredictionDetail:
        """Evaluates decision margin and threshold separation for a single pathology prediction."""
        if not isinstance(prob, (int, float)) or np.isnan(prob) or np.isinf(prob):
            raise ValueError(f"Invalid probability value: {prob}. Must be a finite number in [0.0, 1.0].")
        prob = float(prob)
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"Probability out of bounds: {prob}. Must be in [0.0, 1.0].")

        if not isinstance(threshold, (int, float)) or np.isnan(threshold) or np.isinf(threshold):
            raise ValueError(f"Invalid threshold value: {threshold}. Must be a finite number in [0.0, 1.0].")
        threshold = float(threshold)
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"Threshold out of bounds: {threshold}. Must be in [0.0, 1.0].")

        is_pos = prob >= threshold
        margin = abs(prob - threshold)

        if margin < self.BORDERLINE_MARGIN:
            margin_tier = DecisionMarginLevel.BORDERLINE
            note = f"Borderline decision margin (|p - τ| = {margin:.3f}); near classification boundary."
        elif margin < self.LOW_MARGIN:
            margin_tier = DecisionMarginLevel.LOW
            note = f"Low decision margin (|p - τ| = {margin:.3f}); clinical correlation advised."
        elif margin < self.MODERATE_MARGIN:
            margin_tier = DecisionMarginLevel.MODERATE
            note = f"Moderate decision margin (|p - τ| = {margin:.3f})."
        else:
            margin_tier = DecisionMarginLevel.HIGH
            note = f"High decision margin (|p - τ| = {margin:.3f}); definitive boundary separation."

        return DiseasePredictionDetail(
            disease=disease,
            probability=prob,
            threshold=threshold,
            is_positive=is_pos,
            margin=margin,
            confidence_level=margin_tier,
            clinical_note=note,
            decision_margin=margin,
            threshold_separation=margin,
            decision_margin_level=margin_tier
        )

    def summarize(
        self,
        details: List[DiseasePredictionDetail],
        has_quality_warnings: bool = False
    ) -> UncertaintySummary:
        """Synthesizes per-disease assessments into an overall clinical decision margin summary."""
        margins = [d.margin for d in details]
        mean_margin = float(sum(margins) / max(len(margins), 1))

        borderlines = [d.disease for d in details if d.decision_margin_level == DecisionMarginLevel.BORDERLINE]
        positives = [d.disease for d in details if d.is_positive]

        # Determine overall decision margin tier
        if len(borderlines) >= 2 or any(d.decision_margin_level == DecisionMarginLevel.BORDERLINE for d in details if d.disease in self.HIGH_ACUITY_DISEASES):
            overall_tier = DecisionMarginLevel.BORDERLINE
        elif any(d.decision_margin_level in (DecisionMarginLevel.LOW, DecisionMarginLevel.BORDERLINE) for d in details):
            overall_tier = DecisionMarginLevel.LOW
        elif mean_margin < self.MODERATE_MARGIN:
            overall_tier = DecisionMarginLevel.MODERATE
        else:
            overall_tier = DecisionMarginLevel.HIGH

        # Determine clinical recommendation
        # 1. High-acuity check:
        critical_positives = [d for d in positives if d in self.HIGH_ACUITY_DISEASES]
        if critical_positives:
            rec = ClinicalRecommendation.HIGH_ACUITY_ALERT
            reason = f"Critical finding(s) detected: {', '.join(critical_positives)}. Immediate radiologist review advised."
        elif len(borderlines) > 0 or has_quality_warnings:
            rec = ClinicalRecommendation.EXPERT_REVIEW_RECOMMENDED
            reasons = []
            if borderlines:
                reasons.append(f"Borderline decision margin for: {', '.join(borderlines)}")
            if has_quality_warnings:
                reasons.append("Image quality warnings flagged")
            reason = "; ".join(reasons) + ". Overread by qualified radiologist recommended."
        else:
            rec = ClinicalRecommendation.STANDARD_READING
            if positives:
                reason = f"Confirmed non-acute findings: {', '.join(positives)} with high decision margin separation."
            else:
                reason = "No target pathologies exceeded decision threshold. Routine workflow queue; not a diagnostic rule-out of abnormality (Research Use Only)."

        return UncertaintySummary(
            overall_confidence=overall_tier,
            mean_margin=mean_margin,
            borderline_diseases=borderlines,
            positive_findings=positives,
            recommendation=rec,
            recommendation_reason=reason,
            overall_decision_margin_level=overall_tier,
            mean_decision_margin=mean_margin
        )


uncertainty_analyzer = UncertaintyAnalyzer()
