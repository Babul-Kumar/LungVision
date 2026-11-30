"""
LungVision AI — Production Prediction Engine (Phase 10A / Phase 7 Rollback).

Manages the singleton model lifecycle, safe checkpoint verification,
quality auditing, exact deterministic preprocessing, continuous inference,
threshold application, uncertainty quantification, and visual explainability.

Supports:
- Phase 10A MultiScaleDenseNet121 (Primary Production Candidate, Val Macro-AUROC: 0.952183)
- Phase 7 MultiScaleDenseNet121 (Preserved for Instant Rollback, Val Macro-AUROC: 0.819726)
"""

from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple, Union
import uuid
import numpy as np
from PIL import Image
import torch

from backend.app.config import BASE_DIR, settings
from backend.app.core.logging import logger
from backend.app.models.multiscale_densenet import (
    DISEASE_LABELS,
    Phase7MultiScaleDenseNet121
)
from backend.app.inference.calibration import (
    CalibrationManager,
    OperatingPoint,
    calibration_manager
)
from backend.app.inference.threshold_manager import (
    ThresholdManager,
    threshold_manager
)
from backend.app.inference.gradcam import gradcam_generator
from backend.app.inference.preprocessing import phase7_preprocessor
from backend.app.inference.quality_checker import (
    ImageQualityChecker,
    QualityReport,
    QualityStatus,
    quality_checker
)
from backend.app.inference.uncertainty import (
    ClinicalRecommendation,
    ConfidenceLevel,
    UncertaintyAnalyzer,
    uncertainty_analyzer
)


# Expected Cryptographic SHA-256 Digests
EXPECTED_PHASE10A_SHA256 = "cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e"
PRIMARY_PHASE10A_PATH = BASE_DIR / "models" / "multiscale_densenet121" / "phase10A_best.pth"
FALLBACK_PHASE10A_PATH = BASE_DIR / "phase_10_result" / "LungVision_Phase10A_Package" / "phase10A_best.pth"

EXPECTED_PHASE7_SHA256 = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
PRIMARY_PHASE7_PATH = BASE_DIR / "models" / "multiscale_densenet121" / "msd121_224_weighted_bce_direct.pth"
PRIMARY_CHECKPOINT_PATH = PRIMARY_PHASE7_PATH  # Backward-compatible alias for verification audits
FALLBACK_PHASE7_PATH = BASE_DIR / "research" / "phase7_recovery" / "lungvision_phase7" / "checkpoints" / "msd121_224_weighted_bce_direct.pth"

RESEARCH_DISCLAIMER = (
    "RESEARCH USE ONLY. This AI system is an experimental research prototype. "
    "Its outputs are not a medical diagnosis, Not for diagnostic use, "
    "and must not be used independently for clinical decisions."
)


class PredictionEngine:
    """
    Singleton inference engine for MultiScale DenseNet121 architectures.
    Provides Phase 10A as the primary fine-tuned production model while maintaining
    bit-for-bit rollback capability to Phase 7. Thread-safe and production-optimized.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._models: Dict[str, Phase7MultiScaleDenseNet121] = {}
        self._checkpoint_paths: Dict[str, Path] = {}
        self._checkpoint_sha256s: Dict[str, str] = {}
        self._model_loaded_at: Dict[str, str] = {}
        self.total_inferences: int = 0
        self.is_healthy: bool = False
        
        # Primary active model identifier (Phase 7 Baseline Default for presentation readiness)
        self.active_model_id = "lungvision_phase7_msd121_224_direct"
        self._initialize_primary_model()

    @property
    def model(self) -> Optional[Phase7MultiScaleDenseNet121]:
        """Backwards compatibility accessor for the primary active model instance."""
        return self._models.get(self.active_model_id)

    @property
    def checkpoint_path(self) -> Optional[Path]:
        """Backwards compatibility accessor for primary checkpoint path."""
        return self._checkpoint_paths.get(self.active_model_id)

    @property
    def checkpoint_sha256(self) -> Optional[str]:
        """Backwards compatibility accessor for primary checkpoint SHA-256."""
        return self._checkpoint_sha256s.get(self.active_model_id)

    @property
    def model_loaded_at(self) -> Optional[str]:
        """Backwards compatibility accessor for primary model load timestamp."""
        return self._model_loaded_at.get(self.active_model_id)

    def _resolve_checkpoint_path(self, target: str = "phase10a") -> Tuple[Path, str]:
        """Resolves checkpoint path and expected SHA-256 for target model."""
        clean_target = target.lower()
        if "phase10" in clean_target or clean_target in ("default", "primary", "phase10a"):
            if PRIMARY_PHASE10A_PATH.exists():
                return PRIMARY_PHASE10A_PATH, EXPECTED_PHASE10A_SHA256
            if FALLBACK_PHASE10A_PATH.exists():
                return FALLBACK_PHASE10A_PATH, EXPECTED_PHASE10A_SHA256
            raise FileNotFoundError(
                f"Phase 10A checkpoint not found at {PRIMARY_PHASE10A_PATH} or {FALLBACK_PHASE10A_PATH}"
            )
        elif "phase7" in clean_target:
            if PRIMARY_PHASE7_PATH.exists():
                return PRIMARY_PHASE7_PATH, EXPECTED_PHASE7_SHA256
            if FALLBACK_PHASE7_PATH.exists():
                return FALLBACK_PHASE7_PATH, EXPECTED_PHASE7_SHA256
            raise FileNotFoundError(
                f"Phase 7 checkpoint not found at {PRIMARY_PHASE7_PATH} or {FALLBACK_PHASE7_PATH}"
            )
        else:
            raise ValueError(f"Unsupported MultiScale model target: '{target}'")

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        """Computes SHA-256 hash of checkpoint file."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
        return h.hexdigest()

    def _load_model_checkpoint(self, canonical_id: str) -> Phase7MultiScaleDenseNet121:
        """Loads and strictly validates a specific checkpoint into memory."""
        target_name = "phase10a" if "phase10" in canonical_id else "phase7"
        ckpt_path, expected_sha = self._resolve_checkpoint_path(target_name)
        sha256 = self._compute_sha256(ckpt_path)

        if sha256 != expected_sha:
            err_msg = (
                f"CRITICAL GOVERNANCE FAILURE: Checkpoint SHA-256 mismatch for {canonical_id}! "
                f"Found {sha256}, expected {expected_sha}. Checkpoint altered or corrupted. Failing closed."
            )
            logger.error(err_msg)
            raise RuntimeError(err_msg)

        logger.info(f"Loading {canonical_id} from {ckpt_path}...")
        model = Phase7MultiScaleDenseNet121(pretrained=False, dropout=0.25, num_classes=6)
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert param_count == 8071942, f"Unexpected parameter count: {param_count} != 8071942"

        ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt_data["model_state_dict"] if "model_state_dict" in ckpt_data else ckpt_data

        missing, unexpected = model.load_state_dict(state_dict, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"State dict mismatch! Missing: {missing}, Unexpected: {unexpected}")

        for name, param in model.named_parameters():
            if not torch.isfinite(param).all():
                raise ValueError(f"Non-finite values detected in parameter: {name}")

        model.to(self.device)
        model.eval()

        self._models[canonical_id] = model
        self._checkpoint_paths[canonical_id] = ckpt_path
        self._checkpoint_sha256s[canonical_id] = sha256
        self._model_loaded_at[canonical_id] = datetime.now(timezone.utc).isoformat()

        logger.info(
            f"Model {canonical_id} successfully loaded and validated on {self.device}. "
            f"Parameters: {param_count:,}. SHA-256: {sha256[:16]}..."
        )
        return model

    def _initialize_primary_model(self):
        """Loads and strictly validates the primary Phase 7 MultiScaleDenseNet121 baseline checkpoint."""
        try:
            logger.info("Initializing LungVision AI Primary Prediction Engine (Phase 7 Default Baseline)...")
            self._load_model_checkpoint("lungvision_phase7_msd121_224_direct")
            self.is_healthy = True
        except Exception as exc:
            self.is_healthy = False
            logger.error(f"Failed to initialize Phase 7 prediction engine: {exc}", exc_info=True)
            raise

    def get_or_load_model(self, model_id: str) -> Tuple[Phase7MultiScaleDenseNet121, str, str]:
        """Retrieves cached model or loads requested supported MultiScale model."""
        clean_id = model_id.strip()
        canonical_id = "lungvision_phase7_msd121_224_direct" if "phase7" in clean_id else "lungvision_phase10a_msd121_224_direct"

        if canonical_id not in self._models:
            self._load_model_checkpoint(canonical_id)

        return self._models[canonical_id], canonical_id, self._checkpoint_sha256s[canonical_id]

    def predict(
        self,
        image_input: Union[bytes, io.BytesIO, np.ndarray, Image.Image, str, Path],
        model_id: str = "lungvision_phase7_msd121_224_direct",
        operating_point: Optional[OperatingPoint] = None,
        generate_cam: bool = False,
        cam_target_disease: Optional[str] = None,
        image_source: Optional[str] = "unknown"
    ) -> Dict:
        """
        Executes end-to-end clinical inference pipeline:
        1. Image Quality Audit.
        2. Exact Preprocessing (Direct Bilinear 224x224, ImageNet normalization).
        3. MultiScale DenseNet121 Forward Pass under torch.inference_mode().
        4. Independent Sigmoid Probability Computation.
        5. Calibrated Thresholding & Decision Margin Assessment.
        6. Uncertainty Quantification & Quality Assurance.
        7. Optional High-Resolution Visual Explainability (Grad-CAM).
        """
        start_time = time.perf_counter()

        # Step 1: Pre-inference Image Quality Audit
        t_val_start = time.perf_counter()
        quality_rep = quality_checker.evaluate(image_input)
        validation_ms = (time.perf_counter() - t_val_start) * 1000.0

        if not quality_rep.can_proceed:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            return {
                "status": "REJECTED",
                "error": quality_rep.rejection_reason,
                "quality_report": quality_rep.to_dict(),
                "duration_ms": round(duration_ms, 2),
                "model_metadata": self.get_model_info(model_id),
                "telemetry": {
                    "request_id": str(uuid.uuid4()),
                    "decoding_ms": 0.0,
                    "validation_ms": round(validation_ms, 3),
                    "preprocessing_ms": 0.0,
                    "forward_pass_ms": 0.0,
                    "calibration_ms": 0.0,
                    "gradcam_ms": 0.0,
                    "total_inference_ms": round(duration_ms, 3),
                    "cache_status": "NONE (REJECTED_BEFORE_INFERENCE)",
                    "prediction_source": "QUALITY_GATE_REJECTION",
                    "model_id": model_id,
                    "model_architecture": "MultiScaleDenseNet121",
                    "model_device": str(self.device),
                    "checkpoint_sha256": self.checkpoint_sha256,
                }
            }

        if not self.is_healthy:
            raise RuntimeError("LungVision Prediction Engine is uninitialized or in unhealthy state.")

        # Resolve active model
        active_model, canonical_id, ckpt_sha = self.get_or_load_model(model_id)

        # Step 2: Exact Preprocessing
        t_dec_start = time.perf_counter()
        pil_img = phase7_preprocessor.decode_to_pil(image_input)
        decoding_ms = (time.perf_counter() - t_dec_start) * 1000.0

        t_prep_start = time.perf_counter()
        input_tensor = phase7_preprocessor.preprocess(pil_img, device=self.device)
        preprocessing_ms = (time.perf_counter() - t_prep_start) * 1000.0

        # Step 3: Forward Pass
        t_fwd_start = time.perf_counter()
        with torch.inference_mode():
            logits_tensor = active_model(input_tensor)
            logits_arr = logits_tensor.cpu().numpy()[0]
            probs = torch.sigmoid(logits_tensor).cpu().numpy()[0]
        forward_pass_ms = (time.perf_counter() - t_fwd_start) * 1000.0

        raw_logits_map = {disease: round(float(logits_arr[idx]), 6) for idx, disease in enumerate(DISEASE_LABELS)}

        # Step 4: Centralized Thresholds & Uncertainty
        t_cal_start = time.perf_counter()
        active_op = operating_point or calibration_manager.active_point
        profile = threshold_manager.resolve_profile(
            model_id=canonical_id,
            image_source=image_source,
            operating_point=active_op.value if hasattr(active_op, "value") else str(active_op) if active_op else None
        )
        thresholds = profile.disease_thresholds

        disease_details = []
        findings_map = {}

        for idx, disease in enumerate(DISEASE_LABELS):
            prob = float(probs[idx])
            thresh = float(thresholds.get(disease, 0.50))
            detail = uncertainty_analyzer.assess_disease(disease, prob, thresh)
            disease_details.append(detail)
            
            d_dict = detail.to_dict()
            d_dict["threshold_profile_id"] = profile.profile_id
            d_dict["dataset_validation_context"] = profile.dataset_validation_context
            d_dict["target_specificity"] = profile.target_specificity
            d_dict["is_source_validated"] = profile.is_source_validated
            d_dict["is_above_threshold"] = bool(prob >= thresh)
            
            if not profile.is_source_validated:
                d_dict["classification_status"] = "UNVALIDATED_THRESHOLD_REFERENCE"
                d_dict["is_positive"] = False  # Avoid claiming a clinically validated finding on an unknown image source
                d_dict["clinical_note"] = (
                    f"Model score is {prob*100:.1f}%. Threshold ({thresh*100:.1f}%) is unvalidated for this image source. "
                    "Score represents raw neural activation; do not interpret as a clinical diagnosis."
                )
            else:
                d_dict["classification_status"] = "POSITIVE" if prob >= thresh else "NEGATIVE"
                d_dict["is_positive"] = bool(prob >= thresh)
                
            findings_map[disease] = d_dict

        has_quality_warnings = (quality_rep.status == QualityStatus.WARNING)
        uncertainty_sum = uncertainty_analyzer.summarize(disease_details, has_quality_warnings)
        calibration_ms = (time.perf_counter() - t_cal_start) * 1000.0

        # Step 5: Optional Grad-CAM
        cam_data = None
        cam_ms = 0.0
        if generate_cam:
            t_cam_start = time.perf_counter()
            target_idx = 0
            if cam_target_disease and cam_target_disease in DISEASE_LABELS:
                target_idx = DISEASE_LABELS.index(cam_target_disease)
            else:
                positives = [d for d in disease_details if d.is_positive]
                if positives:
                    best = max(positives, key=lambda d: d.probability)
                    target_idx = DISEASE_LABELS.index(best.disease)
                else:
                    best = max(disease_details, key=lambda d: d.probability)
                    target_idx = DISEASE_LABELS.index(best.disease)

            cam_result = gradcam_generator.generate(
                model=active_model,
                input_tensor=input_tensor,
                target_idx=target_idx,
                original_image=pil_img,
                model_id=canonical_id,
            )
            cam_data = {
                "disease": cam_result["disease"],
                "target_idx": cam_result["target_idx"],
                "model_id": cam_result.get("model_id", canonical_id),
                "target_layer": cam_result.get("target_layer", "fuse"),
                "limitation_notice": cam_result.get("limitation_notice"),
                "heatmap_grid": cam_result.get("heatmap_grid"),
                "overlay_base64": cam_result["overlay_base64"],
                "heatmap_base64": cam_result["heatmap_base64"],
            }
            cam_ms = (time.perf_counter() - t_cam_start) * 1000.0

        self.total_inferences += 1
        duration_ms = (time.perf_counter() - start_time) * 1000.0

        telemetry = {
            "request_id": str(uuid.uuid4()),
            "decoding_ms": round(decoding_ms, 3),
            "validation_ms": round(validation_ms, 3),
            "preprocessing_ms": round(preprocessing_ms, 3),
            "forward_pass_ms": round(forward_pass_ms, 3),
            "calibration_ms": round(calibration_ms, 3),
            "gradcam_ms": round(cam_ms, 3),
            "total_inference_ms": round(duration_ms, 3),
            "cache_status": "NONE (FRESH_EXECUTION)",
            "prediction_source": "REAL_PYTORCH_FORWARD_PASS",
            "model_id": canonical_id,
            "model_architecture": "MultiScaleDenseNet121",
            "model_device": str(self.device),
            "active_parameters": 8071942,
            "checkpoint_sha256": ckpt_sha,
            "inference_counter": self.total_inferences
        }

        return {
            "status": "COMPLETED",
            "findings": findings_map,
            "raw_logits": raw_logits_map,
            "operating_point_id": active_op.value if hasattr(active_op, "value") else str(active_op),
            "threshold_profile_id": profile.profile_id,
            "dataset_validation_context": profile.dataset_validation_context,
            "target_specificity": profile.target_specificity,
            "validation_status": profile.validation_status.value,
            "is_source_validated": profile.is_source_validated,
            "threshold_notice": profile.notice,
            "uncertainty": uncertainty_sum.to_dict(),
            "quality_report": quality_rep.to_dict(),
            "gradcam": cam_data,
            "duration_ms": round(duration_ms, 2),
            "telemetry": telemetry,
            "model_metadata": self.get_model_info(canonical_id),
            "disclaimer": RESEARCH_DISCLAIMER,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

    def get_health(self) -> Dict:
        """Returns runtime operational health metrics for the prediction engine."""
        cuda_info = {}
        if self.device.type == "cuda":
            cuda_info = {
                "device_name": torch.cuda.get_device_name(0),
                "memory_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2),
                "memory_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 2)
            }

        primary_id = self.active_model_id
        is_p7 = "phase7" in primary_id
        default_sha = EXPECTED_PHASE7_SHA256 if is_p7 else EXPECTED_PHASE10A_SHA256
        default_path = PRIMARY_PHASE7_PATH if is_p7 else PRIMARY_PHASE10A_PATH
        return {
            "status": "healthy" if self.is_healthy else "unhealthy",
            "model_id": primary_id,
            "architecture": "MultiScaleDenseNet121",
            "version": "7.0.0" if is_p7 else "10.1.0",
            "device": str(self.device),
            "cuda_info": cuda_info,
            "parameter_count": 8071942,
            "parameters": 8071942,
            "checkpoint_sha256": self._checkpoint_sha256s.get(primary_id, default_sha),
            "checkpoint_path": str(self._checkpoint_paths.get(primary_id, default_path)),
            "model_loaded_at": self._model_loaded_at.get(primary_id),
            "loaded_models": list(self._models.keys()),
            "total_inferences": self.total_inferences
        }

    def get_model_info(self, model_id: Optional[str] = None) -> Dict:
        """Returns verified scientific and deployment metadata."""
        canonical_id = model_id or self.active_model_id
        is_phase10 = "phase10" in canonical_id

        if is_phase10:
            return {
                "model_id": "lungvision_phase10a_msd121_224_direct",
                "model_name": "LungVision Phase 10A MultiScaleDenseNet121",
                "version": "10.1.0",
                "checkpoint_sha256": self._checkpoint_sha256s.get(canonical_id, EXPECTED_PHASE10A_SHA256),
                "architecture": "MultiScaleDenseNet121",
                "backbone": "DenseNet121 (Multi-scale P2/P3/P4 Feature Fusion)",
                "input_resolution": [224, 224, 3],
                "preprocessing": "direct",
                "dataset": "NIH ChestX-ray14 + Stanford CheXpert (Multi-Dataset Fine-Tuning)",
                "total_parameters": 8071942,
                "labels": DISEASE_LABELS,
                "active_operating_point": calibration_manager.active_point.value,
                "thresholds": calibration_manager.get_thresholds(),
                "validation_macro_auroc": 0.952183,
                "epoch": 8,
                "per_disease_validation_metrics": {
                    "Cardiomegaly": {"auroc": 0.9870, "auprc": 0.9565},
                    "Edema": {"auroc": 0.9704, "auprc": 0.9334},
                    "Consolidation": {"auroc": 0.9385, "auprc": 0.8094},
                    "Pneumonia": {"auroc": 0.9689, "auprc": 0.7775},
                    "Atelectasis": {"auroc": 0.9599, "auprc": 0.9382},
                    "Pneumothorax": {"auroc": 0.8883, "auprc": 0.5592}
                },
                "intended_use": "Decision-support research and experimental clinical triaging"
            }
        else:
            return {
                "model_id": "lungvision_phase7_msd121_224_direct",
                "model_name": "LungVision Phase 7 MultiScaleDenseNet121",
                "version": "7.0.0",
                "checkpoint_sha256": self._checkpoint_sha256s.get(canonical_id, EXPECTED_PHASE7_SHA256),
                "architecture": "MultiScaleDenseNet121",
                "backbone": "DenseNet121 (Multi-scale P2/P3/P4 Feature Fusion)",
                "input_resolution": [224, 224, 3],
                "preprocessing": "direct",
                "dataset": "NIH ChestX-ray14",
                "total_parameters": 8071942,
                "labels": DISEASE_LABELS,
                "active_operating_point": calibration_manager.active_point.value,
                "thresholds": calibration_manager.get_thresholds(),
                "validation_macro_auroc": 0.819726,
                "epoch": 10,
                "brier_scores": calibration_manager.get_brier_scores(),
                "per_disease_validation_metrics": calibration_manager.get_validation_metrics(),
                "intended_use": "Decision-support research and experimental clinical triaging"
            }


# Singleton engine instance
prediction_engine = PredictionEngine()
