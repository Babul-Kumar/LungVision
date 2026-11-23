import csv
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid
import torch
from backend.app.config import settings
from backend.app.core.errors import ModelNotLoadedError, ResourceNotFoundError
from backend.app.core.logging import logger
from backend.app.core.model_registry import (
    resolve_model_configuration,
    resolve_operating_point,
    ModelConfiguration
)
from backend.app.schemas.xray import (
    BinaryPrediction,
    DiseasePrediction,
    ModelInfo,
    PredictionSummary,
    XRayBinaryResponse,
    XRayMultiLabelResponse
)
from backend.app.services.model_loader import model_loader
from backend.app.services.preprocessing import preprocessor


# Verified 6-disease output ordering matching densenet121 checkpoint
LABELS_6_DISEASE: List[str] = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax"
]

# Verified NIH validation thresholds (from lungVision/nih_validation_thresholds.csv)
DEFAULT_NIH_THRESHOLDS: Dict[str, float] = {
    "Cardiomegaly": 0.9501953125,
    "Edema": 0.876953125,
    "Consolidation": 0.73291015625,
    "Pneumonia": 0.7529296875,
    "Atelectasis": 0.74951171875,
    "Pneumothorax": 0.58251953125
}

# Verified locked thresholds for binary ResNet18 models
RESNET18_THRESHOLDS: Dict[str, float] = {
    "original_resnet18": 0.1764627248048782,
    "blur_augmented_resnet18": 0.187923327088356
}


class XRayService:
    """Handles 2D chest radiograph inference and calibrated thresholding."""

    def __init__(self):
        # Strictly scope NIH CSV thresholds to the legacy densenet121_nih_6disease baseline.
        # CRITICAL ARCHITECTURAL BOUNDARY: These thresholds are NEVER applied to Phase 7 MultiScale models.
        self._legacy_densenet_nih_thresholds = self._load_legacy_nih_thresholds()

    def _load_legacy_nih_thresholds(self) -> Dict[str, float]:
        """Loads thresholds strictly scoped to densenet121_nih_6disease if available."""
        csv_path = settings.NIH_VALIDATION_THRESHOLDS_PATH
        if csv_path.exists():
            try:
                thresholds = {}
                with open(csv_path, mode="r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        disease = row.get("Disease")
                        thresh = row.get("Best_Threshold")
                        if disease and thresh:
                            thresholds[disease] = float(thresh)
                logger.info(
                    f"Loaded {len(thresholds)} baseline thresholds from {csv_path} "
                    f"(strictly scoped to densenet121_nih_6disease model only; NOT applied to Phase 7 MultiScale)"
                )
                return thresholds
            except Exception as e:
                logger.warning(f"Error reading thresholds CSV ({e}), using default verified constants.")
        return DEFAULT_NIH_THRESHOLDS.copy()

    def predict_multilabel(
        self,
        image_bytes: bytes,
        model_id: str = "lungvision_phase10a_msd121_224_direct",
        operating_point: Optional[str] = None,
        generate_cam: bool = False,
        cam_target_disease: Optional[str] = None
    ) -> XRayMultiLabelResponse:
        """Executes 6-disease multi-label classification on a chest radiograph.
        
        Routes explicitly to the verified ModelConfiguration. Fails closed on unknown models.
        Populates all Phase 9.7.2 / Phase 10A transparency fields.
        """
        start_time = time.perf_counter()

        # 1. Resolve explicit model configuration (fails closed with 400 on unknown ID)
        config = resolve_model_configuration(model_id)
        op_id, active_thresholds = resolve_operating_point(config, operating_point)

        # 2. Route to MultiScaleDenseNet121 (Phase 10A or Phase 7) if requested
        if config.canonical_id in ("lungvision_phase10a_msd121_224_direct", "lungvision_phase7_msd121_224_direct"):
            from backend.app.inference.prediction_engine import prediction_engine
            from backend.app.inference.calibration import OperatingPoint, apply_temperature_scaling

            # Map operating point to Enum if valid
            op_enum = None
            try:
                op_enum = OperatingPoint(op_id)
            except ValueError:
                op_enum = None

            res = prediction_engine.predict(
                image_bytes,
                model_id=config.canonical_id,
                operating_point=op_enum,
                generate_cam=generate_cam,
                cam_target_disease=cam_target_disease
            )
            if res.get("status") == "REJECTED":
                from backend.app.core.errors import FileValidationError
                raise FileValidationError(
                    res.get("error", "Image rejected by quality screening"),
                    details=res.get("quality_report")
                )

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            predictions_dict: Dict[str, DiseasePrediction] = {}
            flagged_count = 0
            highest_disease = config.class_names[0]
            highest_prob = -1.0

            raw_logits_map: Dict[str, float] = res.get("raw_logits", {})
            raw_probs_map: Dict[str, float] = {}
            cal_probs_map: Dict[str, float] = {}
            thresholds_map: Dict[str, float] = {}
            predicted_labels_map: Dict[str, bool] = {}

            # Apply validated per-class temperature scaling
            cal_scaled_map = apply_temperature_scaling(raw_logits_map)

            for disease in config.class_names:
                detail = res["findings"].get(disease, {})
                prob = float(detail.get("probability", 0.0))
                thresh = float(detail.get("threshold", active_thresholds.get(disease, 0.50)))
                flag = bool(detail.get("is_positive", prob >= thresh))
                conf_level = detail.get("confidence_level")
                margin_val = detail.get("margin", round(prob - thresh, 4))
                clin_note = detail.get("clinical_note")

                raw_probs_map[disease] = round(prob, 6)
                cal_probs_map[disease] = round(cal_scaled_map.get(disease, prob), 6)
                thresholds_map[disease] = round(thresh, 6)
                predicted_labels_map[disease] = flag

                if flag:
                    flagged_count += 1
                if prob > highest_prob:
                    highest_prob = prob
                    highest_disease = disease

                predictions_dict[disease] = DiseasePrediction(
                    probability=round(prob, 4),
                    threshold=round(thresh, 4),
                    experimental_flag=flag,
                    confidence_level=conf_level,
                    margin=margin_val,
                    decision_margin=margin_val,
                    threshold_separation=margin_val,
                    decision_margin_level=conf_level,
                    clinical_note=clin_note
                )

            req_id = res.get("telemetry", {}).get("request_id", str(uuid.uuid4()))

            return XRayMultiLabelResponse(
                request_id=req_id,
                model_id=config.canonical_id,
                checkpoint_hash=config.checkpoint_sha256,
                operating_point_id=op_id,
                preprocessing_id=config.preprocessing_id,
                calibration_id=config.calibration_id,
                class_names=config.class_names,
                raw_logits=raw_logits_map,
                raw_probabilities=raw_probs_map,
                calibrated_probabilities=cal_probs_map,
                thresholds=thresholds_map,
                predicted_labels=predicted_labels_map,
                model=ModelInfo(
                    id=config.canonical_id,
                    architecture=config.architecture,
                    task=config.task,
                    training_dataset=config.training_dataset,
                    checkpoint_epoch=config.checkpoint_epoch,
                    input_dimensions=config.input_dimensions,
                    checkpoint_filename=config.checkpoint_path.name,
                    checkpoint_sha256=config.checkpoint_sha256
                ),
                predictions=predictions_dict,
                summary=PredictionSummary(
                    flagged_conditions_count=flagged_count,
                    highest_probability_disease=highest_disease,
                    highest_probability_value=round(highest_prob, 4)
                ),
                inference_time_ms=round(elapsed_ms, 2),
                telemetry=res.get("telemetry"),
                uncertainty=res.get("uncertainty"),
                quality_report=res.get("quality_report"),
                gradcam=res.get("gradcam"),
                provenance=res.get("model_metadata")
            )

        # 3. Route to DenseNet121 NIH Baseline
        t_prep_start = time.perf_counter()
        input_tensor = preprocessor.preprocess_bytes(image_bytes)
        input_tensor = input_tensor.to(model_loader.device)
        prep_ms = (time.perf_counter() - t_prep_start) * 1000.0

        model = model_loader.get_model("densenet121_nih_6disease")

        t_fwd_start = time.perf_counter()
        with torch.inference_mode():
            logits_tensor = model(input_tensor)  # Shape: [1, 6]
            logits_arr = logits_tensor.squeeze(0).cpu().numpy()
            probs_arr = torch.sigmoid(logits_tensor).squeeze(0).cpu().numpy()
        fwd_ms = (time.perf_counter() - t_fwd_start) * 1000.0

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        t_cal_start = time.perf_counter()
        predictions_dict = {}
        flagged_count = 0
        highest_disease = config.class_names[0]
        highest_prob = -1.0

        raw_logits_map = {}
        raw_probs_map = {}
        cal_probs_map = {}
        thresholds_map = {}
        predicted_labels_map = {}

        for idx, disease in enumerate(config.class_names):
            l_val = float(logits_arr[idx])
            p_val = float(probs_arr[idx])
            thresh = float(active_thresholds.get(disease, self._legacy_densenet_nih_thresholds.get(disease, DEFAULT_NIH_THRESHOLDS.get(disease, 0.50))))
            flag = bool(p_val >= thresh)

            raw_logits_map[disease] = round(l_val, 6)
            raw_probs_map[disease] = round(p_val, 6)
            cal_probs_map[disease] = round(p_val, 6)
            thresholds_map[disease] = round(thresh, 6)
            predicted_labels_map[disease] = flag

            if flag:
                flagged_count += 1
            if p_val > highest_prob:
                highest_prob = p_val
                highest_disease = disease

            margin_val = round(p_val - thresh, 4)
            predictions_dict[disease] = DiseasePrediction(
                probability=round(p_val, 4),
                threshold=round(thresh, 4),
                experimental_flag=flag,
                margin=margin_val,
                decision_margin=margin_val,
                threshold_separation=margin_val
            )
        cal_ms = (time.perf_counter() - t_cal_start) * 1000.0

        req_id = str(uuid.uuid4())
        telemetry = {
            "request_id": req_id,
            "decoding_ms": 0.0,
            "validation_ms": 0.0,
            "preprocessing_ms": round(prep_ms, 3),
            "forward_pass_ms": round(fwd_ms, 3),
            "calibration_ms": round(cal_ms, 3),
            "gradcam_ms": 0.0,
            "total_inference_ms": round(elapsed_ms, 3),
            "cache_status": "NONE (FRESH_EXECUTION)",
            "prediction_source": "REAL_PYTORCH_FORWARD_PASS",
            "model_id": config.canonical_id,
            "model_architecture": config.architecture,
            "model_device": str(model_loader.device),
            "checkpoint_sha256": config.checkpoint_sha256
        }

        return XRayMultiLabelResponse(
            request_id=req_id,
            model_id=config.canonical_id,
            checkpoint_hash=config.checkpoint_sha256,
            operating_point_id=op_id,
            preprocessing_id=config.preprocessing_id,
            calibration_id=config.calibration_id,
            class_names=config.class_names,
            raw_logits=raw_logits_map,
            raw_probabilities=raw_probs_map,
            calibrated_probabilities=cal_probs_map,
            thresholds=thresholds_map,
            predicted_labels=predicted_labels_map,
            model=ModelInfo(
                id=config.canonical_id,
                architecture=config.architecture,
                task=config.task,
                training_dataset=config.training_dataset,
                checkpoint_epoch=config.checkpoint_epoch,
                input_dimensions=config.input_dimensions,
                checkpoint_filename=config.checkpoint_path.name,
                checkpoint_sha256=config.checkpoint_sha256
            ),
            predictions=predictions_dict,
            summary=PredictionSummary(
                flagged_conditions_count=flagged_count,
                highest_probability_disease=highest_disease,
                highest_probability_value=round(highest_prob, 4)
            ),
            inference_time_ms=round(elapsed_ms, 2),
            telemetry=telemetry
        )

    def predict_binary(self, image_bytes: bytes, model_id: str = "original_resnet18") -> XRayBinaryResponse:
        """Executes binary Normal vs. Abnormal classification via ResNet18."""
        if model_id not in ("original_resnet18", "blur_augmented_resnet18"):
            raise ResourceNotFoundError("Model", model_id)

        start_time = time.perf_counter()

        input_tensor = preprocessor.preprocess_bytes(image_bytes)
        input_tensor = input_tensor.to(model_loader.device)

        model = model_loader.get_model(model_id)

        with torch.no_grad():
            logits = model(input_tensor)
            prob = float(torch.sigmoid(logits).item())

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        threshold = RESNET18_THRESHOLDS.get(model_id, 0.1764627)
        flag = bool(prob >= threshold)
        classification = "Abnormal" if flag else "Normal"

        model_meta = model_loader.model_metadata.get(model_id, {})
        checkpoint_filename = "original_resnet18.pth" if model_id == "original_resnet18" else "blur_augmented_resnet18.pth"
        checkpoint_sha256 = (
            "a293bd9e441b2713e62b7de208611bf7cc97676ea1291ce2818ff3a497528b2f"
            if model_id == "original_resnet18"
            else "7d8634454d1ac0dfa2c2dbc8d0b08155512fb52b65c9db5a9171a5b59c7d3f24"
        )

        return XRayBinaryResponse(
            model=ModelInfo(
                id=model_id,
                architecture="ResNet18",
                task="Binary Normal vs Abnormal classification",
                training_dataset="IN-CXR",
                checkpoint_epoch=model_meta.get("epoch", 4 if model_id == "original_resnet18" else 1),
                input_dimensions=[224, 224, 3],
                checkpoint_filename=checkpoint_filename,
                checkpoint_sha256=checkpoint_sha256
            ),
            prediction=BinaryPrediction(
                abnormal_probability=round(prob, 4),
                calibrated_threshold=round(threshold, 4),
                classification=classification,
                experimental_flag=flag
            ),
            inference_time_ms=round(elapsed_ms, 2)
        )


xray_service = XRayService()

