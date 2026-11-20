import csv
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid
import torch
from backend.app.config import settings
from backend.app.core.errors import ModelNotLoadedError, ResourceNotFoundError
from backend.app.core.logging import logger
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
        self.nih_thresholds = self._load_nih_thresholds()

    def _load_nih_thresholds(self) -> Dict[str, float]:
        """Loads thresholds from CSV if available, otherwise uses verified constants."""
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
                logger.info(f"Loaded {len(thresholds)} calibrated thresholds from {csv_path}")
                return thresholds
            except Exception as e:
                logger.warning(f"Error reading thresholds CSV ({e}), using default verified constants.")
        return DEFAULT_NIH_THRESHOLDS.copy()

    def predict_multilabel(
        self,
        image_bytes: bytes,
        model_id: str = "densenet121_nih_6disease",
        generate_cam: bool = False,
        cam_target_disease: Optional[str] = None
    ) -> XRayMultiLabelResponse:
        """Executes 6-disease multi-label classification on a chest radiograph."""
        start_time = time.perf_counter()

        # Route to Phase 7 MultiScaleDenseNet121 if requested
        if model_id in ("phase7", "lungvision_phase7", "lungvision_phase7_msd121_224_direct", "msd121_224_weighted_bce_direct"):
            from backend.app.inference.prediction_engine import prediction_engine
            res = prediction_engine.predict(
                image_bytes,
                generate_cam=generate_cam,
                cam_target_disease=cam_target_disease
            )
            if res.get("status") == "REJECTED":
                raise ValueError(res.get("error", "Image rejected by quality screening"))

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            predictions_dict: Dict[str, DiseasePrediction] = {}
            flagged_count = 0
            highest_disease = LABELS_6_DISEASE[0]
            highest_prob = -1.0

            for disease in LABELS_6_DISEASE:
                detail = res["findings"].get(disease, {})
                prob = float(detail.get("probability", 0.0))
                thresh = float(detail.get("threshold", 0.50))
                flag = bool(detail.get("is_positive", False))
                conf_level = detail.get("confidence_level")
                margin_val = round(float(detail.get("margin", 0.0)), 4) if detail.get("margin") is not None else None
                clin_note = detail.get("clinical_note")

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

            return XRayMultiLabelResponse(
                model=ModelInfo(
                    id="lungvision_phase7_msd121_224_direct",
                    architecture="MultiScaleDenseNet121",
                    task="Multi-label chest X-ray disease classification (Phase 7 Validated)",
                    training_dataset="NIH ChestX-ray14",
                    checkpoint_epoch=4,
                    input_dimensions=[224, 224, 3],
                    checkpoint_filename="msd121_224_weighted_bce_direct.pth",
                    checkpoint_sha256="7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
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

        # 1. Preprocess input image to exact [1, 3, 224, 224] tensor
        t_prep_start = time.perf_counter()
        input_tensor = preprocessor.preprocess_bytes(image_bytes)
        input_tensor = input_tensor.to(model_loader.device)
        prep_ms = (time.perf_counter() - t_prep_start) * 1000.0

        # 2. Retrieve loaded model
        model = model_loader.get_model("densenet121_nih_6disease")

        # 3. Forward pass
        t_fwd_start = time.perf_counter()
        with torch.no_grad():
            logits = model(input_tensor)  # Shape: [1, 6]
            probabilities = torch.sigmoid(logits).squeeze(0).cpu().tolist()
        fwd_ms = (time.perf_counter() - t_fwd_start) * 1000.0

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # 4. Map probabilities and apply thresholds
        t_cal_start = time.perf_counter()
        predictions_dict: Dict[str, DiseasePrediction] = {}
        flagged_count = 0
        highest_disease = LABELS_6_DISEASE[0]
        highest_prob = -1.0

        for idx, disease in enumerate(LABELS_6_DISEASE):
            prob = float(probabilities[idx])
            threshold = float(self.nih_thresholds.get(disease, DEFAULT_NIH_THRESHOLDS[disease]))
            flag = bool(prob >= threshold)

            if flag:
                flagged_count += 1
            if prob > highest_prob:
                highest_prob = prob
                highest_disease = disease

            margin_val = round(abs(prob - threshold), 4)
            predictions_dict[disease] = DiseasePrediction(
                probability=round(prob, 4),
                threshold=round(threshold, 4),
                experimental_flag=flag,
                margin=margin_val,
                decision_margin=margin_val,
                threshold_separation=margin_val
            )
        cal_ms = (time.perf_counter() - t_cal_start) * 1000.0

        telemetry = {
            "request_id": str(uuid.uuid4()),
            "decoding_ms": 0.0,
            "validation_ms": 0.0,
            "preprocessing_ms": round(prep_ms, 3),
            "forward_pass_ms": round(fwd_ms, 3),
            "calibration_ms": round(cal_ms, 3),
            "gradcam_ms": 0.0,
            "total_inference_ms": round(elapsed_ms, 3),
            "cache_status": "NONE (FRESH_EXECUTION)",
            "prediction_source": "REAL_PYTORCH_FORWARD_PASS",
            "model_id": "densenet121_nih_6disease",
            "model_architecture": "DenseNet121",
            "model_device": str(model_loader.device),
            "checkpoint_sha256": "8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af"
        }

        model_meta = model_loader.model_metadata.get("densenet121_nih_6disease", {})

        return XRayMultiLabelResponse(
            model=ModelInfo(
                id="densenet121_nih_6disease",
                architecture="DenseNet121",
                task="Multi-label chest X-ray disease classification",
                training_dataset="NIH ChestX-ray14",
                checkpoint_epoch=model_meta.get("epoch", 4),
                input_dimensions=[224, 224, 3],
                checkpoint_filename="densenet121_nih_best.pth",
                checkpoint_sha256="8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af"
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

