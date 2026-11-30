"""
LungVision AI — High-Resolution Multi-Scale Grad-CAM Generator.

Leverages the multi-scale feature fusion layer (P2+P3+P4 at 56x56 resolution)
of Phase 7 MultiScaleDenseNet121 to produce localized, high-resolution visual
explainability heatmaps for each target disease.
"""

import base64
import io
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib.cm as cm

from backend.app.models.multiscale_densenet import DISEASE_LABELS


class GradCAMGenerator:
    """Generates localized Grad-CAM heatmaps for MultiScaleDenseNet121."""

    def __init__(self, target_layer_name: str = "fuse"):
        self.target_layer_name = target_layer_name

    @staticmethod
    def downsample_heatmap_grid(cam_norm: np.ndarray, grid_size: int = 32) -> List[List[float]]:
        """Downsamples a normalized 2D Grad-CAM map into a compact 32x32 float grid for 3D projection."""
        if cam_norm.ndim != 2 or cam_norm.size == 0:
            return []
        tensor = torch.from_numpy(cam_norm.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        pooled = F.interpolate(tensor, size=(grid_size, grid_size), mode="bilinear", align_corners=False)
        arr = pooled.squeeze(0).squeeze(0).clamp(0.0, 1.0).numpy()
        return [[round(float(val), 4) for val in row] for row in arr]

    def generate(
        self,
        model: torch.nn.Module,
        input_tensor: torch.Tensor,
        target_idx: int,
        original_image: Optional[Image.Image] = None,
        model_id: Optional[str] = None,
    ) -> Dict:
        """
        Computes model-specific Grad-CAM for target_idx on input_tensor.
        Supports Phase7MultiScaleDenseNet121 ('.fuse') and torchvision DenseNet121 ('.features.norm5').
        Returns:
            {
                "disease": str,
                "target_idx": int,
                "model_id": Optional[str],
                "target_layer": str,
                "limitation_notice": str,
                "heatmap_normalized": np.ndarray (H, W),
                "overlay_base64": Optional[str],
                "heatmap_base64": Optional[str]
            }
        """
        model.eval()
        target_disease = DISEASE_LABELS[target_idx] if target_idx < len(DISEASE_LABELS) else f"Class_{target_idx}"

        fuse_layer = getattr(model, self.target_layer_name, None)
        x = input_tensor.clone().detach().requires_grad_(True)

        if fuse_layer is not None:
            resolved_layer_name = self.target_layer_name
            activations = []

            def forward_hook(module, inp, out):
                activations.append(out)

            hook = fuse_layer.register_forward_hook(forward_hook)
            try:
                with torch.enable_grad():
                    logits = model(x)
                    score = logits[0, target_idx]
                    grads = torch.autograd.grad(
                        score, activations[0], retain_graph=False, create_graph=False
                    )[0]
            finally:
                hook.remove()
            act = activations[0].detach()
            grads = grads.detach()
        elif hasattr(model, "features") and hasattr(model, "classifier"):
            # Torchvision DenseNet121: compute non-inplace ReLU after features.norm5 to avoid autograd mutation errors
            resolved_layer_name = "features.norm5"
            with torch.enable_grad():
                feat_maps = model.features(x)
                pooled = F.adaptive_avg_pool2d(F.relu(feat_maps, inplace=False), (1, 1)).flatten(1)
                logits = model.classifier(pooled)
                score = logits[0, target_idx]
                grads = torch.autograd.grad(
                    score, feat_maps, retain_graph=False, create_graph=False
                )[0]
            act = feat_maps.detach()
            grads = grads.detach()
        else:
            raise ValueError(f"Could not locate Grad-CAM target layer '{self.target_layer_name}' in model.")

        # Global average pool gradients to get channel importance weights
        weights = grads.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # Weighted combination of activation maps
        cam = (weights * act).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = F.relu(cam)

        # Upsample CAM to match target resolution
        target_h, target_w = (original_image.height, original_image.width) if original_image else (224, 224)
        cam = F.interpolate(cam, size=(target_h, target_w), mode="bilinear", align_corners=False)

        cam_arr = cam.squeeze().cpu().numpy()
        cam_min, cam_max = float(cam_arr.min()), float(cam_arr.max())
        if cam_max > cam_min:
            cam_norm = (cam_arr - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_arr)

        overlay_b64 = None
        heatmap_b64 = None

        if original_image is not None:
            # Generate jet colormap (compatible with all matplotlib versions)
            try:
                import matplotlib.pyplot as plt
                colormap = plt.get_cmap("jet")
            except Exception:
                colormap = cm.jet if hasattr(cm, "jet") else cm.viridis
            colored_cam = colormap(cam_norm)[:, :, :3]  # [H, W, 3] in [0, 1]
            colored_cam_uint8 = (colored_cam * 255).astype(np.uint8)

            # Base image in RGB
            orig_rgb = original_image.convert("RGB").resize((target_w, target_h), Image.Resampling.BILINEAR)
            orig_arr = np.array(orig_rgb, dtype=np.float32)

            # Alpha blend (0.55 original + 0.45 CAM heatmap)
            blended = (0.55 * orig_arr + 0.45 * (colored_cam * 255.0)).clip(0, 255).astype(np.uint8)
            overlay_pil = Image.fromarray(blended)

            buf = io.BytesIO()
            overlay_pil.save(buf, format="JPEG", quality=90)
            overlay_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

            cam_pil = Image.fromarray(colored_cam_uint8)
            buf2 = io.BytesIO()
            cam_pil.save(buf2, format="PNG")
            heatmap_b64 = f"data:image/png;base64,{base64.b64encode(buf2.getvalue()).decode('utf-8')}"

        return {
            "disease": target_disease,
            "target_idx": target_idx,
            "model_id": model_id,
            "target_layer": resolved_layer_name,
            "limitation_notice": (
                "Grad-CAM highlights image regions contributing to this model's activation score for research "
                "explainability only. It is not a clinically validated lesion segmentation or anatomical localization."
            ),
            "heatmap_normalized": cam_norm,
            "heatmap_grid": self.downsample_heatmap_grid(cam_norm, grid_size=32),
            "overlay_base64": overlay_b64,
            "heatmap_base64": heatmap_b64
        }


gradcam_generator = GradCAMGenerator()
