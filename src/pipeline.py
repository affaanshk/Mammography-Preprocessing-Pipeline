# pipeline.py
import os
import cv2

try:  # Package import: from src.pipeline import MammographyPreprocessingPipeline
    from .normalization import normalize_intensity
    from .pectoral_suppression import PectoralRemover
    from .mask_blending import apply_clean, smooth_and_feather_mask, apply_mask_blend
except ImportError:  # Script-style import when src/ is on PYTHONPATH
    from normalization import normalize_intensity
    from pectoral_suppression import PectoralRemover
    from mask_blending import apply_clean, smooth_and_feather_mask, apply_mask_blend


class MammographyPreprocessingPipeline:
    def __init__(self, weights_path, device=None):
        self.remover = PectoralRemover(model_path=weights_path, device=device)

    def preprocess_image(self, image_path):
        """Run pectoral suppression, artifact suppression, blending and normalization."""
        raw_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if raw_img is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")

        pred_mask = self.remover.predict_mask(raw_img)
        cleaned_tissue, _ = self.remover.remove_pectoral(raw_img, pred_mask)
        artifact_suppressed = apply_clean(cleaned_tissue, pred_mask)
        feather_mask = smooth_and_feather_mask(artifact_suppressed)
        final_blended_output = apply_mask_blend(artifact_suppressed, feather_mask)
        return normalize_intensity(final_blended_output)


def process_directory(input_dir, output_dir, pipeline_instance):
    """Process supported image files recursively, preserving directory structure."""
    for root, _, files in os.walk(input_dir):
        rel_root = os.path.relpath(root, input_dir)
        save_root = os.path.join(output_dir, rel_root)
        os.makedirs(save_root, exist_ok=True)

        for filename in files:
            if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            in_path = os.path.join(root, filename)
            out_path = os.path.join(save_root, filename)
            try:
                processed = pipeline_instance.preprocess_image(in_path)
                if not cv2.imwrite(out_path, processed):
                    raise OSError(f"Could not write output image: {out_path}")
            except Exception as exc:
                print(f"Error processing {in_path}: {exc}")
