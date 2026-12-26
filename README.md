# Mammography Preprocessing Pipeline

A modular research implementation for mammography image preparation, including pectoral-region suppression, acquisition-artifact suppression, boundary blending and intensity normalization.

## Research context

Developed in the context of a research internship in Medical Image Analysis and Deep Learning. The repository contains image-processing code and a model-backed pectoral suppression component. It is a research workflow, not a clinically validated diagnostic system.

## Related research repositories

- [Mammography-Pectoral-Segmentation-U-Net](https://github.com/affaanshk/Mammography-Pectoral-Segmentation-U-Net)
- [AF-ViT-MAGNet-Breast-Cancer-Classification](https://github.com/affaanshk/AF-ViT-MAGNet-Breast-Cancer-Classification)
- [BCR-Research overview](https://github.com/affaanshk/BCR-Research)

## Pipeline

```mermaid
flowchart TD
    A[Input Mammogram] --> B[Pectoral Segmentation]
    B --> C[Pectoral Suppression]
    C --> D[Artifact Suppression]
    D --> E[Boundary Blending]
    E --> F[Intensity Normalization]
    F --> G[Processed Image]
```

## Engineering components

- **Pectoral suppression:** U-Net with a ResNet-18 encoder; expects a compatible three-class segmentation checkpoint.
- **Artifact suppression:** Uses the predicted class mask and distance-transform/Gaussian smoothing operations.
- **Boundary blending:** Morphological cleanup and Gaussian feathering of a foreground/background mask.
- **Normalization:** Standardizes output intensity values.

## Repository layout

```text
src/
├── pipeline.py
├── pectoral_suppression.py
├── mask_blending.py
├── normalization.py
└── utils.py
```

## Usage

Run from the repository root. Install dependencies from `requirements.txt`, then use:

```python
from src.pipeline import MammographyPreprocessingPipeline

pipeline = MammographyPreprocessingPipeline(
    weights_path="path/to/compatible_segmentation_checkpoint.pth"
)
processed_image = pipeline.preprocess_image("path/to/mammogram.png")
```

The checkpoint is not included. The model loader uses strict state-dictionary matching; checkpoints produced by a different architecture will be rejected rather than partially loaded. Input image dimensions are preserved in the returned processed image.

## Technologies

Python, PyTorch, Torchvision, OpenCV, NumPy, SciPy, Pillow, scikit-learn and Pandas.

## Limitations

- Model weights and source datasets are not distributed in this repository.
- Results depend on the provenance, preprocessing and compatibility of the supplied checkpoint.
- The pipeline is an experimental research implementation and is not intended for clinical decision-making.

## License

MIT License. See [LICENSE](LICENSE).
