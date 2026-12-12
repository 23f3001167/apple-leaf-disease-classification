# Apple Leaf Disease Classification

An end-to-end computer vision prototype for classifying apple leaves as healthy, rust or scab using TensorFlow, custom CNNs, MobileNetV2 transfer learning and Grad-CAM.

**Author:** Malireddy Thanoj Kumar

## Results

Recorded exported test results (260 images):

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Custom CNN | 50.77% | 50.68% |
| Frozen MobileNetV2 | 88.85% | 88.39% |
| Fine-tuned MobileNetV2 | **93.46%** | **93.27%** |

The final exported model classified 243 of 260 images correctly. These figures come from the bundled [metrics](results/metrics/model_comparison.csv) and [summary](results/metrics/final_results_summary.txt), not a new training run. The historical academic report and notebook narrative describe a different recorded run (91.15% final accuracy); the discrepancy has not been reconciled.

![Exported results dashboard](results/figures/05_FINAL_PROJECT_DASHBOARD.png)

## Approach

Dataset validation → stratified splitting → image preprocessing and training-only augmentation → custom CNN → frozen MobileNetV2 → selective fine-tuning → evaluation → Grad-CAM → single-image inference.

The dataset contains 1,730 RGB images across three classes. MobileNetV2 uses ImageNet weights, global average pooling and a three-class softmax head. Fine-tuning uses a smaller learning rate and freezes batch-normalization layers.

## Getting started

Install Python in a compatible TensorFlow environment, then run from the repository root:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter notebook notebooks/apple_leaf_classification.ipynb
```

First follow the [dataset setup instructions](data/README.md). Run the notebook cells in order. Internet access may be required for pretrained weights. A GPU is recommended but not required. Trained checkpoints are generated locally and are not bundled. Dependencies are inherited from the original project and are not version-pinned.

## Repository layout

```text
notebooks/   Training, evaluation and inference notebook
data/        Dataset download and setup instructions
results/     Original exported figures and metrics
docs/        Academic report, presentation and detailed notes
models/      Generated checkpoints (ignored by Git)
```

New result exports go to `results/generated/`, keeping the bundled figures intact.

## Explainability and limitations

Grad-CAM highlights regions influencing predictions, but is not a validated lesion segmentation method. High confidence does not guarantee correctness. The dataset is limited, near-duplicates were not ruled out, and field-image generalization has not been established. This is an academic prototype, not a professional agricultural diagnostic system.

## Documentation

[Project report](docs/project_report.pdf) · [Presentation](docs/project_presentation.pptx) · [Historical academic notes](docs/academic_project_notes.md)

Dataset rights remain with the original provider. No repository license is asserted pending author selection.
