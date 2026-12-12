# Apple Leaf Disease Classification Using Deep Learning and Transfer Learning

## Minor Project — Machine Learning

**Student**
**Malireddy Thanoj Kumar** — O210757, E4 CSE-3  

**Programme:** B.Tech — Computer Science and Engineering  
**Domain:** Machine Learning / Deep Learning / Computer Vision  
**Environment:** Python, TensorFlow/Keras, Jupyter Notebook in VS Code  
**Final Model:** Fine-Tuned MobileNetV2  

---

## 1. Project Overview

This project develops an academic deep-learning prototype for classifying apple leaf images into three categories:

- **Healthy**
- **Rust**
- **Scab**

The project implements a complete machine-learning workflow: dataset inspection and cleaning, exploratory data analysis, independent training/validation/testing splits, a baseline CNN, MobileNetV2 transfer learning, fine-tuning, evaluation, error analysis, Grad-CAM explainability, single-image prediction, model saving/reloading, and automatic generation of final result files.

Three modelling stages are compared:

1. Baseline Convolutional Neural Network (CNN)
2. MobileNetV2 with the pretrained feature extractor frozen
3. Fine-Tuned MobileNetV2

The Fine-Tuned MobileNetV2 achieved the best final test performance.

---

## 2. Problem Definition and Objective

Apple leaf diseases can affect crop health and productivity. Manual visual identification may be difficult when symptoms appear similar or when many leaves must be inspected.

The objective is to build and evaluate an image-classification model that can distinguish healthy, rust, and scab apple leaves while following a reproducible machine-learning workflow.

### Objectives

- Inspect and clean the image dataset.
- Perform exploratory data analysis.
- Maintain separate training, validation, and testing data.
- Avoid test-data leakage during model development.
- Implement a custom CNN baseline.
- Apply transfer learning using MobileNetV2.
- Fine-tune selected MobileNetV2 layers.
- Evaluate using accuracy, loss, precision, recall, F1-score, confusion matrix, and classification reports.
- Compare all implemented models.
- Analyse incorrect and high-confidence predictions.
- Use Grad-CAM for model explainability.
- Provide an executable single-image prediction demonstration.
- Save and reload the final model.
- Automatically export final result figures and metric files.

---

## 3. Dataset Description

The project uses a public Apple Leaf Disease image dataset originally obtained through Kaggle.

**Total images:** 1,730  
**Image mode:** RGB

| Class | Images |
|---|---:|
| Healthy | 516 |
| Rust | 622 |
| Scab | 592 |
| **Total** | **1,730** |

Most original images have dimensions **2048 × 1365**, while one image has dimensions **1365 × 2048**. Images are resized to **224 × 224 × 3** for model input.

### Local Dataset Structure

```text
Dataset/
├── healthy/
├── rust/
└── scab/
```

The complete dataset is included in the submitted project folder, so the notebook does not depend on Kaggle paths when executed locally.

---

## 4. Data Dictionary

| Field | Description |
|---|---|
| `filepath` | Path to the image |
| `filename` | Image filename |
| `label` | Ground-truth class |
| `width` | Original image width |
| `height` | Original image height |
| `mode` | Image colour mode |
| `label_index` | Numeric representation of class |
| `true_index` | Ground-truth index during evaluation |
| `predicted_index` | Predicted class index |
| `predicted_label` | Predicted class |
| `confidence` | Prediction confidence |

---

## 5. Data Cleaning and Exploratory Analysis

Before modelling, the notebook checks:

- dataset and class-directory structure;
- image counts;
- corrupted images;
- image dimensions;
- RGB image mode;
- exact duplicate images;
- filenames repeated across classes;
- class distribution;
- representative samples from each class.

### Dataset Quality Findings

- **1,730** total images
- **0** corrupted images
- **0** exact duplicate groups
- **0** extra duplicate images
- **0** filenames shared across multiple classes
- All images are RGB
- 1,729 images: 2048 × 1365
- 1 image: 1365 × 2048

---

## 6. Training, Validation and Testing

The data is separated into independent training, validation, and testing subsets using a fixed random seed.

Approximate split:

- **70% Training**
- **15% Validation**
- **15% Testing**

The held-out test set contains **260 images**.

**Random seed:** `42`

The test set is reserved for final evaluation and is not used for model optimisation.

Data augmentation is applied to training data only. Validation and test images are not randomly augmented.

---

## 7. Algorithms and Model Selection

### Baseline CNN

A custom convolutional neural network is implemented as the baseline method.

**Test Accuracy: 80.00%**

### Frozen MobileNetV2

ImageNet-pretrained MobileNetV2 is used as a frozen feature extractor. The classification head uses global average pooling, dropout, and a three-class output layer.

**Test Accuracy: 86.54%**

### Fine-Tuned MobileNetV2

Selected deeper MobileNetV2 layers are unfrozen and trained using a small learning rate.

Key configuration:

- Total MobileNetV2 layers: **154**
- Fine-tuning begins around layer **124**
- Last **30 layers** considered
- Batch-normalisation layers remain frozen
- Trainable base layers after BatchNorm freezing: **19**

This model produced the strongest final performance.

---

## 8. Training Strategy

Training uses appropriate callbacks and settings, including:

- model checkpointing;
- learning-rate reduction when validation loss stops improving;
- early stopping where appropriate;
- restoration of best-performing weights;
- low learning rate during fine-tuning.

Workflow:

```text
Baseline CNN
      ↓
Frozen MobileNetV2 Transfer Learning
      ↓
Train Classification Head
      ↓
Unfreeze Selected Deep Layers
      ↓
Fine-Tune with Small Learning Rate
      ↓
Final Fine-Tuned MobileNetV2
```

---

## 9. Evaluation Metrics

Models are evaluated using:

- Accuracy
- Loss
- Precision
- Recall
- F1-score
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix
- Classification Report
- Training/Validation Accuracy Curves
- Training/Validation Loss Curves

---

## 10. Model Comparison

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Baseline CNN | 0.800000 | 0.797113 | 0.791263 | 0.793340 |
| MobileNetV2 (Frozen) | 0.865385 | 0.867621 | 0.863489 | 0.863153 |
| **MobileNetV2 (Fine-Tuned)** | **0.911538** | **0.908920** | **0.908818** | **0.908850** |

Fine-tuning provides the best overall performance.

---

## 11. Final Model Results

**Final Model:** Fine-Tuned MobileNetV2  
**Test Accuracy:** **91.15%**  
**Test Loss:** **0.2303**  
**Macro Precision:** **90.89%**  
**Macro Recall:** **90.88%**  
**Macro F1:** **90.89%**

### Class-wise Results

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Healthy | 0.8701 | 0.8701 | 0.8701 | 77 |
| Rust | 0.9677 | 0.9574 | 0.9626 | 94 |
| Scab | 0.8889 | 0.8989 | 0.8939 | 89 |

Rust achieved the strongest class-wise performance.

---

## 12. Error Analysis and Explainability

The notebook identifies misclassified test images and records their true class, predicted class, and confidence. High-confidence incorrect predictions are inspected to understand model limitations.

Grad-CAM is also used to visualise image regions influencing predictions. Heatmaps are produced for correctly classified and misclassified samples using the final MobileNetV2 convolutional representation.

This adds interpretability beyond aggregate classification scores.

---

## 13. Prediction Demonstration

The notebook contains an executable single-image prediction workflow.

For a selected apple-leaf image, it displays:

- input image;
- actual class when known;
- predicted class;
- prediction confidence;
- probabilities for healthy, rust, and scab.

Example:

```text
Actual Class    : RUST
Predicted Class : RUST
Confidence      : 100.00%
```

This serves as the project's short demonstration interface/executable prediction script.

---

## 14. Model Saving and Verification

The final model is saved locally under:

```text
Models/
└── apple_leaf_disease_mobilenetv2_final.keras
```

The saved model is reloaded and evaluated to verify persistence.

```text
Reloaded Model Test Accuracy: 91.15%
Reloaded Model Test Loss:     0.2303
```

---

## 15. Generated Results

The final notebook automatically clears the previous generated result output and creates a fresh `Results/` directory during execution.

The generated outputs include separate result figures for major evaluation results, CSV metric files, and a combined final project dashboard.

Typical output structure:

```text
Results/
├── 01_Model_Performance_Comparison.png
├── 02_Final_Confusion_Matrix.png
├── 03_Training_Accuracy_and_Loss.png
├── 04_Classwise_Precision_Recall_F1.png
├── 05_FINAL_PROJECT_DASHBOARD.png
├── model_comparison.csv
└── classwise_metrics.csv
```

The final dashboard summarises the dataset, model comparison, final metrics, confusion matrix, class-wise performance, accuracy curves, and loss curves.

---

## 16. Technology Stack

- Python
- TensorFlow
- Keras
- MobileNetV2
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- PIL/Pillow
- Jupyter Notebook
- Visual Studio Code

---

## 17. Reproducibility

The notebook records important experimental information including:

- random seed;
- TensorFlow version;
- NumPy version;
- Pandas version;
- image size;
- batch size;
- train/validation/test sizes;
- class names;
- learning rates;
- epoch settings;
- fine-tuning strategy;
- model checkpoints;
- final test accuracy and loss.

For reproducibility, run the notebook sequentially from the first cell to the final cell in a fresh Python/Jupyter kernel.

---

## 18. Project Folder Structure

The submitted ZIP should be extracted before execution.

```text
APPLE_LEAF_DISEASE_CLASSIFICATION/
│
├── Dataset/
│   ├── healthy/
│   ├── rust/
│   └── scab/
│
├── Models/
│   └── apple_leaf_disease_mobilenetv2_final.keras
│
├── Results/
│
├── code.ipynb
├── README.md
├── requirements.txt
├── Apple_Leaf_Disease_Classification_Project_Report.docx
└── Apple_Leaf_Disease_Classification_Presentation.pptx
```

The notebook uses the extracted project directory as its base path and therefore does not require manually changing Kaggle paths.

---

## 19. How to Run in VS Code

### 1. Extract the ZIP

Extract the complete project folder. Do not move only the notebook out of the folder.

### 2. Open the Folder

Open the extracted project folder in **Visual Studio Code**.

### 3. Install Python and Jupyter Support

Ensure Python is installed and enable the VS Code Python and Jupyter extensions if required.

### 4. Install Dependencies

From the project directory:

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not being used, install the libraries required by the notebook, including TensorFlow, NumPy, Pandas, Matplotlib, scikit-learn, and Pillow.

### 5. Open the Notebook

Open:

```text
code.ipynb
```

Select the appropriate Python kernel.

### 6. Run All Cells

Run the notebook sequentially from top to bottom.

The notebook automatically accesses:

```text
Dataset/healthy/
Dataset/rust/
Dataset/scab/
```

### 7. Check Generated Results

After successful execution, open:

```text
Results/
```

for the generated PNG figures, dashboard, and CSV results.

The final trained model is stored under:

```text
Models/
```

---

## 20. Common Deliverables

The project submission includes or implements the required deliverables:

| Required Deliverable | Status | Location / Implementation |
|---|---|---|
| Problem definition and objective | ✅ Completed | README, report, notebook |
| Dataset description | ✅ Completed | README, report, notebook |
| Data dictionary | ✅ Completed | README/report |
| Data cleaning | ✅ Completed | Notebook |
| Exploratory data analysis | ✅ Completed | Notebook |
| Training/validation/testing separation | ✅ Completed | Notebook |
| Data-leakage precautions | ✅ Completed | Notebook |
| Algorithm implementation | ✅ Completed | CNN + MobileNetV2 |
| Parameter/model selection | ✅ Completed | Notebook/report |
| Suitable evaluation metrics | ✅ Completed | Accuracy, precision, recall, F1, loss |
| Evaluation visualisations | ✅ Completed | `Results/` |
| Baseline comparison | ✅ Completed | CNN vs transfer-learning models |
| Demonstration | ✅ Completed | Single-image prediction section |
| Explainability | ✅ Completed | Grad-CAM |
| Reproducibility information | ✅ Completed | Notebook configuration |
| Source code | ✅ Completed | `minor-project.ipynb` |
| Dataset | ✅ Completed | `Dataset/` |
| Final trained model | ✅ Completed | `Models/` |
| Result images | ✅ Completed | `Results/` |
| Project report | ✅ Completed | `.docx` report |
| README | ✅ Completed | `README.md` |
| Presentation | ✅ Completed | `.pptx` presentation |

---

## 21. Final Submission Deliverables

The final project ZIP contains the materials required for evaluation:

1. **Source Code / Notebook** — complete training, evaluation, Grad-CAM, prediction, model verification, and result-export workflow.
2. **Dataset** — local Healthy, Rust, and Scab image directories.
3. **Project Report** — complete `.docx` academic project report.
4. **Results** — generated model-comparison, confusion-matrix, training-history, class-wise metric, and dashboard figures.
5. **Final Model** — saved Fine-Tuned MobileNetV2 `.keras` model.
6. **README** — setup, methodology, results, reproducibility, and execution instructions.
7. **Presentation** — completed project presentation for demonstration/evaluation.
8. **Short Demonstration** — executable single-image classification section in the notebook.

---

## 22. Key Findings

1. Baseline CNN achieved approximately **80.00%** test accuracy.
2. Frozen MobileNetV2 improved accuracy to approximately **86.54%**.
3. Fine-Tuned MobileNetV2 achieved **91.15%**.
4. Fine-tuning improved accuracy as well as macro precision, recall, and F1.
5. Rust achieved the strongest class-wise results.
6. Error analysis identified difficult high-confidence misclassifications.
7. Grad-CAM provides visual interpretation of model predictions.
8. Reloading the saved model reproduced **91.15%** test accuracy.

---

## 23. Limitations

- The dataset contains 1,730 images.
- Only three target classes are considered.
- Performance under substantially different real-world imaging conditions has not been established by this experiment.
- Visually similar symptoms can still cause incorrect classifications.
- High prediction confidence does not guarantee correctness.
- This system is an academic prototype and not a production agricultural diagnostic system.

---

## 24. Future Work

Possible extensions include:

- increasing dataset size and diversity;
- adding more apple diseases;
- evaluating an independent external dataset;
- comparing additional pretrained architectures;
- systematic hyperparameter optimisation;
- testing robustness under different lighting/background conditions;
- additional explainability methods;
- model compression or quantisation;
- development of a lightweight web/mobile demonstration.

---

## 25. Academic Scope

This work is a **B.Tech Machine Learning minor-project academic prototype** designed to demonstrate:

- image preprocessing;
- convolutional neural networks;
- transfer learning;
- fine-tuning;
- classification evaluation;
- error analysis;
- explainable AI;
- reproducible machine-learning experimentation.

It should not be treated as a production agricultural decision system without further independent validation.

---

## 26. Conclusion

This project demonstrates an end-to-end deep-learning workflow for classifying apple leaves as healthy, rust, or scab.

A custom CNN establishes the baseline, frozen MobileNetV2 demonstrates the benefit of transfer learning, and selective MobileNetV2 fine-tuning produces the strongest model. The final model achieves **91.15% test accuracy** and approximately **90.89% Macro F1-score**.

In addition to model training, the project includes data-quality checks, independent train/validation/test splits, multiple evaluation metrics, confusion-matrix analysis, class-wise results, error analysis, Grad-CAM explainability, single-image prediction, model saving/reloading, reproducibility information, and automatically generated final result files.

---

## 27. Final Results at a Glance

| Item | Result |
|---|---|
| Dataset Size | 1,730 images |
| Classes | Healthy, Rust, Scab |
| Number of Classes | 3 |
| Model Input | 224 × 224 RGB |
| Baseline CNN Accuracy | 80.00% |
| Frozen MobileNetV2 Accuracy | 86.54% |
| **Fine-Tuned MobileNetV2 Accuracy** | **91.15%** |
| Final Test Loss | **0.2303** |
| Macro Precision | **90.89%** |
| Macro Recall | **90.88%** |
| Macro F1 | **90.89%** |
| Test Samples | 260 |
| Best Model | Fine-Tuned MobileNetV2 |
| Explainability | Grad-CAM |
| Model Format | `.keras` |

---

## 28. Submission Checklist

- [x] Problem definition and objective
- [x] Public dataset / submitted dataset
- [x] Dataset description
- [x] Data dictionary
- [x] Data cleaning
- [x] Exploratory data analysis
- [x] Training/validation/testing separation
- [x] Data-leakage precautions
- [x] Reproducibility configuration
- [x] Baseline CNN
- [x] Transfer-learning model
- [x] Fine-tuned model
- [x] Accuracy and loss evaluation
- [x] Precision, recall and F1 evaluation
- [x] Confusion matrix
- [x] Baseline/model comparison
- [x] Error analysis
- [x] Grad-CAM explainability
- [x] Prediction demonstration
- [x] Model saving and reload verification
- [x] Result PNG generation
- [x] Final dashboard
- [x] Source code / notebook
- [x] README
- [x] Final project report
- [x] Presentation

---

## 29. Author

### Malireddy Thanoj Kumar
- **Student ID:** O210757
- **Class:** E4 CSE-3

**Programme:** B.Tech — Computer Science and Engineering

---

## Acknowledgement

This project uses a publicly available Apple Leaf Disease image dataset and the MobileNetV2 architecture with pretrained ImageNet weights available through TensorFlow/Keras.

The project has been developed for academic evaluation as part of the B.Tech Machine Learning minor project