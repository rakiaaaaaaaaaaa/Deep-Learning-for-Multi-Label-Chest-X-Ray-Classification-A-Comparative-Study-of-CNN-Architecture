# Deep Learning for Multi-Label Chest X-ray Classification

### A Comparative Study of CNN Architectures and Model Reliability Using NIH ChestX-ray14

<p align="center">

  **Medical Imaging · Deep Learning · Computer Vision · Explainable AI**

</p>

---

## Table of Contents

- [Overview](#overview)
- [Research Objectives](#research-objectives)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [System Architecture](#system-architecture)
- [Deep Learning Models](#deep-learning-models)
- [Experimental Design](#experimental-design)
- [Evaluation Metrics](#evaluation-metrics)
- [Explainable AI](#explainable-ai)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Experiments](#running-the-experiments)
- [Results and Analysis](#results-and-analysis)
- [Reproducibility](#reproducibility)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [References](#references)

---

## Overview

Chest X-ray interpretation is an important component of medical imaging. Deep learning, particularly Convolutional Neural Networks (CNNs), provides an opportunity to investigate automated detection of radiographic abnormalities.

This project investigates **multi-label chest X-ray classification** using the NIH ChestX-ray14 dataset.

Unlike conventional multi-class classification, where an image belongs to a single category, multi-label classification allows several abnormalities to be associated with the same image.

The objective is to develop, train, and compare multiple CNN architectures to predict 14 different thoracic findings from frontal chest radiographs.

Beyond classification performance, the project emphasizes experimental reliability, patient-level data separation, class imbalance, model comparison, and preliminary visual interpretability.

The implementation uses PyTorch and Torchvision, with experiments designed to run on Kaggle GPU infrastructure.

### Research focus

**Deep Learning for Multi-Label Chest X-ray Classification: A Comparative Study of CNN Architectures and Model Reliability**

The project investigates whether different CNN architectures exhibit meaningful differences in predictive performance and how experimental design choices influence model reliability.

---

## Research Objectives

The main objectives are:

1. Develop a reproducible multi-label classification pipeline for chest radiographs.
2. Compare different CNN architectures using a consistent experimental setup.
3. Investigate transfer learning using ImageNet-pretrained weights.
4. Address class imbalance through positive-class weighting.
5. Evaluate models using clinically relevant classification metrics.
6. Prevent patient-level data leakage through patient-disjoint dataset splitting.
7. Investigate model interpretability using Grad-CAM.
8. Produce reproducible experimental results and model checkpoints.

---

## Dataset

### NIH ChestX-ray14

The project uses the **NIH ChestX-ray14** dataset, a large publicly available chest radiograph collection.

| Characteristic | Description |
|---|---|
| Dataset | NIH ChestX-ray14 |
| Approximate images | 112,000 |
| Number of findings | 14 |
| Image type | Frontal chest radiographs |
| Learning task | Multi-label classification |
| Labels | Report-derived labels |
| Patient identifiers | Available in the metadata |

Dataset access:

- [NIH ChestX-ray Dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC)
- [Kaggle NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data)

### Target findings

The classification task includes 14 thoracic findings:

1. Atelectasis
2. Cardiomegaly
3. Consolidation
4. Edema
5. Effusion
6. Emphysema
7. Fibrosis
8. Hernia
9. Infiltration
10. Mass
11. Nodule
12. Pleural Thickening
13. Pneumonia
14. Pneumothorax

Each image is represented by a 14-dimensional binary target vector.

### Dataset considerations

The dataset presents several methodological challenges:

- Significant class imbalance between findings.
- Multiple abnormalities can occur in one image.
- Some findings have relatively few positive examples.
- Labels are extracted automatically from radiology reports and may contain noise.

An important design decision is to split the dataset at the patient level rather than randomly splitting individual images.

This prevents images from the same patient from appearing in both training and evaluation datasets.

---

## Methodology

The experimental pipeline consists of the following stages:

1. Dataset discovery and metadata loading.
2. Image indexing and validation.
3. Exploratory data analysis.
4. Label distribution analysis.
5. Patient-disjoint dataset splitting.
6. Image preprocessing and augmentation.
7. CNN architecture initialization.
8. Multi-label model training.
9. Validation-based model selection.
10. Threshold optimization.
11. Final test evaluation.
12. Grad-CAM visualization and result export.

### Multi-label classification

Given an input chest X-ray image \(x\), the model produces 14 independent prediction scores:

\[
f_\theta(x)=[p_1,p_2,\ldots,p_{14}]
\]

Each output probability is calculated using a sigmoid function:

\[
p_i=\frac{1}{1+e^{-z_i}}
\]

This allows multiple findings to be predicted simultaneously.

### Loss function

The primary objective uses Binary Cross-Entropy with Logits:

\[
L=-\frac{1}{14}\sum_{i=1}^{14}
[y_i\log(p_i)+(1-y_i)\log(1-p_i)]
\]

To investigate class imbalance, the project also supports positive-class weighting:

\[
w_i=\frac{N_{\text{negative},i}}{N_{\text{positive},i}}
\]

The weights are calculated using training data only.

---

## System Architecture

The project follows a modular research pipeline.

```mermaid
flowchart TD
    A["NIH ChestX-ray14 Dataset"] --> B["Dataset Discovery"]
    B --> C["Metadata and Image Validation"]
    C --> D["Exploratory Data Analysis"]
    D --> E["Patient-Level Data Splitting"]
    E --> F["Image Preprocessing"]
    F --> G["Data Augmentation"]
    G --> H["CNN Model Training"]

    H --> I["ResNet50"]
    H --> J["DenseNet121"]
    H --> K["EfficientNet-B0"]

    I --> L["Validation"]
    J --> L
    K --> L

    L --> M["Model Selection"]
    M --> N["Threshold Optimization"]
    N --> O["Held-Out Test Evaluation"]
    O --> P["Performance Analysis"]
    O --> Q["Grad-CAM"]
    P --> R["Research Results"]
    Q --> R
```

### Dataset splitting

The dataset is divided into three patient-disjoint subsets:

| Split | Target proportion | Purpose |
|---|---:|---|
| Training | 80% | Model optimization |
| Validation | 10% | Model selection and threshold tuning |
| Testing | 10% | Final independent evaluation |

The actual image counts may vary because the split is performed by patient rather than by individual image.

---

## Deep Learning Models

Three CNN architectures are investigated.

| Architecture | Main characteristics | Experimental role |
|---|---|---|
| ResNet50 | Residual connections | Baseline |
| DenseNet121 | Dense connectivity and feature reuse | Main reference architecture |
| EfficientNet-B0 | Compound model scaling | Computational efficiency comparison |

### 1. ResNet50

ResNet50 uses residual connections to facilitate the training of deeper neural networks.

It serves as a baseline for evaluating the other architectures.

### 2. DenseNet121

DenseNet121 connects feature maps across multiple layers, encouraging feature reuse and improving information propagation.

It is particularly relevant to medical image classification research because of its relationship to the CheXNet research.

### 3. EfficientNet-B0

EfficientNet-B0 uses compound scaling to balance network depth, width, and input resolution.

It provides an opportunity to investigate the relationship between predictive performance and computational efficiency.

### Transfer learning

The models support ImageNet-pretrained weights.

Their original classification heads are replaced with new output layers containing 14 independent logits.

---

## Experimental Design

The project investigates several research questions.

| Experiment | Comparison | Research question |
|---|---|---|
| E1 | ResNet50 vs DenseNet121 vs EfficientNet-B0 | Which architecture performs best? |
| E2 | Standard BCE vs weighted BCE | Does class weighting improve minority-class performance? |
| E3 | Different training configurations | How does optimization affect generalization? |
| E4 | Different input resolutions | Does image resolution influence performance? |
| E5 | PyTorch vs TensorFlow/Keras | How consistent are independent implementations? |

### Training configuration

The experimental configuration is designed around the following parameters:

| Parameter | Intended full-scale configuration |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Input resolution | 224 × 224 |
| Batch size | 32 |
| Training duration | 20–30 epochs |
| Early stopping | Planned |
| Mixed precision | Enabled when supported |
| Pretrained weights | ImageNet |
| Random seed | 42 |
| Loss | BCEWithLogitsLoss |
| Class imbalance | Optional positive-class weighting |

**Important:** The initial executable notebook has quick-run defaults of 2 epochs and capped dataset splits. The 20–30 epoch configuration is the intended full-scale experiment and requires updating the training configuration and implementing early stopping before claiming those settings as completed experiments.

---

## Evaluation Metrics

Because this is a multi-label classification problem with significant class imbalance, accuracy alone is not an appropriate primary evaluation metric.

The project uses:

| Metric | Purpose |
|---|---|
| ROC-AUC | Measures discrimination across thresholds |
| Average Precision (PR-AUC) | Evaluates precision-recall performance |
| Macro F1 | Measures average per-class classification performance |
| Micro ROC-AUC | Measures aggregated discrimination |
| Micro Average Precision | Measures aggregated precision-recall performance |
| Sensitivity | Measures positive-case detection |
| Specificity | Measures negative-case identification |

### Model selection

Model selection is based on validation macro ROC-AUC.

Classification thresholds are optimized using validation predictions only.

The selected model is subsequently evaluated on the held-out test set.

The test set must not be used to select architectures, tune thresholds, or optimize hyperparameters.

### Results visualization

The evaluation pipeline produces:

- Training and validation loss curves.
- Per-finding ROC-AUC.
- Per-finding Average Precision.
- Positive test sample counts.
- Classification metrics.
- Model comparison tables.

---

## Explainable AI

### Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to investigate which image regions contribute to a model's prediction.

The implementation generates:

1. Original chest X-ray.
2. Grad-CAM heatmap.
3. Heatmap overlay on the original image.

Grad-CAM provides a preliminary visual interpretation of model behavior.

These visualizations should not be interpreted as proof that a model has learned clinically meaningful features.

---

## Repository Structure

The repository is organized to separate data handling, model development, training, evaluation, and research outputs.

```text
medical-image-classification-research/
│
├── configs/
│   ├── resnet50.yaml
│   ├── densenet121.yaml
│   └── efficientnet_b0.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_results_analysis.ipynb
│
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   └── transforms.py
│   │
│   ├── models/
│   │   ├── resnet.py
│   │   ├── densenet.py
│   │   └── efficientnet.py
│   │
│   ├── training/
│   │   ├── train.py
│   │   └── losses.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── plots.py
│   │
│   └── utils/
│       └── reproducibility.py
│
├── tensorflow/
│   └── densenet_keras.py
│
├── experiments/
├── results/
├── reports/
│
├── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

The dataset, trained checkpoints, and large experimental outputs are stored separately from the source code and are not committed to GitHub.

---

## Installation

### Requirements

- Python 3.10+
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Pillow
- tqdm
- Kaggle GPU or another compatible CUDA environment

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/medical-image-classification-research.git

cd medical-image-classification-research
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Linux/macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Experiments

### Kaggle environment

The primary execution environment is Kaggle Notebooks.

1. Create a Kaggle notebook.
2. Enable GPU acceleration.
3. Attach the NIH ChestX-ray14 dataset.
4. Configure the dataset path.
5. Install any missing dependencies.
6. Configure the selected architecture and training parameters.
7. Execute the training pipeline.

The data loader supports both extracted image files and ZIP archives, allowing images to be accessed without extracting all image archives into additional working storage.

### Running training

The modular training entry point is:

```bash
python train.py --config configs/densenet121.yaml
```

The command assumes the repository implements the corresponding configuration-based entry point.

### Exported outputs

The experiment generates a results directory containing:

- Model checkpoints.
- Training histories.
- Dataset split statistics.
- Per-class evaluation metrics.
- Test predictions.
- Validation-selected thresholds.
- Performance plots.
- Grad-CAM examples.
- JSON experiment summaries.

Large output files should be retained as Kaggle artifacts or external research storage rather than committed to Git.

---

## Results and Analysis

Experimental results will be documented after completing the full-scale training runs.

The final comparison should include:

| Model | Macro ROC-AUC | Macro AP | Macro F1 | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| ResNet50 | TBD | TBD | TBD | TBD | TBD |
| DenseNet121 | TBD | TBD | TBD | TBD | TBD |
| EfficientNet-B0 | TBD | TBD | TBD | TBD | TBD |

Results must be calculated from the held-out test set using the model-selection and thresholding procedure described above.

No performance values are reported until the corresponding experiments have been executed.

### Research analysis

The final report will investigate:

- Which architecture achieves the best overall performance?
- Which findings are most difficult to classify?
- How does class imbalance affect minority findings?
- Are macro and micro metrics substantially different?
- Does the selected model generalize across patient groups?
- What do Grad-CAM visualizations reveal about model attention?

---

## Reproducibility

Reproducibility is an important component of this project.

The implementation incorporates:

- Fixed random seeds.
- Patient-disjoint dataset splitting.
- Training configuration exports.
- Saved model checkpoints.
- Training history exports.
- Validation-based model selection.
- Validation-based threshold optimization.
- Independent test evaluation.

Each experiment should document its architecture, pretrained weights, random seed, image resolution, batch size, optimizer, learning rate, training duration, and dataset split.

For stronger statistical reliability, important experiments should be repeated using multiple random seeds.

---

## Limitations and Responsible Use

This project is an academic research and educational prototype.

Several limitations must be considered:

1. NIH ChestX-ray14 uses report-derived labels that may contain uncertainty and noise.
2. Class imbalance can affect performance on less frequent findings.
3. Model performance does not establish clinical validity.
4. Grad-CAM visualizations do not establish causal explanations.
5. Results depend on the dataset split, training configuration, and computational environment.
6. No clinical validation or prospective evaluation is performed.

**Clinical disclaimer:** This project is not a medical diagnostic system. Its predictions must not be used to diagnose patients, guide treatment, or replace qualified medical professionals.

---

## References

1. Wang, X. et al. (2017). *ChestX-ray8: Hospital-Scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* CVPR.

2. Rajpurkar, P. et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning.*

3. Huang, G. et al. (2017). *Densely Connected Convolutional Networks.*

4. He, K. et al. (2016). *Deep Residual Learning for Image Recognition.*

5. Tan, M. and Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.*

6. Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.*

---

## Acknowledgements

This project uses the NIH ChestX-ray14 dataset and open-source deep learning tools.

- [NIH Clinical Center](https://www.nih.gov/)
- [PyTorch](https://pytorch.org/)
- [Torchvision](https://pytorch.org/vision/stable/index.html)
- [Scikit-learn](https://scikit-learn.org/)

---

**Project:** Deep Learning for Multi-Label Chest X-ray Classification

**Focus:** Medical Imaging · CNN Architectures · Transfer Learning · Model Evaluation · Explainable AI

**Status:** Research and experimental development
