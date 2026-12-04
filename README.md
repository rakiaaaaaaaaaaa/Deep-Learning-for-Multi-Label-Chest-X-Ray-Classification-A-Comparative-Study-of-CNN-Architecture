# NIH ChestX-ray14 Research Project

A modular PyTorch project for patient-disjoint, multi-label classification of the 14 NIH ChestX-ray14 findings. The dataset is not included.

## Repository structure

```text
NIH_ChestXray14_Organized_Project/
├── configs/
│   └── default.json
├── docs/
│   └── research_protocol.md
├── scripts/
│   └── run_experiment.py
├── src/
│   └── chestxray14/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── models.py
│       ├── metrics.py
│       ├── engine.py
│       └── utils.py
├── tests/
│   └── test_labels.py
├── results/
│   └── README.md
├── .gitignore
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

## Experiment

- Multi-label prediction of 14 report-derived findings.
- ResNet50, DenseNet121, and EfficientNet-B0.
- Patient-grouped train/validation/test split (approximately 70/15/15).
- Training-only positive-class weights.
- AdamW, learning-rate scheduling, up to 30 epochs, early stopping.
- Model selection on validation macro ROC-AUC.
- Validation-selected per-class F1 thresholds, with fixed 0.5 results also reported.
- Per-class and macro/micro discrimination metrics plus Brier score and 15-bin ECE.

## 1. Dataset setup

Do not commit the NIH dataset to GitHub. Attach it as a Kaggle notebook input. The code searches recursively below `/kaggle/input` for `Data_Entry_2017.csv` or `sample_labels.csv`, and indexes image files.

For local execution, pass the dataset root explicitly:

```bash
python scripts/run_experiment.py --data-root /path/to/nih-chestxray14
```

## 2. Kaggle setup

1. Create a Kaggle notebook and attach the NIH ChestX-ray14 dataset.
2. Enable a GPU accelerator.
3. Upload this repository as a Kaggle dataset, or clone it if Internet is enabled.
4. In a notebook cell, run:

```bash
!pip install -r /kaggle/working/NIH_ChestXray14_Organized_Project/requirements.txt
%cd /kaggle/working/NIH_ChestXray14_Organized_Project
!python scripts/run_experiment.py --data-root /kaggle/input --output-dir /kaggle/working/chestxray14_research/results
```

If pretrained ImageNet weights are not cached, allow Internet access so torchvision can retrieve them, or set `"pretrained": false` in `configs/default.json` and document that deviation.

## 3. Run locally

Create an environment, install dependencies, then run:

```bash
pip install -r requirements.txt
python scripts/run_experiment.py --data-root /path/to/dataset
```

Override the configuration or model list:

```bash
python scripts/run_experiment.py \
  --data-root /path/to/dataset \
  --config configs/default.json \
  --models densenet121 \
  --output-dir results/local_run
```

## 4. Outputs

The runner writes the following to the output directory:

- `patient_disjoint_splits.csv`
- `split_positive_support.csv`
- `training_class_weights.csv`
- per-model best checkpoints and training histories
- `validation_model_comparison.csv`
- `validation_thresholds.csv`
- `test_per_class_metrics.csv`
- `test_summary.json`
- `test_predictions.csv`
- `experiment_config.json`

Large checkpoints and predictions should normally remain outside Git. Only publish small, shareable summary tables/figures after checking dataset terms.

## 5. Research limitations

- `GroupShuffleSplit` prevents patient overlap but does not guarantee multilabel stratification. Inspect the exported label supports before interpreting results.
- A complete three-model, 30-epoch run may exceed Kaggle time limits. Run one model at a time using `--models` if needed. Model selection is only meaningful when all intended models have completed.
- The default configuration uses one seed. Repeat with multiple seeds and patient-level bootstrap confidence intervals before making strong inferential claims.
- Grad-CAM and patient-level bootstrap confidence intervals are not implemented in this code version; see the protocol.
- NIH ChestX-ray14 labels are report-derived weak labels, not adjudicated diagnoses.
- Research/education only. Not a clinical diagnostic system.

## 6. GitHub publishing

```bash
git init
git add .
git commit -m "Add modular NIH ChestX-ray14 research project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

The `.gitignore` excludes data archives, image folders, checkpoints, and generated outputs.
