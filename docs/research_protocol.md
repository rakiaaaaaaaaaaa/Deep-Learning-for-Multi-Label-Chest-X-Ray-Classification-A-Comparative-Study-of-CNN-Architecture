# Research protocol: NIH ChestX-ray14

## Objective
Compare ResNet50, DenseNet121, and EfficientNet-B0 for 14-label chest radiograph finding classification using NIH ChestX-ray14.

## Dataset and labels
Use the NIH ChestX-ray14 metadata and images supplied separately through Kaggle. The 14 target labels are report-derived weak labels. `No Finding` maps to an all-zero target vector.

## Data partitioning
Partition by `Patient ID` into train, validation, and test sets using two-stage GroupShuffleSplit (approximately 70/15/15 by image count). Verify that patient IDs do not overlap. This method does not perform multilabel stratification; inspect and report per-label support in each partition.

## Preprocessing
Resize images to 224×224. Apply small random rotations and horizontal flips to training images only. Normalize with ImageNet mean and standard deviation.

## Optimization
Train with BCEWithLogitsLoss and positive-class weights calculated only from the training partition (capped at 20). Use AdamW, ReduceLROnPlateau, a maximum of 30 epochs, and early stopping after five epochs without validation macro ROC-AUC improvement.

## Model selection and thresholds
Select the architecture using validation macro ROC-AUC. Select per-class F1 thresholds on validation data only; use 0.5 for labels with fewer than 20 validation positives or only one observed class. Report fixed-0.5 and validation-tuned threshold metrics separately.

## Evaluation
Report per-class ROC-AUC, average precision, F1, sensitivity, specificity; macro/micro ROC-AUC and average precision; Brier score; and 15-bin expected calibration error. Evaluate the held-out test partition only after architecture selection and threshold determination.

## Additional work required before publication
1. Repeat training with multiple random seeds.
2. Add patient-level bootstrap confidence intervals.
3. Add Grad-CAM qualitative review with a defined sampling protocol.
4. Document exact dataset version, image count, metadata coverage, runtime, hardware, and any incomplete model runs.
5. Discuss weak-label noise, class imbalance, domain shift, and the lack of clinical validation.

## Intended use
Research and education only. This model is not validated for clinical diagnosis or decision-making.
