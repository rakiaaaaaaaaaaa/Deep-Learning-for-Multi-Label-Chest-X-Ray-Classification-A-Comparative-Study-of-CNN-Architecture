"""Configuration loading and label definitions."""
import json
from pathlib import Path

LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Effusion", "Emphysema", "Fibrosis", "Hernia",
    "Infiltration", "Mass", "Nodule", "Pleural_Thickening",
    "Pneumonia", "Pneumothorax",
]

DEFAULT_CONFIG = {
    "seed": 42, "image_size": 224, "batch_size": 32,
    "max_epochs": 30, "patience": 5, "learning_rate": 1e-4,
    "weight_decay": 1e-4, "num_workers": 2,
    "positive_weight_cap": 20.0, "pretrained": True,
    "models": ["resnet50", "densenet121", "efficientnet_b0"],
    "validation_min_positive_for_threshold": 20,
}

def load_config(path=None):
    config = DEFAULT_CONFIG.copy()
    if path:
        with Path(path).open("r", encoding="utf-8") as f:
            config.update(json.load(f))
    return config
