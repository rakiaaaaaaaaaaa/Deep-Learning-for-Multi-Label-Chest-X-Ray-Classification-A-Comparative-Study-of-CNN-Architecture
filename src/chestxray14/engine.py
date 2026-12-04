"""Training, validation prediction, and experiment orchestration."""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

from .config import LABELS
from .metrics import safe_macro_auc, choose_f1_thresholds, calibration_ece, per_class_metrics
from .models import build_model

@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    ys, probs, image_ids, patient_ids = [], [], [], []
    for x, y, ids, patients in loader:
        logits = model(x.to(device, non_blocking=True))
        ys.append(y.numpy())
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
        image_ids.extend(list(ids))
        patient_ids.extend(list(patients))
    return np.concatenate(ys), np.concatenate(probs), np.asarray(image_ids), np.asarray(patient_ids)

def train_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total, count = 0.0, 0
    for x, y, _, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(x)
        count += len(x)
    return total / max(count, 1)

def fit_model(name, train_loader, val_loader, pos_weight, config, device, output_dir):
    model = build_model(name, pretrained=config["pretrained"]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-7
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_auc, best_epoch, stale = -np.inf, 0, 0
    history = []
    checkpoint = Path(output_dir) / f"{name}_best.pt"

    for epoch in range(1, config["max_epochs"] + 1):
        start = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
        y_val, p_val, _, _ = predict_loader(model, val_loader, device)
        val_auc = safe_macro_auc(y_val, p_val)
        val_bce = float(nn.BCELoss()(torch.tensor(p_val), torch.tensor(y_val)).item())
        scheduler.step(val_auc)
        row = {
            "epoch": epoch, "train_loss": train_loss,
            "val_bce_unweighted": val_bce, "val_macro_roc_auc": val_auc,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - start,
        }
        history.append(row)
        print(f"{name} | epoch {epoch:02d} | train loss {train_loss:.4f} | val macro AUC {val_auc:.4f}")
        if val_auc > best_auc + 1e-4:
            best_auc, best_epoch, stale = val_auc, epoch, 0
            torch.save({
                "model_name": name, "model_state_dict": model.state_dict(),
                "best_epoch": epoch, "best_val_macro_auc": best_auc,
                "labels": LABELS, "seed": config["seed"],
                "image_size": config["image_size"],
            }, checkpoint)
        else:
            stale += 1
        if stale >= config["patience"]:
            print(f"Early stopping {name}; best epoch {best_epoch}")
            break

    pd.DataFrame(history).to_csv(Path(output_dir) / f"{name}_history.csv", index=False)
    del model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "model": name, "best_val_macro_auc": best_auc,
        "best_epoch": best_epoch, "checkpoint": str(checkpoint),
    }

def run_experiment(frame, targets, splits, loaders, config, device, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_idx, val_idx, test_idx = splits
    train_loader, val_loader, test_loader = loaders

    positives = targets[train_idx].sum(axis=0)
    negatives = len(train_idx) - positives
    weights = np.clip(negatives / np.maximum(positives, 1), 1.0, config["positive_weight_cap"])
    pd.DataFrame({
        "label": LABELS, "positive_train": positives.astype(int),
        "negative_train": negatives.astype(int), "pos_weight": weights,
    }).to_csv(output_dir / "training_class_weights.csv", index=False)
    pos_weight = torch.tensor(weights, dtype=torch.float32, device=device)

    summaries = []
    for name in config["models"]:
        summaries.append(fit_model(
            name, train_loader, val_loader, pos_weight, config, device, output_dir
        ))
    comparison = pd.DataFrame(summaries).sort_values(
        "best_val_macro_auc", ascending=False
    )
    comparison.to_csv(output_dir / "validation_model_comparison.csv", index=False)
    selected_name = str(comparison.iloc[0]["model"])
    checkpoint = torch.load(
        output_dir / f"{selected_name}_best.pt",
        map_location=device, weights_only=False
    )
    selected_model = build_model(selected_name, pretrained=False).to(device)
    selected_model.load_state_dict(checkpoint["model_state_dict"])
    selected_model.eval()

    y_val, p_val, _, _ = predict_loader(selected_model, val_loader, device)
    thresholds = choose_f1_thresholds(
        y_val, p_val, config["validation_min_positive_for_threshold"]
    )
    pd.DataFrame({"label": LABELS, "validation_threshold": thresholds}).to_csv(
        output_dir / "validation_thresholds.csv", index=False
    )

    y_test, p_test, image_ids, patient_ids = predict_loader(selected_model, test_loader, device)
    fixed = per_class_metrics(y_test, p_test, np.full(len(LABELS), 0.5), "fixed_0.5")
    tuned = per_class_metrics(y_test, p_test, thresholds, "validation_f1")
    pd.concat([fixed, tuned], ignore_index=True).to_csv(
        output_dir / "test_per_class_metrics.csv", index=False
    )
    ece, ece_by_label = calibration_ece(y_test, p_test)
    macro_ap_values = [
        average_precision_score(y_test[:, j], p_test[:, j])
        for j in range(y_test.shape[1]) if y_test[:, j].sum() > 0
    ]
    summary = {
        "selected_model": selected_name,
        "best_epoch": int(checkpoint["best_epoch"]),
        "test_macro_roc_auc": safe_macro_auc(y_test, p_test),
        "test_micro_roc_auc": float(roc_auc_score(y_test.ravel(), p_test.ravel())),
        "test_macro_average_precision": float(np.mean(macro_ap_values)),
        "test_micro_average_precision": float(average_precision_score(y_test.ravel(), p_test.ravel())),
        "test_macro_brier": float(np.mean((p_test-y_test)**2)),
        "test_macro_ece_15_bins": ece,
        "test_images": int(len(y_test)),
        "test_patients": int(len(set(patient_ids))),
        "seed": config["seed"],
        "warning": "Research evaluation only; not clinically validated.",
    }
    (output_dir / "test_summary.json").write_text(json.dumps(summary, indent=2))
    pred = pd.DataFrame({"image_id": image_ids, "patient_id": patient_ids})
    for j, label in enumerate(LABELS):
        pred[f"true_{label}"] = y_test[:, j].astype(int)
        pred[f"prob_{label}"] = p_test[:, j]
    pred.to_csv(output_dir / "test_predictions.csv", index=False)

    run_config = dict(config)
    run_config.update({
        "device": str(device), "selected_model": selected_name,
        "train_images": len(train_idx), "validation_images": len(val_idx),
        "test_images": len(test_idx), "patient_disjoint": True, "labels": LABELS,
    })
    (output_dir / "experiment_config.json").write_text(json.dumps(run_config, indent=2))
    return summary
