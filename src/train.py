"""Training script for baseline Ridge regression and PyTorch Neural Network."""

from __future__ import annotations

import copy
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import PROJECT_ROOT
from src.evaluate import AQI_CATEGORIES, compute_regression_metrics
from src.model import AQINeuralNet
from src.preprocessing import (
    CATEGORICAL_FEATURE_NAMES,
    NUMERIC_FEATURE_NAMES,
    POLLUTANT_TOKENS,
    PreprocessedSplits,
    run_preprocessing_pipeline,
    save_preprocessing_artifacts,
)

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_VERSION = "1.0.0"
RANDOM_SEED = 42


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_baseline_ridge(splits: PreprocessedSplits) -> dict[str, dict[str, float]]:
    """Train a Ridge regression baseline using numeric features + one-hot encoded categories."""
    ohe = OneHotEncoder(handle_unknown="ignore")
    X_cat_train_ohe = ohe.fit_transform(splits.X_cat_train)
    X_cat_val_ohe = ohe.transform(splits.X_cat_val)
    X_cat_test_ohe = ohe.transform(splits.X_cat_test)

    X_train = sparse.hstack([sparse.csr_matrix(splits.X_num_train), X_cat_train_ohe])
    X_val = sparse.hstack([sparse.csr_matrix(splits.X_num_val), X_cat_val_ohe])
    X_test = sparse.hstack([sparse.csr_matrix(splits.X_num_test), X_cat_test_ohe])

    baseline = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    baseline.fit(X_train, splits.y_train)

    val_preds = np.clip(baseline.predict(X_val), 0.0, 500.0)
    test_preds = np.clip(baseline.predict(X_test), 0.0, 500.0)

    return {
        "val": compute_regression_metrics(splits.y_val, val_preds),
        "test": compute_regression_metrics(splits.y_test, test_preds),
    }


def _evaluate_torch_model(
    model: AQINeuralNet,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    y_true: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched inference over numpy arrays and return (y_true, y_pred)."""
    model.eval()
    preds_list: list[np.ndarray] = []
    n_samples = len(y_true)
    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            xb_num = torch.from_numpy(x_num[start:end]).to(device)
            xb_cat = torch.from_numpy(x_cat[start:end]).to(device)
            preds_list.append(model(xb_num, xb_cat).cpu().numpy())
    y_pred = np.clip(np.concatenate(preds_list), 0.0, 500.0)
    return y_true, y_pred


def train_single_nn_experiment(
    splits: PreprocessedSplits,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[AQINeuralNet, dict[str, Any]]:
    """Train one PyTorch MLP configuration with early stopping on validation MAE."""
    set_seed(RANDOM_SEED)

    x_num_train_t = torch.from_numpy(splits.X_num_train).to(device)
    x_cat_train_t = torch.from_numpy(splits.X_cat_train).to(device)
    y_train_t = torch.from_numpy(splits.y_train).to(device)
    n_train = len(splits.y_train)

    batch_size = int(config["batch_size"])
    emb_dims = [8, 24]
    model = AQINeuralNet(
        num_features=splits.X_num_train.shape[1],
        cat_cardinalities=splits.cat_cardinalities,
        emb_dims=emb_dims,
        hidden_dims=config["hidden_dims"],
        dropout=float(config["dropout"]),
    ).to(device)

    criterion = nn.HuberLoss(delta=25.0)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val_mae = float("inf")
    best_val_metrics: dict[str, float] = {}
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs = int(config["epochs"])

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            preds = model(x_num_train_t[idx], x_cat_train_t[idx])
            loss = criterion(preds, y_train_t[idx])
            loss.backward()
            optimizer.step()

        y_val_true, y_val_pred = _evaluate_torch_model(
            model, splits.X_num_val, splits.X_cat_val, splits.y_val, device
        )
        val_metrics = compute_regression_metrics(y_val_true, y_val_pred)
        scheduler.step(val_metrics["mae"])

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_val_metrics = val_metrics
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    model.load_state_dict(best_state)
    record = {
        "name": config["name"],
        "hidden_dims": config["hidden_dims"],
        "emb_dims": emb_dims,
        "dropout": config["dropout"],
        "lr": config["lr"],
        "batch_size": batch_size,
        "epochs_configured": epochs,
        "best_epoch": best_epoch,
        "val_metrics": best_val_metrics,
    }
    return model, record


def run_training(models_dir: Path | None = None) -> dict[str, Any]:
    """Execute full training, model selection on validation, test evaluation, and artifact saving."""
    out_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("1. Running leak-free chronological preprocessing...")
    splits = run_preprocessing_pipeline()
    save_preprocessing_artifacts(splits, out_dir)

    print("2. Training Ridge baseline model...")
    baseline_metrics = train_baseline_ridge(splits)
    print(f"   Baseline Val:  {baseline_metrics['val']}")
    print(f"   Baseline Test: {baseline_metrics['test']}")

    experiments_cfg = [
        {
            "name": "exp_001_mlp_128_64",
            "hidden_dims": [128, 64],
            "dropout": 0.15,
            "lr": 3e-3,
            "batch_size": 2048,
            "epochs": 15,
        },
        {
            "name": "exp_002_mlp_256_128_64",
            "hidden_dims": [256, 128, 64],
            "dropout": 0.20,
            "lr": 2e-3,
            "batch_size": 2048,
            "epochs": 18,
        },
    ]

    best_model: AQINeuralNet | None = None
    best_record: dict[str, Any] | None = None
    experiment_records: list[dict[str, Any]] = []

    print("3. Training Neural Network experiments (selecting by Validation MAE)...", flush=True)
    for cfg in experiments_cfg:
        model, record = train_single_nn_experiment(splits, cfg, device)
        experiment_records.append(record)
        print(
            f"   {record['name']} (best epoch {record['best_epoch']}): "
            f"Val={record['val_metrics']}",
            flush=True,
        )
        if (
            best_record is None
            or record["val_metrics"]["mae"] < best_record["val_metrics"]["mae"]
        ):
            best_model = model
            best_record = record

    assert best_model is not None and best_record is not None

    # Evaluate selected best model once on the held-out test set
    y_test_true, y_test_pred = _evaluate_torch_model(
        best_model, splits.X_num_test, splits.X_cat_test, splits.y_test, device
    )
    nn_test_metrics = compute_regression_metrics(y_test_true, y_test_pred)
    print(f"4. Best Neural Network ({best_record['name']}) Test: {nn_test_metrics}", flush=True)

    # Save PyTorch weights
    model_path = out_dir / "best_model.pth"
    torch.save(best_model.state_dict(), model_path)

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "framework": "PyTorch",
        "architecture": "AQINeuralNet (Entity Embeddings + MLP)",
        "num_features": len(NUMERIC_FEATURE_NAMES),
        "numeric_features": NUMERIC_FEATURE_NAMES,
        "categorical_features": CATEGORICAL_FEATURE_NAMES,
        "pollutant_tokens": list(POLLUTANT_TOKENS),
        "cat_cardinalities": splits.cat_cardinalities,
        "emb_dims": best_record["emb_dims"],
        "hidden_dims": best_record["hidden_dims"],
        "dropout": best_record["dropout"],
        "states": sorted(splits.state_to_areas.keys()),
        "state_to_areas": splits.state_to_areas,
        "split_dates": splits.split_dates,
        "baseline_metrics": baseline_metrics,
        "nn_val_metrics": best_record["val_metrics"],
        "nn_test_metrics": nn_test_metrics,
        "selected_experiment": best_record["name"],
        "experiments": experiment_records,
        "aqi_standard": {
            "name": "India CPCB National Air Quality Index",
            "categories": [
                {"name": name, "min": lo, "max": hi, "color": color, "description": desc}
                for name, lo, hi, color, desc in AQI_CATEGORIES
            ],
        },
    }

    metadata_path = out_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"5. Saved model weights and metadata to {out_dir}")
    return metadata


if __name__ == "__main__":
    run_training()
