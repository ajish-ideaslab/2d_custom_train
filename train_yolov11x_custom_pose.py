#!/usr/bin/env python3

import logging
from pathlib import Path

import optuna
import torch
import yaml
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

ROOT = Path(__file__).resolve().parent
DATA_CONFIG = ROOT / "data" / "dataset.yaml"
PRETRAINED_WEIGHTS = ROOT / "model" / "YoloV11X_pose.pt"
PROJECT_DIR = ROOT / "runs" / "pose"
RUN_NAME = "yolov11x_pose29_custom_1125"

USE_OPTUNA = False

# Keep the hyperparameter block compact so it is easy to tweak in-place.
TRAINING_PARAMS = {
    "data": str(DATA_CONFIG),
    "epochs": 500,
    "imgsz": 640,
    "batch": 48,
    "device": 0,
    "project": str(PROJECT_DIR),
    "name": RUN_NAME,
    "exist_ok": True,
    "patience": 15,
    "cos_lr": True,
    "optimizer": "auto",
    "pretrained": True,
    "val": True,
    "close_mosaic": 10,
    "single_cls": True,
    "verbose": True,
    "seed": 42,
    "deterministic": True,
    "lr0": 8e-3,
    "lrf": 1e-2,
    "momentum": 0.937,
    "weight_decay": 5e-4,
    "warmup_epochs": 3,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "pose": 12.0,
    "kobj": 2.0,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 25.0,
    "translate": 0.1,
    "scale": 0.6,
    "shear": 0.2,
    "perspective": 0.0005,
    "flipud": 0.0,
    "fliplr": 0.5,
    "copy_paste": 0.0,
    "workers": 32,
    "amp": True,
}


def load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing yaml: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def check_dataset_structure(dataset_cfg: dict) -> None:
    dataset_root = Path(dataset_cfg["path"])
    splits = {split: dataset_cfg.get(split, "") for split in ("train", "val")}
    for split, rel_path in splits.items():
        if not rel_path:
            raise ValueError(f"Dataset split '{split}' is empty in dataset.yaml")
        img_dir = dataset_root / rel_path
        label_dir = dataset_root / "labels" / split
        if not img_dir.exists():
            raise FileNotFoundError(f"{split} images not found: {img_dir}")
        if not label_dir.exists():
            raise FileNotFoundError(f"{split} labels not found: {label_dir}")
        image_count = sum(1 for _ in img_dir.glob("*.jpg")) + sum(1 for _ in img_dir.glob("*.png"))
        label_count = sum(1 for _ in label_dir.glob("*.txt"))
        if min(image_count, label_count) == 0:
            raise RuntimeError(f"{split} split is empty (images={image_count}, labels={label_count})")
        logging.info("Split %s ready with %d images and %d labels", split, image_count, label_count)

    kpt_shape = dataset_cfg.get("kpt_shape")
    if not kpt_shape or len(kpt_shape) != 2:
        raise ValueError("kpt_shape must be [num_keypoints, dims] in dataset.yaml")
    logging.info("Dataset exposes %d custom keypoints with %d dims", kpt_shape[0], kpt_shape[1])


def objective(trial):
    dataset_cfg = load_yaml(DATA_CONFIG)
    dataset_path = Path(dataset_cfg["path"]).resolve()
    
    if str(dataset_path).startswith("/nas/") or str(dataset_path).startswith("/data/"):
        raise ValueError(f"Dataset path points to NAS/external storage: {dataset_path}. Use local path: data/full_dataset")
    
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
    
    weights_path = PRETRAINED_WEIGHTS if PRETRAINED_WEIGHTS.exists() else Path("yolo11x-pose.pt")
    if not weights_path.exists():
        raise FileNotFoundError("Pretrained YOLOv11x pose weights not found.")

    model = YOLO(str(weights_path))
    check_dataset_structure(dataset_cfg)

    params = TRAINING_PARAMS.copy()
    params["lr0"] = trial.suggest_float("lr0", 1e-4, 1e-2, log=True)
    params["pose"] = trial.suggest_float("pose", 8.0, 16.0)
    params["kobj"] = trial.suggest_float("kobj", 1.0, 4.0)
    params["box"] = trial.suggest_float("box", 5.0, 10.0)
    params["mosaic"] = trial.suggest_float("mosaic", 0.1, 0.8)
    params["degrees"] = trial.suggest_float("degrees", 5.0, 30.0)
    params["epochs"] = 10
    params["patience"] = 3
    params["name"] = f"{RUN_NAME}_trial_{trial.number}"

    results = model.train(**params)
    metrics = model.val(data=str(DATA_CONFIG))
    return metrics.pose.map


def train():
    dataset_cfg = load_yaml(DATA_CONFIG)
    dataset_path = Path(dataset_cfg["path"]).resolve()
    
    if str(dataset_path).startswith("/nas/") or str(dataset_path).startswith("/data/"):
        raise ValueError(f"Dataset path points to NAS/external storage: {dataset_path}. Use local path: data/full_dataset")
    
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
    
    logging.info("Using local dataset path: %s", dataset_path)
    
    if USE_OPTUNA:
        storage_url = f"sqlite:///{ROOT}/optuna_study.db"
        study = optuna.create_study(
            study_name="yolov11x_pose29_golf",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            storage=storage_url,
            load_if_exists=True,
        )
        
        logging.info("Starting Optuna hyperparameter optimization (20 trials)")
        study.optimize(objective, n_trials=20, show_progress_bar=True)
        
        logging.info("Best trial:")
        logging.info("  Value (mAP50-95): %.4f", study.best_value)
        logging.info("  Params:")
        for key, value in study.best_params.items():
            logging.info("    %s: %.4f", key, value)
    else:
        weights_path = PRETRAINED_WEIGHTS if PRETRAINED_WEIGHTS.exists() else Path("yolo11x-pose.pt")
        if not weights_path.exists():
            raise FileNotFoundError("Pretrained YOLOv11x pose weights not found.")

        logging.info("Loading YOLOv11x pose weights from %s", weights_path)
        model = YOLO(str(weights_path))

        logging.info("Starting full fine-tuning on %s", DATA_CONFIG)
        check_dataset_structure(dataset_cfg)

        results = model.train(**TRAINING_PARAMS)
        logging.info("Training finished. Best weights: %s", results.save_dir / "weights" / "best.pt")

        metrics = model.val(data=str(DATA_CONFIG))
        logging.info("Validation mAP50 %.4f  |  mAP50-95 %.4f", metrics.pose.map50, metrics.pose.map)


if __name__ == "__main__":
    train()

