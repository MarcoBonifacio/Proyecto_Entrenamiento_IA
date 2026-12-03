"""
training/train.py — Script principal de entrenamiento para EcoClasifica.

Ajuste fino (fine-tuning) en 2 etapas de ResNet-50 optimizado para CPU sobre
el dataset local TrashNet (2,527 imágenes en 6 categorías de residuos), con
Data Augmentation realista para cámara/video y pesos balanceados por clase.

Uso:
    python training/train.py
    python training/train.py --finetune_epochs 4 --head_epochs 60 --batch_size 16
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Asegurar que la raíz del proyecto esté en sys.path (ejecución standalone)
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ecoclasifica.train")

DEFAULT_IMAGE_SIZE: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
GRAD_CLIP_NORM: float = 1.0
VALID_IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")

_SCRIPT_DIR = Path(__file__).resolve().parent
_CONFIG_PATH = _SCRIPT_DIR / "config.json"
_PROJECT_ROOT = _SCRIPT_DIR.parent


def load_config(path: Path = _CONFIG_PATH) -> dict[str, Any]:
    """Carga la configuración desde el archivo JSON."""
    logger.info("Cargando configuración desde %s", path)
    with open(path, encoding="utf-8") as fh:
        config: dict[str, Any] = json.load(fh)
    return config


def parse_args() -> argparse.Namespace:
    """Analiza argumentos opcionales de la línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Entrenamiento de EcoClasifica (ResNet-50 fine-tuning en 2 etapas)",
    )
    parser.add_argument("--init_from", type=str, default=None, help="Ruta o modelo base inicial.")
    parser.add_argument("--dataset_dir", type=str, default=None, help="Directorio del dataset por clases.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directorio de salida del modelo.")
    parser.add_argument("--head_epochs", type=int, default=None, help="Épocas de etapa 1 (cabeza).")
    parser.add_argument("--finetune_epochs", type=int, default=None, help="Épocas de etapa 2 (stage4 + cabeza).")
    parser.add_argument("--batch_size", type=int, default=None, help="Tamaño de lote.")
    parser.add_argument("--head_lr", type=float, default=None, help="Learning rate etapa 1.")
    parser.add_argument("--stage4_lr", type=float, default=None, help="Learning rate stages.3 en etapa 2.")
    parser.add_argument("--classifier_lr", type=float, default=None, help="Learning rate classifier en etapa 2.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Fija semillas para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collect_image_samples(
    dataset_dir: Path,
    label2id: dict[str, int],
) -> tuple[list[Path], list[int]]:
    """Recorre las subcarpetas de clases y retorna rutas y etiquetas numéricas."""
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"No existe el directorio del dataset: {dataset_dir}. "
            "Descarga o prepara primero las imágenes en 6 subcarpetas."
        )

    paths: list[Path] = []
    labels: list[int] = []
    for class_name, class_id in label2id.items():
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Falta la subcarpeta de clase esperada: {class_dir}")
        class_files = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in VALID_IMAGE_EXTS
        )
        for img_path in class_files:
            paths.append(img_path)
            labels.append(class_id)

    return paths, labels


def stratified_split(
    paths: list[Path],
    labels: list[int],
    train_ratio: float,
    eval_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, tuple[list[Path], list[int]]]:
    """Divide rutas y etiquetas manteniendo exactamente las proporciones de cada clase."""
    assert abs(train_ratio + eval_ratio + test_ratio - 1.0) < 1e-6, "Los splits deben sumar 1.0"

    paths_arr = np.array(paths, dtype=object)
    labels_arr = np.array(labels, dtype=np.int64)

    rem_ratio = eval_ratio + test_ratio
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=rem_ratio, random_state=seed)
    train_idx, rem_idx = next(sss1.split(paths_arr, labels_arr))

    rel_test = test_ratio / rem_ratio
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
    eval_rel_idx, test_rel_idx = next(sss2.split(paths_arr[rem_idx], labels_arr[rem_idx]))

    eval_idx = rem_idx[eval_rel_idx]
    test_idx = rem_idx[test_rel_idx]

    return {
        "train": (paths_arr[train_idx].tolist(), labels_arr[train_idx].tolist()),
        "eval": (paths_arr[eval_idx].tolist(), labels_arr[eval_idx].tolist()),
        "test": (paths_arr[test_idx].tolist(), labels_arr[test_idx].tolist()),
    }


class WasteImageDataset(Dataset):
    """Dataset PyTorch sobre rutas de imágenes con transformación dinámica."""

    def __init__(self, paths: list[Path], labels: list[int], transform: Any) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as raw:
            img = raw.convert("RGB")
            tensor = self.transform(img)
        return tensor, self.labels[idx]


def build_transforms(
    image_processor: AutoImageProcessor,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> tuple[Any, Any]:
    """Construye transformaciones de Data Augmentation (train) y preprocesamiento exacto (eval/test)."""
    mean = tuple(getattr(image_processor, "image_mean", IMAGENET_MEAN))
    std = tuple(getattr(image_processor, "image_std", IMAGENET_STD))

    train_transform = T.Compose(
        [
            T.RandomResizedCrop(image_size, scale=(0.72, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )

    def eval_transform(img: Image.Image) -> torch.Tensor:
        return image_processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)

    return train_transform, eval_transform


@torch.no_grad()
def evaluate_model(
    model: AutoModelForImageClassification,
    loader: DataLoader,
    device: torch.device,
    label_names: list[str],
) -> dict[str, Any]:
    """Evalúa un modelo y devuelve accuracy, F1 macro, confianza media y reporte por clase."""
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    all_top_confs: list[float] = []

    for pixel_values, labels in loader:
        pixel_values = pixel_values.to(device)
        logits = model(pixel_values=pixel_values).logits
        probs = torch.softmax(logits, dim=-1)
        top_confs, preds = probs.max(dim=-1)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())
        all_top_confs.extend(top_confs.cpu().tolist())

    acc = float(accuracy_score(all_labels, all_preds))
    f1_macro = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    mean_conf = float(np.mean(all_top_confs)) if all_top_confs else 0.0
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(label_names)))).tolist()
    report = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(label_names))),
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_macro, 4),
        "mean_top1_confidence": round(mean_conf, 4),
        "confusion_matrix": cm,
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in label_names
        },
    }


@torch.no_grad()
def extract_cached_features(
    model: AutoModelForImageClassification,
    paths: list[Path],
    labels: list[int],
    transform: Any,
    batch_size: int,
    device: torch.device,
    passes: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extrae representaciones pooler_output (2048-d) manteniendo congelado el backbone."""
    model.eval()
    ds = WasteImageDataset(paths, labels, transform)
    feat_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []

    for _ in range(passes):
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        for pixel_values, y in loader:
            feats = model.resnet(pixel_values.to(device)).pooler_output.cpu()
            feat_chunks.append(feats)
            label_chunks.append(y)

    return torch.cat(feat_chunks, dim=0), torch.cat(label_chunks, dim=0)


def run_stage1_head_training(
    model: AutoModelForImageClassification,
    train_paths: list[Path],
    train_labels: list[int],
    eval_paths: list[Path],
    eval_labels: list[int],
    train_transform: Any,
    eval_transform: Any,
    class_weights: torch.Tensor,
    epochs: int,
    batch_size: int,
    head_lr: float,
    weight_decay: float,
    label_smoothing: float,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], float]:
    """Etapa 1: calibra únicamente el clasificador sobre features cacheadas (1 limpia + 1 aumentada)."""
    logger.info("-" * 70)
    logger.info("Etapa 1: Extrayendo features 2048-d (1 pasada limpia + 1 aumentada)…")
    t0 = time.time()
    x_clean, y_clean = extract_cached_features(
        model, train_paths, train_labels, eval_transform, batch_size, device, passes=1
    )
    x_aug, y_aug = extract_cached_features(
        model, train_paths, train_labels, train_transform, batch_size, device, passes=1
    )
    x_train = torch.cat([x_clean, x_aug], dim=0)
    y_train = torch.cat([y_clean, y_aug], dim=0)
    x_val, y_val = extract_cached_features(
        model, eval_paths, eval_labels, eval_transform, batch_size, device, passes=1
    )
    logger.info("Features extraídas en %.1fs (%d train, %d eval).", time.time() - t0, len(x_train), len(x_val))

    for p in model.resnet.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=head_lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    feat_ds = torch.utils.data.TensorDataset(x_train, y_train)
    feat_loader = DataLoader(feat_ds, batch_size=32, shuffle=True)

    best_f1 = -1.0
    best_cls_state = copy.deepcopy(model.classifier.state_dict())

    for epoch in range(1, epochs + 1):
        model.classifier.train()
        total_loss = 0.0
        for bx, by in feat_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model.classifier(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
        scheduler.step()

        model.classifier.eval()
        with torch.no_grad():
            val_logits = model.classifier(x_val.to(device))
            val_preds = val_logits.argmax(dim=-1).cpu().numpy()
            val_acc = float(accuracy_score(y_val.numpy(), val_preds))
            val_f1 = float(f1_score(y_val.numpy(), val_preds, average="macro", zero_division=0))

        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_cls_state = copy.deepcopy(model.classifier.state_dict())

        if epoch == 1 or epoch % 15 == 0 or epoch == epochs:
            logger.info(
                "  [Etapa 1 · Época %02d/%02d] loss=%.4f | val_acc=%.4f | val_f1=%.4f (mejor=%.4f)",
                epoch,
                epochs,
                total_loss / len(x_train),
                val_acc,
                val_f1,
                best_f1,
            )

    model.classifier.load_state_dict(best_cls_state)
    return best_cls_state, best_f1


def set_partial_train_mode(model: AutoModelForImageClassification) -> None:
    """Mantiene embedder, stages 0..2 y todas las capas BatchNorm2d en eval(), entrenando solo convs de stage4 + classifier."""
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    stage4 = model.resnet.encoder.stages[3]
    stage4.train()
    for param in stage4.parameters():
        param.requires_grad = True

    model.classifier.train()
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Evita corromper running_mean/running_var preentrenados de ImageNet con batch_size=16
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def run_stage2_finetuning(
    model: AutoModelForImageClassification,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    label_names: list[str],
    class_weights: torch.Tensor,
    epochs: int,
    stage4_lr: float,
    classifier_lr: float,
    weight_decay: float,
    label_smoothing: float,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], float]:
    """Etapa 2: fine-tuning profundo de stages.3 + classifier con Data Augmentation en vivo."""
    logger.info("-" * 70)
    logger.info(
        "Etapa 2: Fine-tuning de stages.3 (lr=%s) + classifier (lr=%s) durante %d épocas…",
        stage4_lr,
        classifier_lr,
        epochs,
    )

    set_partial_train_mode(model)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.resnet.encoder.stages[3].parameters()), "lr": stage4_lr},
            {"params": list(model.classifier.parameters()), "lr": classifier_lr},
        ],
        weight_decay=weight_decay,
    )
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    init_eval = evaluate_model(model, eval_loader, device, label_names)
    best_val_f1 = init_eval["f1_macro"]
    best_state = copy.deepcopy(model.state_dict())
    logger.info("  Inicio Etapa 2 (post-Etapa 1) -> val_acc=%.4f | val_f1=%.4f", init_eval["accuracy"], best_val_f1)

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        set_partial_train_mode(model)
        running_loss = 0.0
        seen = 0

        for step, (pixel_values, labels) in enumerate(train_loader, start=1):
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(pixel_values=pixel_values).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                GRAD_CLIP_NORM,
            )
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)
            if step % 30 == 0 or step == len(train_loader):
                logger.info(
                    "  [Etapa 2 · Época %d/%d · Step %d/%d] avg_loss=%.4f",
                    epoch,
                    epochs,
                    step,
                    len(train_loader),
                    running_loss / seen,
                )

        metrics = evaluate_model(model, eval_loader, device, label_names)
        elapsed = time.time() - t_ep
        logger.info(
            "  Fin Época %d/%d (%.1fs) -> loss=%.4f | val_acc=%.4f | val_f1=%.4f | conf=%.4f",
            epoch,
            epochs,
            elapsed,
            running_loss / max(1, seen),
            metrics["accuracy"],
            metrics["f1_macro"],
            metrics["mean_top1_confidence"],
        )

        if metrics["f1_macro"] > best_val_f1:
            best_val_f1 = metrics["f1_macro"]
            best_state = copy.deepcopy(model.state_dict())
            logger.info("  -> Nuevo mejor checkpoint guardado en memoria (val_f1=%.4f).", best_val_f1)

    model.load_state_dict(best_state)
    return best_state, best_val_f1


def main() -> None:
    """Punto de entrada principal del entrenamiento."""
    args = parse_args()
    config = load_config()
    set_seed(int(config.get("seed", 42)))
    torch.set_num_threads(os.cpu_count() or 8)

    label_names: list[str] = config["label_names"]
    label_names_es: list[str] = config["label_names_es"]
    id2label = {i: name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in enumerate(label_names)}

    output_dir_path = (_PROJECT_ROOT / (args.output_dir or config["output_dir"])).resolve()
    default_init = str(output_dir_path) if output_dir_path.exists() else config["model_name"]
    init_from = args.init_from or default_init
    dataset_dir = (_PROJECT_ROOT / (args.dataset_dir or config.get("dataset_dir", "./data/combined_real"))).resolve()

    head_epochs = args.head_epochs or int(config.get("head_epochs", 60))
    finetune_epochs = args.finetune_epochs or int(config.get("finetune_epochs", 3))
    batch_size = args.batch_size or int(config.get("batch_size", 16))
    head_lr = args.head_lr or float(config.get("head_lr", 3e-3))
    stage4_lr = args.stage4_lr or float(config.get("stage4_lr", 5e-5))
    classifier_lr = args.classifier_lr or float(config.get("classifier_lr", 2e-4))
    weight_decay = float(config.get("weight_decay", 0.01))
    label_smoothing = float(config.get("label_smoothing", 0.05))
    image_size = int(config.get("image_size", DEFAULT_IMAGE_SIZE))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 70)
    logger.info("  EcoClasifica — Entrenamiento completo en 2 etapas (%s)", device)
    logger.info("=" * 70)
    logger.info("  Modelo inicial   : %s", init_from)
    logger.info("  Dataset local    : %s", dataset_dir)
    logger.info("  Salida modelo    : %s", output_dir_path)
    logger.info("  Etapa 1 / Etapa 2: %d épocas cabeza | %d épocas stage4+cabeza", head_epochs, finetune_epochs)
    logger.info("  Hilos CPU PyTorch: %d", torch.get_num_threads())

    paths, labels = collect_image_samples(dataset_dir, label2id)
    splits = stratified_split(
        paths,
        labels,
        float(config["train_split_ratio"]),
        float(config["eval_split_ratio"]),
        float(config["test_split_ratio"]),
        int(config.get("seed", 42)),
    )
    train_paths, train_labels = splits["train"]
    eval_paths, eval_labels = splits["eval"]
    test_paths, test_labels = splits["test"]
    logger.info("  Split estratificado -> train=%d | eval=%d | test=%d", len(train_paths), len(eval_paths), len(test_paths))

    # Evaluar primero el modelo existente en output_dir_path como baseline justo
    baseline_source = str(output_dir_path) if output_dir_path.exists() else init_from
    baseline_processor = AutoImageProcessor.from_pretrained(baseline_source)
    _, base_eval_transform = build_transforms(baseline_processor, image_size=image_size)
    base_eval_loader = DataLoader(
        WasteImageDataset(eval_paths, eval_labels, base_eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    base_test_loader = DataLoader(
        WasteImageDataset(test_paths, test_labels, base_eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    baseline_model = AutoModelForImageClassification.from_pretrained(
        baseline_source,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(device)

    logger.info("-" * 70)
    logger.info("Evaluando modelo BASELINE desde '%s'…", baseline_source)
    baseline_eval = evaluate_model(baseline_model, base_eval_loader, device, label_names)
    baseline_test = evaluate_model(baseline_model, base_test_loader, device, label_names)
    del baseline_model
    logger.info(
        "  BASELINE eval: acc=%.4f | f1_macro=%.4f | conf=%.4f",
        baseline_eval["accuracy"],
        baseline_eval["f1_macro"],
        baseline_eval["mean_top1_confidence"],
    )
    logger.info(
        "  BASELINE test: acc=%.4f | f1_macro=%.4f | conf=%.4f",
        baseline_test["accuracy"],
        baseline_test["f1_macro"],
        baseline_test["mean_top1_confidence"],
    )

    image_processor = AutoImageProcessor.from_pretrained(init_from)
    model = AutoModelForImageClassification.from_pretrained(
        init_from,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(device)

    train_transform, eval_transform = build_transforms(image_processor, image_size=image_size)
    train_loader = DataLoader(WasteImageDataset(train_paths, train_labels, train_transform), batch_size=batch_size, shuffle=True, num_workers=0)
    eval_loader = DataLoader(WasteImageDataset(eval_paths, eval_labels, eval_transform), batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(WasteImageDataset(test_paths, test_labels, eval_transform), batch_size=batch_size, shuffle=False, num_workers=0)

    weights_arr = compute_class_weight(class_weight="balanced", classes=np.arange(len(label_names)), y=np.array(train_labels))
    class_weights = torch.tensor(weights_arr, dtype=torch.float32)
    logger.info("  Pesos balanceados por clase: %s", dict(zip(label_names, [round(float(w), 3) for w in weights_arr])))

    t_start = time.time()
    run_stage1_head_training(
        model=model,
        train_paths=train_paths,
        train_labels=train_labels,
        eval_paths=eval_paths,
        eval_labels=eval_labels,
        train_transform=train_transform,
        eval_transform=eval_transform,
        class_weights=class_weights,
        epochs=head_epochs,
        batch_size=batch_size,
        head_lr=head_lr,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        device=device,
    )

    best_state, best_val_f1 = run_stage2_finetuning(
        model=model,
        train_loader=train_loader,
        eval_loader=eval_loader,
        label_names=label_names,
        class_weights=class_weights,
        epochs=finetune_epochs,
        stage4_lr=stage4_lr,
        classifier_lr=classifier_lr,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        device=device,
    )
    total_runtime = round(time.time() - t_start, 2)

    final_eval = evaluate_model(model, eval_loader, device, label_names)
    final_test = evaluate_model(model, test_loader, device, label_names)

    logger.info("=" * 70)
    logger.info("  COMPARATIVO ANTES vs. DESPUÉS (Split TEST real = %d muestras)", len(test_paths))
    logger.info("=" * 70)
    logger.info(
        "  Baseline -> Accuracy=%.4f | F1_macro=%.4f | Conf_media=%.4f",
        baseline_test["accuracy"],
        baseline_test["f1_macro"],
        baseline_test["mean_top1_confidence"],
    )
    logger.info(
        "  Nuevo    -> Accuracy=%.4f | F1_macro=%.4f | Conf_media=%.4f",
        final_test["accuracy"],
        final_test["f1_macro"],
        final_test["mean_top1_confidence"],
    )
    logger.info("  F1 por clase (Test): %s", {k: v["f1"] for k, v in final_test["per_class"].items()})
    logger.info("  Matriz de confusión (Test): %s", final_test["confusion_matrix"])
    logger.info("  Tiempo total entrenamiento: %.2f s", total_runtime)

    if final_eval["f1_macro"] > baseline_eval["f1_macro"]:
        output_dir_path.mkdir(parents=True, exist_ok=True)
        model.load_state_dict(best_state)
        model.save_pretrained(output_dir_path, safe_serialization=True)
        image_processor.save_pretrained(output_dir_path)

        label_mapping = {
            "id2label": id2label,
            "label2id": label2id,
            "label_names": label_names,
            "label_names_es": label_names_es,
        }
        with open(output_dir_path / "label_mapping.json", "w", encoding="utf-8") as fh:
            json.dump(label_mapping, fh, ensure_ascii=False, indent=2)

        report_payload = {
            "init_from": init_from,
            "dataset_dir": str(dataset_dir),
            "total_samples": len(paths),
            "splits": {"train": len(train_paths), "eval": len(eval_paths), "test": len(test_paths)},
            "hyperparameters": {
                "head_epochs": head_epochs,
                "finetune_epochs": finetune_epochs,
                "batch_size": batch_size,
                "head_lr": head_lr,
                "stage4_lr": stage4_lr,
                "classifier_lr": classifier_lr,
                "weight_decay": weight_decay,
                "label_smoothing": label_smoothing,
            },
            "runtime_seconds": total_runtime,
            "baseline_eval": baseline_eval,
            "baseline_test": baseline_test,
            "final_eval": final_eval,
            "final_test": final_test,
            "best_val_f1_macro": best_val_f1,
        }
        with open(output_dir_path / "training_metrics.json", "w", encoding="utf-8") as fh:
            json.dump(report_payload, fh, ensure_ascii=False, indent=2)

        logger.info("EXITO: Nuevo modelo mejorado guardado en '%s'.", output_dir_path)
    else:
        logger.warning(
            "El modelo entrenado (eval F1=%.4f) no superó al baseline (eval F1=%.4f). Se conserva el anterior.",
            final_eval["f1_macro"],
            baseline_eval["f1_macro"],
        )


if __name__ == "__main__":
    main()
