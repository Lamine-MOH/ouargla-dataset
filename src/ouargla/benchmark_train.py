"""Optional GPU training for benchmark manifests.

Torch and torchvision are optional dependencies. Import this module without
them; `run_training` raises a clear error if they are missing.

The training code is a baseline harness, not a final model. It supports the
image-only, metadata-only, and fusion tracks, multi-label scans, and
single-label patients.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from ouargla.benchmark import TARGET_LABELS, TASKS, TRACKS
from ouargla.metrics import (
    bootstrap_ci,
    multilabel_metrics,
    singlelabel_metrics,
)

SUPPORTED_MODELS = ("resnet18", "efficientnet_b0")
METADATA_DIM = 18


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _number(value) -> float:
    try:
        return float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return 0.0


def metadata_vector(row: dict) -> list[float]:
    """Fixed metadata vector: age, SSI, focus, axial, sex, setting, eye."""
    age = _number(row.get("age", ""))
    ssi = _number(row.get("ssi", ""))
    focus = _number(row.get("focus", ""))
    axial = str(row.get("axial", "")).strip().lower()
    sex = str(row.get("sex", "")).strip().upper()
    setting = str(row.get("setting", "")).strip().lower()
    eye = str(row.get("eye", "")).strip().upper()
    return [
        age / 100.0,
        1.0 if str(row.get("age", "")).strip() == "" else 0.0,
        ssi / 10.0,
        1.0 if str(row.get("ssi", "")).strip() == "" else 0.0,
        focus / 10.0,
        1.0 if str(row.get("focus", "")).strip() == "" else 0.0,
        1.0 if "gullstrand" in axial else 0.0,
        1.0 if not axial else 0.0,
        1.0 if sex == "M" else 0.0,
        1.0 if sex == "F" else 0.0,
        1.0 if sex not in {"M", "F"} else 0.0,
        1.0 if "radial" in setting else 0.0,
        1.0 if "line" in setting else 0.0,
        1.0 if "map" in setting else 0.0,
        1.0 if setting and not any(
            key in setting for key in ("radial", "line", "map")
        ) else 0.0,
        1.0 if eye == "OD" else 0.0,
        1.0 if eye == "OS" else 0.0,
        1.0 if eye not in {"OD", "OS"} else 0.0,
    ]


def _labels(rows: list[dict], task: str) -> list[str]:
    if task == "scan_multilabel":
        return list(TARGET_LABELS)
    return sorted(
        {row.get("primary_label", "") for row in rows if row.get("primary_label")}
    )


def _label_value(row: dict, task: str, labels: list[str]):
    if task == "scan_multilabel":
        return [float(row.get(label, "0")) for label in labels]
    return labels.index(row.get("primary_label", ""))


def _split(rows: list[dict], split: str) -> list[dict]:
    return [row for row in rows if row.get("split") == split]


def run_training(
    manifest_path: Path,
    release_dir: Path,
    output_dir: Path,
    task: str,
    track: str,
    model_name: str = "resnet18",
    seed: int = 42,
    epochs: int = 20,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    image_size: int = 224,
    workers: int = 4,
    pretrained: bool = False,
    max_crops: int = 6,
    patience: int = 5,
    device_name: str = "auto",
    n_boot: int = 200,
) -> dict:
    """Train one model, evaluate on val and test, and write results."""
    try:
        import torch
        import torch.nn as nn
        from PIL import Image
        from torch.utils.data import DataLoader, Dataset
        from torchvision import models, transforms
    except ImportError as exc:
        raise RuntimeError(
            "benchmark training requires torch and torchvision; "
            "install with `uv sync --extra benchmark`"
        ) from exc

    if task not in TASKS:
        raise ValueError(f"unknown task: {task}")
    if track not in TRACKS:
        raise ValueError(f"unknown track: {track}")
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"unknown model: {model_name}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    if not release_dir.is_dir():
        raise FileNotFoundError(f"release not found: {release_dir}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rows = _read_csv(manifest_path)
    if not rows:
        raise ValueError("manifest is empty")
    labels = _labels(rows, task)
    if not labels:
        raise ValueError("no labels found in manifest")
    train_rows = _split(rows, "train")
    val_rows = _split(rows, "val")
    test_rows = _split(rows, "test")
    if not train_rows or not val_rows or not test_rows:
        raise ValueError("manifest needs train, val, and test rows")

    release = json.loads((release_dir / "release.json").read_text(encoding="utf-8"))
    version = release.get("version", "unknown")

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    class ManifestDataset(Dataset):
        def __init__(self, records, transform):
            self.records = records
            self.transform = transform

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            row = self.records[index]
            images = torch.zeros(max_crops, 3, image_size, image_size)
            mask = torch.zeros(max_crops)
            files = [name for name in row.get("image_files", "").split(";") if name]
            if track != "metadata_only":
                for position, name in enumerate(files[:max_crops]):
                    image = Image.open(release_dir / name).convert("RGB")
                    images[position] = self.transform(image)
                    mask[position] = 1.0
            metadata = torch.tensor(
                metadata_vector(row), dtype=torch.float32
            )
            target = _label_value(row, task, labels)
            if task == "scan_multilabel":
                target = torch.tensor(target, dtype=torch.float32)
            else:
                target = torch.tensor(target, dtype=torch.long)
            return {
                "images": images,
                "mask": mask,
                "metadata": metadata,
                "target": target,
                "patient_id": row["patient_id"],
                "image_id": row["image_id"],
            }

    def _weights(name: str):
        if not pretrained:
            return None
        try:
            if name == "resnet18":
                return models.ResNet18_Weights.DEFAULT
            return models.EfficientNet_B0_Weights.DEFAULT
        except Exception:  # noqa: BLE001
            return None

    class ImageEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            if model_name == "resnet18":
                net = models.resnet18(weights=_weights("resnet18"))
                self.features = nn.Sequential(*list(net.children())[:-1])
                self.dim = 512
                self.pool = None
            else:
                net = models.efficientnet_b0(weights=_weights("efficientnet_b0"))
                self.features = net.features
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.dim = 1280

        def forward(self, images, mask):
            batch, crops = images.shape[:2]
            if crops == 0:
                return torch.zeros(batch, self.dim, device=images.device)
            flat = images.reshape(batch * crops, *images.shape[2:])
            features = self.features(flat)
            if self.pool is not None:
                features = self.pool(features)
            features = torch.flatten(features, 1).reshape(batch, crops, -1)
            weights = mask.unsqueeze(-1)
            return (features * weights).sum(1) / weights.sum(1).clamp(min=1.0)

    class MetadataEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(METADATA_DIM, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 64),
                nn.ReLU(),
            )
            self.dim = 64

        def forward(self, metadata):
            return self.net(metadata)

    class BenchmarkModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.image = ImageEncoder() if track != "metadata_only" else None
            self.meta = (
                MetadataEncoder()
                if track in {"metadata_only", "fusion"}
                else None
            )
            size = 0
            if self.image is not None:
                size += self.image.dim
            if self.meta is not None:
                size += self.meta.dim
            outputs = len(labels)
            self.head = nn.Linear(size, outputs)

        def forward(self, images, mask, metadata):
            pieces = []
            if self.image is not None:
                pieces.append(self.image(images, mask))
            if self.meta is not None:
                pieces.append(self.meta(metadata))
            return self.head(torch.cat(pieces, dim=1))

    device = torch.device(
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else "cpu"
        if device_name == "auto"
        else device_name
    )
    model = BenchmarkModel().to(device)
    criterion = (
        nn.BCEWithLogitsLoss()
        if task == "scan_multilabel"
        else nn.CrossEntropyLoss()
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )

    train_loader = DataLoader(
        ManifestDataset(train_rows, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        ManifestDataset(val_rows, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        ManifestDataset(test_rows, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )

    def evaluate(loader):
        model.eval()
        total_loss = 0.0
        all_targets = []
        all_scores = []
        all_patients = []
        all_images = []
        with torch.no_grad():
            for batch in loader:
                images = batch["images"].to(device)
                mask = batch["mask"].to(device)
                metadata = batch["metadata"].to(device)
                target = batch["target"].to(device)
                logits = model(images, mask, metadata)
                loss = criterion(logits, target)
                total_loss += float(loss.item()) * len(target)
                if task == "scan_multilabel":
                    scores = torch.sigmoid(logits)
                else:
                    scores = torch.softmax(logits, dim=1)
                all_targets.append(target.cpu().numpy())
                all_scores.append(scores.cpu().numpy())
                all_patients.extend(batch["patient_id"])
                all_images.extend(batch["image_id"])
        targets = np.concatenate(all_targets)
        scores = np.concatenate(all_scores)
        return {
            "loss": total_loss / len(loader.dataset),
            "targets": targets,
            "scores": scores,
            "patients": all_patients,
            "images": all_images,
        }

    def metrics_for(result):
        if task == "scan_multilabel":
            return multilabel_metrics(
                result["targets"], result["scores"], labels
            )
        predicted = result["scores"].argmax(axis=1)
        return singlelabel_metrics(
            result["targets"], predicted, labels, y_score=result["scores"]
        )

    history = []
    best_score = -float("inf")
    best_state = None
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            images = batch["images"].to(device)
            mask = batch["mask"].to(device)
            metadata = batch["metadata"].to(device)
            target = batch["target"].to(device)
            optimizer.zero_grad()
            logits = model(images, mask, metadata)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(target)
        val = evaluate(val_loader)
        val_metrics = metrics_for(val)
        if task == "scan_multilabel":
            score = val_metrics["macro_auroc"]
            if score is None:
                score = -val["loss"]
        else:
            score = val_metrics["accuracy"] or 0.0
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(train_loader.dataset),
                "val_loss": val["loss"],
                "val_score": score,
            }
        )
        if score > best_score:
            best_score = score
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test = evaluate(test_loader)
    test_metrics = metrics_for(test)

    def _bootstrap(result, metric):
        groups = result["patients"]
        if task == "scan_multilabel":
            def wrapped(true, score):
                return metric(true, score)
        else:
            def wrapped(true, score):
                return metric(true, score)
        return bootstrap_ci(
            result["targets"],
            result["scores"],
            wrapped,
            groups=groups,
            n_boot=n_boot,
            seed=seed,
        )

    if task == "scan_multilabel":
        lower, upper = _bootstrap(
            test,
            lambda true, score: multilabel_metrics(
                true, score, labels
            )["macro_auroc"],
        )
        test_metrics["macro_auroc_ci"] = [lower, upper]
    else:
        lower, upper = _bootstrap(
            test,
            lambda true, score: float(
                (true == score.argmax(axis=1)).mean()
            ),
        )
        test_metrics["accuracy_ci"] = [lower, upper]

    output = (
        output_dir
        / version
        / task
        / track
        / model_name
        / f"seed{seed}"
    )
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "version": version,
        "task": task,
        "track": track,
        "model": model_name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "image_size": image_size,
        "max_crops": max_crops,
        "pretrained": pretrained,
        "manifest": manifest_path.as_posix(),
        "manifest_sha256": _sha(manifest_path),
        "release": release_dir.as_posix(),
        "release_sha256": _sha(release_dir / "release.json"),
        "labels": labels,
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (output / "history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    (output / "metrics.json").write_text(
        json.dumps(
            {
                "version": version,
                "task": task,
                "track": track,
                "model": model_name,
                "seed": seed,
                "config": config,
                "val": metrics_for(evaluate(val_loader)),
                "test": test_metrics,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    torch.save(
        {"state_dict": model.state_dict(), "config": config},
        output / "best.pt",
    )

    rows_out = []
    if task == "scan_multilabel":
        for index, image_id in enumerate(test["images"]):
            row = {
                "patient_id": test["patients"][index],
                "image_id": image_id,
                "split": "test",
            }
            for position, label in enumerate(labels):
                row[f"{label}_score"] = float(test["scores"][index, position])
                row[f"{label}_pred"] = int(test["scores"][index, position] >= 0.5)
            rows_out.append(row)
    else:
        predicted = test["scores"].argmax(axis=1)
        for index, image_id in enumerate(test["images"]):
            row = {
                "patient_id": test["patients"][index],
                "image_id": image_id,
                "split": "test",
                "predicted_label": labels[int(predicted[index])],
            }
            for position, label in enumerate(labels):
                row[f"score_{label}"] = float(test["scores"][index, position])
            rows_out.append(row)
    if rows_out:
        with (output / "predictions.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(rows_out[0].keys()), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows_out)

    return {
        "version": version,
        "task": task,
        "track": track,
        "model": model_name,
        "seed": seed,
        "test": test_metrics,
        "output": output.as_posix(),
    }
