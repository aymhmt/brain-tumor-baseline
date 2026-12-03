import json
import os
import random
import time
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CHANNEL_SUFFIXES = ("0000", "0001", "0002", "0003")
REGIONS = ("NCR_NET", "ED", "ET")
NUM_CLASSES = 4
SEED = 42


class QuickUNet2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1 = self._block(4, 8)
        self.encoder2 = self._block(8, 16)
        self.bottleneck = self._block(16, 32)
        self.decoder2 = self._block(32 + 16, 16)
        self.decoder1 = self._block(16 + 8, 8)
        self.output = nn.Conv2d(8, NUM_CLASSES, kernel_size=1)

    @staticmethod
    def _block(input_channels, output_channels):
        groups = 4
        return nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, output_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, output_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, image):
        encoded1 = self.encoder1(image)
        encoded2 = self.encoder2(F.max_pool2d(encoded1, 2))
        bottleneck = self.bottleneck(F.max_pool2d(encoded2, 2))
        decoded2 = F.interpolate(
            bottleneck, size=encoded2.shape[-2:], mode="bilinear",
            align_corners=False,
        )
        decoded2 = self.decoder2(torch.cat((decoded2, encoded2), dim=1))
        decoded1 = F.interpolate(
            decoded2, size=encoded1.shape[-2:], mode="bilinear",
            align_corners=False,
        )
        decoded1 = self.decoder1(torch.cat((decoded1, encoded1), dim=1))
        return self.output(decoded1)


def _resolve_device(requested):
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA seçildi ancak kullanılabilir CUDA GPU bulunamadı.")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS seçildi ancak kullanılabilir Apple GPU bulunamadı.")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _normalize_slice(image, image_size):
    brain = np.any(np.abs(image) > 1e-6, axis=-1)
    normalized = np.zeros_like(image, dtype=np.float32)
    for channel in range(image.shape[-1]):
        values = image[..., channel][brain]
        if values.size:
            mean = float(values.mean())
            std = max(float(values.std()), 1e-6)
            normalized[..., channel][brain] = np.clip(
                (values - mean) / std, -5, 5
            )
    resized = cv2.resize(
        normalized, (image_size, image_size), interpolation=cv2.INTER_AREA
    )
    return np.moveaxis(resized, -1, 0).astype(np.float32, copy=False)


def _load_case_slices(dataset_dir, record, image_size, slices_per_case):
    images_dir = dataset_dir / "imagesTr"
    labels_dir = dataset_dir / "labelsTr"
    case_id = record["nnunet_case"]
    image_paths = [
        images_dir / f"{case_id}_{suffix}.nii.gz"
        for suffix in CHANNEL_SUFFIXES
    ]
    label_path = labels_dir / f"{case_id}.nii.gz"
    for path in [*image_paths, label_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Quick demo girdisi bulunamadı: {path}")

    reference = nib.load(str(image_paths[0]))
    volumes = [np.asarray(reference.dataobj, dtype=np.float32)]
    for path in image_paths[1:]:
        image = nib.load(str(path))
        if image.shape != reference.shape or not np.allclose(
            image.affine, reference.affine, atol=1e-4
        ):
            raise ValueError(f"{case_id}: MRI kanallarının geometrisi uyuşmuyor.")
        volumes.append(np.asarray(image.dataobj, dtype=np.float32))

    labels = np.asarray(nib.load(str(label_path)).dataobj, dtype=np.uint8)
    if labels.shape != reference.shape:
        raise ValueError(f"{case_id}: görüntü ve maske boyutları uyuşmuyor.")
    tumor_slices = np.flatnonzero(np.any(labels > 0, axis=(0, 1)))
    if tumor_slices.size == 0:
        return [], []
    chosen = np.unique(
        np.linspace(
            0, tumor_slices.size - 1,
            min(slices_per_case, tumor_slices.size),
        ).round().astype(int)
    )
    indices = tumor_slices[chosen].tolist()
    empty_slices = np.flatnonzero(~np.any(labels > 0, axis=(0, 1)))
    if empty_slices.size:
        indices.append(int(empty_slices[len(empty_slices) // 2]))

    samples, masks = [], []
    for slice_index in indices:
        image_slice = np.stack(
            [volume[:, :, slice_index] for volume in volumes], axis=-1
        )
        mask_slice = labels[:, :, slice_index]
        samples.append(_normalize_slice(image_slice, image_size))
        masks.append(
            cv2.resize(
                mask_slice, (image_size, image_size),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int64)
        )
    return samples, masks


def _dice_loss(logits, target):
    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).float()
    intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
    denominator = (probabilities + one_hot).sum(dim=(0, 2, 3))
    dice = (2 * intersection + 1) / (denominator + 1)
    return 1 - dice[1:].mean()


def _validation_dice(model, images, masks, device, batch_size):
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = torch.from_numpy(images[start:start + batch_size]).to(device)
            predictions.append(model(batch).argmax(dim=1).cpu().numpy())
    predicted = np.concatenate(predictions, axis=0)
    scores = {}
    for label, region in enumerate(REGIONS, start=1):
        target_mask = masks == label
        predicted_mask = predicted == label
        target_count = int(target_mask.sum())
        predicted_count = int(predicted_mask.sum())
        if target_count:
            score = (
                2 * np.logical_and(target_mask, predicted_mask).sum()
                / (target_count + predicted_count + 1e-8)
            )
        else:
            score = 0.0
        scores[region] = round(float(score), 4)
    return scores


def _save_training_plot(losses, dice_scores, output_path):
    width, height = 1000, 520
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)
    cv2.putText(
        canvas, "QUICK DEMO TRAINING", (35, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (35, 45, 55), 2, cv2.LINE_AA,
    )
    panels = (
        ("Training loss", losses, (210, 115, 55), 0.0, max(max(losses), 1.0)),
        ("Validation mean Dice", dice_scores, (70, 155, 95), 0.0, 1.0),
    )
    for panel_index, (title, values, color, minimum, maximum) in enumerate(panels):
        left = 55 + panel_index * 485
        top, plot_width, plot_height = 100, 410, 340
        cv2.putText(
            canvas, title, (left, 78), cv2.FONT_HERSHEY_SIMPLEX,
            0.58, (40, 45, 55), 1, cv2.LINE_AA,
        )
        cv2.rectangle(
            canvas, (left, top), (left + plot_width, top + plot_height),
            (205, 205, 205), 1,
        )
        points = []
        for index, value in enumerate(values):
            x = left + int(index * plot_width / max(len(values) - 1, 1))
            ratio = (value - minimum) / max(maximum - minimum, 1e-6)
            y = top + plot_height - int(ratio * plot_height)
            points.append((x, y))
        for first, second in zip(points, points[1:]):
            cv2.line(canvas, first, second, color, 2, cv2.LINE_AA)
        if points:
            cv2.circle(canvas, points[-1], 4, color, -1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Eğitim grafiği kaydedilemedi: {output_path}")


def train_quick(args):
    if args.max_cases < 2:
        raise ValueError("--max-cases en az 2 olmalıdır.")
    if args.slices_per_case < 1 or args.batch_size < 1 or args.max_epochs < 1:
        raise ValueError("Kesit, batch ve epoch değerleri pozitif olmalıdır.")
    if args.time_limit_minutes < 1:
        raise ValueError("--time-limit-minutes en az 1 olmalıdır.")
    if args.image_size < 32 or args.image_size % 4:
        raise ValueError("--image-size en az 32 ve 4'ün katı olmalıdır.")
    start_time = time.monotonic()
    deadline = start_time + args.time_limit_minutes * 60
    device = _resolve_device(args.device)
    if device == "cpu":
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    torch.manual_seed(SEED)
    random.seed(SEED)
    rng = random.Random(SEED)

    dataset_dir = Path(args.raw_dir).expanduser().resolve() / "Dataset501_BraTSRegions"
    mapping_path = dataset_dir / "case_mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(
            f"{dataset_dir} hazır değil. Önce 'prepare' komutunu çalıştırın."
        )
    records = json.loads(mapping_path.read_text(encoding="utf-8"))
    if len(records) < 2:
        raise ValueError("Quick demo için en az iki etiketli vaka gerekli.")
    rng.shuffle(records)
    selected_records = records[:min(args.max_cases, len(records))]
    split_index = max(1, int(len(selected_records) * 0.8))
    if split_index == len(selected_records):
        split_index -= 1
    training_records = selected_records[:split_index]
    validation_records = selected_records[split_index:]

    training_samples, training_masks = [], []
    validation_samples, validation_masks = [], []
    for records_part, samples_part, masks_part in (
        (training_records, training_samples, training_masks),
        (validation_records, validation_samples, validation_masks),
    ):
        for record in records_part:
            samples, masks = _load_case_slices(
                dataset_dir, record, args.image_size, args.slices_per_case
            )
            samples_part.extend(samples)
            masks_part.extend(masks)
    if not training_samples or not validation_samples:
        raise ValueError("Seçilen vakalardan eğitim/validation kesiti üretilemedi.")

    x_train = np.stack(training_samples)
    y_train = np.stack(training_masks)
    x_val = np.stack(validation_samples)
    y_val = np.stack(validation_masks)
    model = QuickUNet2D().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    counts = np.bincount(y_train.ravel(), minlength=NUM_CLASSES).astype(np.float32)
    frequencies = counts / max(float(counts.sum()), 1.0)
    class_weights = 1 / np.sqrt(np.maximum(frequencies, 1e-4))
    class_weights = class_weights / class_weights.mean()
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    best_score = -1.0
    losses, dice_scores = [], []
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "quick_brats_segmenter.pth"

    print(
        f"Quick demo: {device}; {len(training_records)} eğitim ve "
        f"{len(validation_records)} validation vakası; "
        f"{len(training_samples)} eğitim kesiti.",
        flush=True,
    )
    for epoch in range(args.max_epochs):
        if time.monotonic() >= deadline:
            break
        model.train()
        order = torch.randperm(len(x_train)).numpy()
        epoch_losses = []
        for start in range(0, len(order), args.batch_size):
            if time.monotonic() >= deadline:
                break
            indices = order[start:start + args.batch_size]
            images = torch.from_numpy(x_train[indices]).to(device)
            masks = torch.from_numpy(y_train[indices]).to(device)
            if random.random() < 0.5:
                images, masks = torch.flip(images, (-1,)), torch.flip(masks, (-1,))
            if random.random() < 0.5:
                images, masks = torch.flip(images, (-2,)), torch.flip(masks, (-2,))
            turns = random.randrange(4)
            if turns:
                images = torch.rot90(images, turns, (-2, -1))
                masks = torch.rot90(masks, turns, (-2, -1))

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, masks, weight=class_weights)
            loss = loss + 0.5 * _dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        if not epoch_losses:
            break

        mean_loss = float(np.mean(epoch_losses))
        region_dice = _validation_dice(
            model, x_val, y_val, device, args.batch_size
        )
        mean_dice = float(np.mean(list(region_dice.values())))
        losses.append(mean_loss)
        dice_scores.append(mean_dice)
        print(
            f"Epoch {epoch + 1}: loss={mean_loss:.4f}, "
            f"validation Dice={mean_dice:.4f}",
            flush=True,
        )
        if mean_dice > best_score:
            best_score = mean_dice
            torch.save(
                {
                    "state_dict": {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    },
                    "image_size": args.image_size,
                    "channels": CHANNEL_SUFFIXES,
                    "labels": {"NCR_NET": 1, "ED": 2, "ET": 3},
                },
                model_path,
            )
        if time.monotonic() >= deadline:
            break

    elapsed = time.monotonic() - start_time
    if not losses:
        raise TimeoutError(
            "Zaman sınırı içinde bir eğitim epoch'u tamamlanamadı; "
            "daha az --max-cases veya daha küçük --image-size deneyin."
        )
    report = {
        "model": "small 2D U-Net quick demo",
        "device": device,
        "training_time_seconds": round(elapsed, 2),
        "time_limit_minutes": args.time_limit_minutes,
        "training_cases": len(training_records),
        "validation_cases": len(validation_records),
        "training_slices": len(training_samples),
        "validation_slices": len(validation_samples),
        "epochs_completed": len(losses),
        "validation_dice_by_region": region_dice,
        "best_mean_validation_dice": round(best_score, 4),
        "warning": (
            "Fast prototype trained on a small case subset at reduced 2D "
            "resolution. Not a substitute for full 3D nnU-Net or clinical use."
        ),
    }
    (output_dir / "quick_training_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _save_training_plot(
        losses, dice_scores, output_dir / "quick_training_curve.png"
    )
    print(f"Quick demo modeli: {model_path}")
    print(f"Eğitim raporu: {output_dir / 'quick_training_report.json'}")
    print(f"Eğitim grafiği: {output_dir / 'quick_training_curve.png'}")
    print("Bu hızlı prototip araştırma amaçlıdır; klinik kullanım için uygun değildir.")


def predict_quick(args):
    from brats_pipeline import (
        _save_overlay,
        _save_prediction_overview,
        summarize_segmentation,
    )

    device = _resolve_device(args.device)
    if args.batch_size < 1:
        raise ValueError("--batch-size pozitif olmalıdır.")
    model_path = Path(args.model_path).expanduser().resolve()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Quick demo modeli bulunamadı: {model_path}")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Tahmin giriş klasörü bulunamadı: {input_dir}")

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    image_size = int(checkpoint["image_size"])
    model = QuickUNet2D().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    case_ids = sorted(
        path.name.removesuffix("_0000.nii.gz")
        for path in input_dir.glob("*_0000.nii.gz")
    )
    if not case_ids:
        raise FileNotFoundError(
            f"{input_dir} içinde nnU-Net biçiminde *_0000.nii.gz dosyası yok."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    for case_id in case_ids:
        image_paths = [
            input_dir / f"{case_id}_{suffix}.nii.gz"
            for suffix in CHANNEL_SUFFIXES
        ]
        for path in image_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Vaka kanalı bulunamadı: {path}")
        reference = nib.load(str(image_paths[0]))
        volumes = [np.asarray(reference.dataobj, dtype=np.float32)]
        for path in image_paths[1:]:
            image = nib.load(str(path))
            if image.shape != reference.shape or not np.allclose(
                image.affine, reference.affine, atol=1e-4
            ):
                raise ValueError(f"{case_id}: MRI kanallarının geometrisi uyuşmuyor.")
            volumes.append(np.asarray(image.dataobj, dtype=np.float32))

        depth = reference.shape[2]
        resized_slices = []
        for slice_index in range(depth):
            image_slice = np.stack(
                [volume[:, :, slice_index] for volume in volumes], axis=-1
            )
            resized_slices.append(_normalize_slice(image_slice, image_size))
        slice_batch = np.stack(resized_slices)
        predicted_slices = []
        with torch.no_grad():
            for start in range(0, depth, args.batch_size):
                batch = torch.from_numpy(
                    slice_batch[start:start + args.batch_size]
                ).to(device)
                predicted_slices.extend(
                    model(batch).argmax(dim=1).cpu().numpy()
                )
        segmentation = np.stack(
            [
                cv2.resize(
                    predicted.astype(np.uint8),
                    (reference.shape[1], reference.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                for predicted in predicted_slices
            ],
            axis=2,
        )
        header = reference.header.copy()
        header.set_data_dtype(np.uint8)
        segmentation_path = output_dir / f"{case_id}.nii.gz"
        nib.save(
            nib.Nifti1Image(segmentation, reference.affine, header),
            segmentation_path,
        )
        summaries.append(summarize_segmentation(segmentation_path))
        _save_overlay(
            image_paths[3],
            segmentation_path,
            output_dir / "previews" / f"{case_id}_overlay.png",
        )
        print(f"Tahmin tamamlandı: {case_id}", flush=True)

    summary_path = output_dir / "tumor_region_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    overview_path = output_dir / "segmentation_overview.png"
    _save_prediction_overview(summaries, overview_path)
    print(f"Quick demo tahminleri: {output_dir}")
    print(f"Bölge özeti: {summary_path}")
    print(f"Bölge hacim grafiği: {overview_path}")
