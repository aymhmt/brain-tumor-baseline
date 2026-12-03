import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict

import cv2
import numpy as np


DATASET_ID = 501
DATASET_NAME = "Dataset501_BraTSRegions"
CHANNELS = ("t1", "t1ce", "t2", "flair")
LABELS = {
    "background": 0,
    "NCR_NET": 1,
    "ED": 2,
    "ET": 3,
}
REGION_DESCRIPTIONS = {
    "NCR_NET": "Nekrotik / kontrastlanmayan tümör çekirdeği",
    "ED": "Tümör çevresi ödem",
    "ET": "Kontrastlanan tümör",
}


def _nifti_path(case_dir: Path, suffix: str) -> Path:
    matches = sorted(
        [
            *case_dir.glob(f"*_{suffix}.nii"),
            *case_dir.glob(f"*_{suffix}.nii.gz"),
        ]
    )
    if len(matches) != 1:
        raise ValueError(
            f"{case_dir} içinde _{suffix}.nii veya _{suffix}.nii.gz için "
            f"tek dosya bekleniyordu; "
            f"{len(matches)} bulundu."
        )
    return matches[0]


def _copy_nifti_as_gzip(source: Path, target: Path, nib):
    if source.name.endswith(".nii.gz"):
        shutil.copy2(source, target)
    else:
        nib.save(nib.load(str(source)), target)


def normalize_brats_labels(segmentation: np.ndarray) -> np.ndarray:
    unexpected = set(np.unique(segmentation).tolist()) - {0, 1, 2, 4}
    if unexpected:
        raise ValueError(f"BraTS etiketlerinde beklenmeyen değerler: {sorted(unexpected)}")
    normalized = segmentation.astype(np.uint8, copy=True)
    normalized[normalized == 4] = 3
    return normalized


def _find_cases(source: Path):
    cases = []
    rejected = []
    for case_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        try:
            image_paths = {
                channel: _nifti_path(case_dir, channel)
                for channel in CHANNELS
            }
            seg_path = _nifti_path(case_dir, "seg")
        except ValueError as error:
            rejected.append({"case": case_dir.name, "reasons": [str(error)]})
            continue
        cases.append((case_dir.name, image_paths, seg_path))
    return cases, rejected


def prepare(source_dir: str, raw_dir: str) -> Path:
    import nibabel as nib

    source = Path(source_dir).expanduser().resolve()
    raw_root = Path(raw_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"BraTS eğitim klasörü bulunamadı: {source}")

    cases, rejected_cases = _find_cases(source)
    dataset_dir = raw_root / DATASET_NAME
    images_dir = dataset_dir / "imagesTr"
    labels_dir = dataset_dir / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    case_records = []

    for index, (case_name, image_paths, seg_path) in enumerate(cases, start=1):
        case_id = f"brats_{index:05d}"
        reference = nib.load(str(image_paths["t1"]))
        reference_shape = reference.shape
        reference_affine = reference.affine
        reasons = []

        for channel in CHANNELS:
            image_path = image_paths[channel]
            image = nib.load(str(image_path))
            if len(image.shape) != 3:
                reasons.append(f"{channel}: 3B olmayan görüntü şekli {image.shape}")
            if image.shape != reference_shape or not np.allclose(
                image.affine, reference_affine, atol=1e-4
            ):
                reasons.append(f"{channel}: T1 ile geometri uyumsuzluğu")
            image_data = np.asarray(image.dataobj)
            if not np.isfinite(image_data).all():
                reasons.append(f"{channel}: NaN veya sonsuz yoğunluk değeri")
            elif not np.any(image_data):
                reasons.append(f"{channel}: görüntü tamamen sıfır")

        seg_img = nib.load(str(seg_path))
        if seg_img.shape != reference_shape or not np.allclose(
            seg_img.affine, reference_affine, atol=1e-4
        ):
            reasons.append("segmentasyon: T1 ile geometri uyumsuzluğu")
        seg = np.asarray(seg_img.dataobj)
        if not np.isfinite(seg).all():
            reasons.append("segmentasyon: NaN veya sonsuz etiket değeri")
        else:
            try:
                seg = normalize_brats_labels(seg)
            except ValueError as error:
                reasons.append(f"segmentasyon: {error}")
        if reasons:
            rejected_cases.append({"case": case_name, "reasons": reasons})
            continue

        for channel_index, channel in enumerate(CHANNELS):
            target = images_dir / f"{case_id}_{channel_index:04d}.nii.gz"
            _copy_nifti_as_gzip(image_paths[channel], target, nib)
        seg_header = seg_img.header.copy()
        seg_header.set_data_dtype(np.uint8)
        normalized_seg = nib.Nifti1Image(seg, seg_img.affine, seg_header)
        nib.save(normalized_seg, labels_dir / f"{case_id}.nii.gz")
        voxel_counts = {
            region: int(np.count_nonzero(seg == label))
            for region, label in LABELS.items()
        }
        case_records.append(
            {
                "case": case_name,
                "nnunet_case": case_id,
                "voxel_counts": voxel_counts,
                "regions_present": [
                    region
                    for region, count in voxel_counts.items()
                    if region != "background" and count > 0
                ],
            }
        )
        if len(case_records) % 25 == 0 or index == len(cases):
            print(f"Temiz kontrolden geçen vakalar: {len(case_records)}")

    if not case_records:
        _write_dataset_report(dataset_dir, case_records, rejected_cases)
        raise ValueError(
            f"Eğitim için geçerli BraTS vakası bulunamadı. "
            f"Kontrol raporu: {dataset_dir / 'reports' / 'data_quality_report.json'}"
        )

    dataset_json = {
        "channel_names": {
            "0": "T1",
            "1": "T1ce",
            "2": "T2",
            "3": "FLAIR",
        },
        "labels": LABELS,
        "numTraining": len(case_records),
        "file_ending": ".nii.gz",
    }
    (dataset_dir / "dataset.json").write_text(
        json.dumps(dataset_json, indent=2), encoding="utf-8"
    )
    (dataset_dir / "case_mapping.json").write_text(
        json.dumps(case_records, indent=2), encoding="utf-8"
    )
    _write_dataset_report(dataset_dir, case_records, rejected_cases)
    reports_dir = dataset_dir / "reports"
    ground_truth_dir = reports_dir / "ground_truth"
    for record in case_records:
        case_id = record["nnunet_case"]
        _save_overlay(
            images_dir / f"{case_id}_0003.nii.gz",
            labels_dir / f"{case_id}.nii.gz",
            ground_truth_dir / f"{case_id}.png",
        )
    preview_case = max(
        case_records,
        key=lambda record: (
            len(record["regions_present"]),
            int(record["voxel_counts"]["ET"]),
            sum(record["voxel_counts"].values()),
        ),
    )["nnunet_case"]
    _save_augmentation_preview(
        images_dir / f"{preview_case}_0003.nii.gz",
        labels_dir / f"{preview_case}.nii.gz",
        reports_dir / "augmentation_preview.png",
    )
    print(f"BraTS veri kümesi nnU-Net biçiminde hazırlandı: {dataset_dir}")
    print(f"Veri kalite ve denge grafiği: {reports_dir / 'dataset_overview.png'}")
    print(f"Temizleme ayrıntıları: {reports_dir / 'data_quality_report.json'}")
    print(f"Gerçek maskelerin görselleri: {ground_truth_dir}")
    print(f"Artırma örnekleri: {reports_dir / 'augmentation_preview.png'}")
    print(
        f"Temiz kontrolden geçen: {len(case_records)}; "
        f"reddedilen: {len(rejected_cases)}"
    )
    return dataset_dir


def _write_dataset_report(dataset_dir: Path, case_records, rejected_cases):
    reports_dir = dataset_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    voxel_counts = {
        region: sum(record["voxel_counts"][region] for record in case_records)
        for region in LABELS
    }
    case_presence = {
        region: sum(
            region in record["regions_present"] for record in case_records
        )
        for region in REGION_DESCRIPTIONS
    }
    report = {
        "dataset": DATASET_NAME,
        "cases_discovered": len(case_records) + len(rejected_cases),
        "cases_accepted": len(case_records),
        "cases_rejected": len(rejected_cases),
        "cleaning_checks": [
            "All four MRI modalities and one segmentation file exist exactly once.",
            "MRI volumes are 3D, finite, and not completely zero.",
            "MRI and segmentation geometry matches T1.",
            "Segmentation labels are valid BraTS labels (0, 1, 2, 4).",
            "Source MRI intensities are preserved; nnU-Net handles normalization.",
        ],
        "class_voxel_counts": voxel_counts,
        "cases_with_region": case_presence,
        "imbalance_handling": (
            "nnU-Net applies its built-in foreground patch oversampling and "
            "Dice-based segmentation loss during training; no copies are "
            "written into the dataset."
        ),
        "accepted_cases": case_records,
        "rejected_cases": rejected_cases,
    }
    (reports_dir / "data_quality_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    width, height = 1400, 900
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)
    cv2.putText(
        canvas, "BRATS DATA QUALITY AND CLASS BALANCE",
        (40, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (35, 45, 55), 2, cv2.LINE_AA,
    )
    cards = (
        ("Discovered", report["cases_discovered"], (90, 130, 180)),
        ("Accepted", report["cases_accepted"], (75, 155, 95)),
        ("Rejected", report["cases_rejected"], (65, 75, 205)),
    )
    for index, (title, value, color) in enumerate(cards):
        x = 40 + index * 250
        cv2.rectangle(canvas, (x, 85), (x + 220, 160), color, -1)
        cv2.putText(
            canvas, f"{title}: {value}", (x + 14, 132),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
        )

    cv2.putText(
        canvas, "Voxels per label (log scale)", (55, 215),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (35, 45, 55), 2, cv2.LINE_AA,
    )
    max_log = max((np.log10(value + 1) for value in voxel_counts.values()), default=1)
    for index, (region, count) in enumerate(voxel_counts.items()):
        y = 265 + index * 74
        bar_width = int(430 * np.log10(count + 1) / max(max_log, 1))
        color = (155, 155, 155) if region == "background" else (80, 145, 220)
        cv2.putText(
            canvas, region, (55, y + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 45, 55), 1, cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (205, y), (205 + bar_width, y + 34), color, -1)
        cv2.putText(
            canvas, f"{count:,}", (220 + bar_width, y + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 45, 55), 1, cv2.LINE_AA,
        )

    cv2.putText(
        canvas, "Cases containing each tumor region", (760, 215),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (35, 45, 55), 2, cv2.LINE_AA,
    )
    max_cases = max(len(case_records), 1)
    for index, (region, count) in enumerate(case_presence.items()):
        y = 265 + index * 74
        bar_width = int(300 * count / max_cases)
        cv2.putText(
            canvas, region, (760, y + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 45, 55), 1, cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (930, y), (930 + bar_width, y + 34), (75, 165, 105), -1)
        cv2.putText(
            canvas, f"{count}/{len(case_records)}", (1240, y + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 45, 55), 1, cv2.LINE_AA,
        )

    cv2.putText(
        canvas, "Cleaning and training notes", (55, 625),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 45, 55), 2, cv2.LINE_AA,
    )
    notes = (
        "Invalid or incomplete cases are listed in data_quality_report.json.",
        "No source MRI is intensity-clipped or synthetically duplicated.",
        "nnU-Net performs normalization and on-the-fly training augmentation.",
        "Foreground patch oversampling helps with background-vs-tumor imbalance.",
    )
    for index, note in enumerate(notes):
        cv2.putText(
            canvas, note, (60, 665 + index * 38),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (45, 55, 65), 1, cv2.LINE_AA,
        )
    rejected_count = len(rejected_cases)
    if rejected_count:
        first_reason = rejected_cases[0]["reasons"][0][:90]
        cv2.putText(
            canvas, f"First rejection example ({rejected_count} total): {first_reason}",
            (60, 835), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (45, 55, 165), 1, cv2.LINE_AA,
        )
    output_path = reports_dir / "dataset_overview.png"
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Veri kümesi grafiği kaydedilemedi: {output_path}")


def prepare_inference(source_dir: str, output_dir: str) -> Path:
    import nibabel as nib

    source = Path(source_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"MRI giriş klasörü bulunamadı: {source}")
    case_dirs = [source] if list(source.glob("*_t1.nii.gz")) else sorted(
        path for path in source.iterdir() if path.is_dir()
    )
    if not case_dirs:
        raise FileNotFoundError(f"Vaka klasörü bulunamadı: {source}")

    destination.mkdir(parents=True, exist_ok=True)
    converted = 0
    for case_dir in case_dirs:
        image_paths = {
            channel: _nifti_path(case_dir, channel)
            for channel in CHANNELS
        }
        reference = nib.load(str(image_paths["t1"]))
        for channel_index, channel in enumerate(CHANNELS):
            image_path = image_paths[channel]
            image = nib.load(str(image_path))
            if image.shape != reference.shape or not np.allclose(
                image.affine, reference.affine, atol=1e-4
            ):
                raise ValueError(
                    f"{case_dir.name}: {channel} görüntüsü T1 ile aynı "
                    "geometriye sahip değil."
                )
            target = destination / (
                f"{case_dir.name}_{channel_index:04d}.nii.gz"
            )
            _copy_nifti_as_gzip(image_path, target, nib)
        converted += 1
    print(f"Tahmin için hazırlanan vakalar: {converted}")
    print(f"nnU-Net girdi klasörü: {destination}")
    return destination


def _nnunet_env(raw_dir: str, preprocessed_dir: str, results_dir: str):
    env = os.environ.copy()
    env["nnUNet_raw"] = str(Path(raw_dir).expanduser().resolve())
    env["nnUNet_preprocessed"] = str(
        Path(preprocessed_dir).expanduser().resolve()
    )
    env["nnUNet_results"] = str(Path(results_dir).expanduser().resolve())
    return env


def _select_training_device(
    requested: str, cuda_available: bool, mps_available: bool
):
    if requested == "auto":
        if cuda_available:
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"
    if requested == "cuda" and not cuda_available:
        raise RuntimeError("CUDA istendi ancak PyTorch kullanılabilir CUDA GPU bulamadı.")
    if requested == "mps" and not mps_available:
        raise RuntimeError("MPS istendi ancak PyTorch kullanılabilir Apple GPU bulamadı.")
    return requested


def train(args):
    import torch

    env = _nnunet_env(args.raw_dir, args.preprocessed_dir, args.results_dir)
    dataset_dir = Path(env["nnUNet_raw"]) / DATASET_NAME
    if not (dataset_dir / "dataset.json").is_file():
        raise FileNotFoundError(
            f"{dataset_dir} hazır değil. Önce 'prepare' komutunu çalıştırın."
        )
    subprocess.run(
        [
            "nnUNetv2_plan_and_preprocess",
            "-d", str(DATASET_ID),
            "--verify_dataset_integrity",
        ],
        env=env,
        check=True,
    )
    mps_backend = getattr(torch.backends, "mps", None)
    device = _select_training_device(
        args.device,
        torch.cuda.is_available(),
        mps_backend is not None and mps_backend.is_available(),
    )
    print(f"nnU-Net eğitim aygıtı: {device}")
    if device == "cpu":
        print("CPU eğitimi çok yavaş olabilir; mümkünse CUDA veya MPS GPU kullanın.")
    subprocess.run(
        [
            "nnUNetv2_train",
            str(DATASET_ID),
            "3d_fullres",
            str(args.fold),
            "-device",
            device,
        ],
        env=env,
        check=True,
    )


def summarize_segmentation(segmentation_path: Path) -> Dict:
    import nibabel as nib

    image = nib.load(str(segmentation_path))
    labels = np.asarray(image.dataobj)
    voxel_volume_mm3 = float(np.prod(image.header.get_zooms()[:3]))
    region_summary = {}
    for region, label in LABELS.items():
        if region == "background":
            continue
        voxel_count = int(np.count_nonzero(labels == label))
        region_summary[region] = {
            "description": REGION_DESCRIPTIONS[region],
            "present": voxel_count > 0,
            "voxels": voxel_count,
            "volume_ml": round(voxel_count * voxel_volume_mm3 / 1000, 3),
        }
    return {
        "case": segmentation_path.name,
        "tumor_regions_present": [
            name for name, result in region_summary.items() if result["present"]
        ],
        "regions": region_summary,
        "voxel_spacing_mm": [
            float(spacing) for spacing in image.header.get_zooms()[:3]
        ],
    }


def _render_overlay(flair_slice: np.ndarray, mask_slice: np.ndarray) -> np.ndarray:
    base = np.rot90(np.asarray(flair_slice, dtype=np.float32))
    lower, upper = np.percentile(base, (1, 99))
    if upper > lower:
        base = np.clip((base - lower) / (upper - lower), 0, 1)
    else:
        base = np.zeros_like(base)
    overlay = np.repeat((base * 255).astype(np.uint8)[..., None], 3, axis=2)
    mask_slice = np.rot90(mask_slice)
    colors = {
        1: np.array([45, 120, 255], dtype=np.float32),
        2: np.array([40, 220, 80], dtype=np.float32),
        3: np.array([255, 55, 55], dtype=np.float32),
    }
    for label, color in colors.items():
        selected = mask_slice == label
        overlay[selected] = (
            0.4 * overlay[selected].astype(np.float32) + 0.6 * color
        ).astype(np.uint8)
    output = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    legend = (
        ("NCR/NET", (255, 120, 45)),
        ("ED", (80, 220, 40)),
        ("ET", (55, 55, 255)),
    )
    for index, (name, color) in enumerate(legend):
        y = 24 + index * 24
        cv2.rectangle(output, (8, y - 13), (20, y - 1), color, -1)
        cv2.putText(
            output, name, (26, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return output


def _save_augmentation_preview(
    flair_path: Path, segmentation_path: Path, output_path: Path
):
    import nibabel as nib

    flair = np.asarray(nib.load(str(flair_path)).dataobj, dtype=np.float32)
    segmentation = np.asarray(nib.load(str(segmentation_path)).dataobj)
    if flair.shape != segmentation.shape:
        raise ValueError(
            f"Görüntü ve maske boyutları eşleşmiyor: "
            f"{flair.shape} != {segmentation.shape}"
        )
    slice_index = int((segmentation > 0).sum(axis=(0, 1)).argmax())
    image_slice = flair[:, :, slice_index]
    mask_slice = segmentation[:, :, slice_index]
    rows = [
        ("Original", image_slice, mask_slice),
        ("Left-right flip", cv2.flip(image_slice, 1), cv2.flip(mask_slice, 1)),
        ("Up-down flip", cv2.flip(image_slice, 0), cv2.flip(mask_slice, 0)),
    ]
    height, width = image_slice.shape
    rotation = cv2.getRotationMatrix2D((width / 2, height / 2), 15, 1.0)
    rows.append(
        (
            "15-degree rotation",
            cv2.warpAffine(
                image_slice, rotation, (width, height),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ),
            cv2.warpAffine(
                mask_slice.astype(np.uint8), rotation, (width, height),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            ),
        )
    )

    panel_width, panel_height = 480, 430
    canvas = np.full((panel_height * 2 + 70, panel_width * 2 + 50, 3), 245, dtype=np.uint8)
    cv2.putText(
        canvas, "Augmentation preview (same transform for image and mask)",
        (25, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 45, 55), 2, cv2.LINE_AA,
    )
    for index, (title, augmented_image, augmented_mask) in enumerate(rows):
        x = 20 + (index % 2) * (panel_width + 10)
        y = 45 + (index // 2) * (panel_height + 10)
        rendered = _render_overlay(augmented_image, augmented_mask)
        fitted = cv2.resize(
            rendered, (panel_width - 20, panel_height - 45),
            interpolation=cv2.INTER_AREA,
        )
        cv2.putText(
            canvas, title, (x + 8, y + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (35, 45, 55), 1, cv2.LINE_AA,
        )
        canvas[y + 30:y + 30 + fitted.shape[0], x + 8:x + 8 + fitted.shape[1]] = fitted
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Artırma önizlemesi kaydedilemedi: {output_path}")


def _save_overlay(flair_path: Path, segmentation_path: Path, output_path: Path):
    import nibabel as nib

    flair_img = nib.load(str(flair_path))
    seg_img = nib.load(str(segmentation_path))
    flair = np.asarray(flair_img.dataobj, dtype=np.float32)
    segmentation = np.asarray(seg_img.dataobj)
    if flair.shape != segmentation.shape:
        raise ValueError(
            f"Görüntü ve maske boyutları eşleşmiyor: "
            f"{flair.shape} != {segmentation.shape}"
        )
    tumor = segmentation > 0
    slice_index = int(tumor.sum(axis=(0, 1)).argmax())
    output = _render_overlay(
        flair[:, :, slice_index], segmentation[:, :, slice_index]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), output):
        raise OSError(f"Önizleme PNG'si kaydedilemedi: {output_path}")


def _save_prediction_overview(summaries, output_path: Path):
    row_height = 58
    canvas = np.full((100 + row_height * len(summaries), 1400, 3), 248, dtype=np.uint8)
    cv2.putText(
        canvas, "PREDICTED TUMOR REGION VOLUMES",
        (35, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (35, 45, 55), 2, cv2.LINE_AA,
    )
    regions = tuple(REGION_DESCRIPTIONS)
    colors = ((220, 145, 75), (75, 165, 105), (75, 75, 220))
    max_volumes = {
        region: max(
            (case["regions"][region]["volume_ml"] for case in summaries),
            default=0,
        )
        for region in regions
    }
    for region_index, region in enumerate(regions):
        x = 340 + region_index * 345
        cv2.putText(
            canvas, region, (x, 82), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (45, 50, 60), 1, cv2.LINE_AA,
        )
    for case_index, case in enumerate(summaries):
        y = 110 + case_index * row_height
        cv2.putText(
            canvas, case["case"][:35], (35, y + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (45, 50, 60), 1, cv2.LINE_AA,
        )
        for region_index, region in enumerate(regions):
            x = 340 + region_index * 345
            volume = case["regions"][region]["volume_ml"]
            maximum = max_volumes[region]
            bar_width = int(190 * volume / maximum) if maximum else 0
            cv2.rectangle(canvas, (x, y), (x + bar_width, y + 25), colors[region_index], -1)
            cv2.putText(
                canvas, f"{volume:.3f} ml", (x + 200, y + 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (45, 50, 60), 1, cv2.LINE_AA,
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Tahmin özeti grafiği kaydedilemedi: {output_path}")


def predict(args):
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Tahmin giriş klasörü bulunamadı: {input_dir}")
    expected_suffixes = [f"_{index:04d}.nii.gz" for index in range(len(CHANNELS))]
    for suffix in expected_suffixes:
        if not list(input_dir.glob(f"*{suffix}")):
            raise FileNotFoundError(
                f"Girişte {suffix} kanal dosyası yok; nnU-Net biçiminde "
                "dört modalite (T1, T1ce, T2, FLAIR) gereklidir."
            )

    env = _nnunet_env(args.raw_dir, args.preprocessed_dir, args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "nnUNetv2_predict",
            "-i", str(input_dir),
            "-o", str(output_dir),
            "-d", str(DATASET_ID),
            "-c", "3d_fullres",
            "-f", str(args.fold),
        ],
        env=env,
        check=True,
    )

    summaries = [
        summarize_segmentation(path)
        for path in sorted(output_dir.glob("*.nii.gz"))
    ]
    if not summaries:
        raise FileNotFoundError(
            f"nnU-Net tahmin maskesi üretmedi: {output_dir}"
        )
    summary_path = output_dir / "tumor_region_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    overview_path = output_dir / "segmentation_overview.png"
    _save_prediction_overview(summaries, overview_path)
    for case in summaries:
        case_id = case["case"].removesuffix(".nii.gz")
        _save_overlay(
            input_dir / f"{case_id}_0003.nii.gz",
            output_dir / case["case"],
            output_dir / "previews" / f"{case_id}_overlay.png",
        )
        print(f"\nVaka: {case['case']}")
        if not case["tumor_regions_present"]:
            print("  Tümör alt-bölgesi saptanmadı.")
        for region, details in case["regions"].items():
            if details["present"]:
                print(
                    f"  {region}: {details['description']} "
                    f"({details['volume_ml']} ml)"
                )
    print(f"\nSegmentasyonlar: {output_dir}")
    print(f"Bölge özeti: {summary_path}")
    print(f"Bölge hacim grafiği: {overview_path}")
    print("Sonuç araştırma amaçlıdır; klinik tanı olarak kullanılamaz.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="BraTS 3B glioma segmentasyonu ve bölge sınıflandırması"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare_parser = commands.add_parser(
        "prepare", help="İndirilmiş BraTS eğitim verisini nnU-Net biçimine çevir"
    )
    prepare_parser.add_argument("--source-dir", required=True)
    prepare_parser.add_argument("--raw-dir", default="./nnUNet_raw")

    inference_prepare_parser = commands.add_parser(
        "prepare-predict",
        help="Dört modaliteli etiketlenmemiş MRI vakalarını nnU-Net biçimine çevir",
    )
    inference_prepare_parser.add_argument("--source-dir", required=True)
    inference_prepare_parser.add_argument("--output-dir", default="./input")

    train_parser = commands.add_parser(
        "train", help="nnU-Net 3D full-resolution modelini planla ve eğit"
    )
    train_parser.add_argument("--raw-dir", default="./nnUNet_raw")
    train_parser.add_argument(
        "--preprocessed-dir", default="./nnUNet_preprocessed"
    )
    train_parser.add_argument("--results-dir", default="./nnUNet_results")
    train_parser.add_argument("--fold", type=int, choices=range(5), default=0)
    train_parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Training device; auto selects CUDA, then MPS, then CPU",
    )

    quick_train_parser = commands.add_parser(
        "quick-train",
        help="Kısa süreli, düşük çözünürlüklü 2B demo modeli eğit",
    )
    quick_train_parser.add_argument("--raw-dir", default="./nnUNet_raw")
    quick_train_parser.add_argument("--output-dir", default="./outputs/quick_demo")
    quick_train_parser.add_argument("--max-cases", type=int, default=24)
    quick_train_parser.add_argument("--slices-per-case", type=int, default=6)
    quick_train_parser.add_argument("--image-size", type=int, default=96)
    quick_train_parser.add_argument("--batch-size", type=int, default=4)
    quick_train_parser.add_argument("--max-epochs", type=int, default=1000)
    quick_train_parser.add_argument("--time-limit-minutes", type=int, default=8)
    quick_train_parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
    )

    quick_predict_parser = commands.add_parser(
        "quick-predict",
        help="Hızlı demo 2B modeliyle MRI vakalarını segmentle",
    )
    quick_predict_parser.add_argument("--input-dir", required=True)
    quick_predict_parser.add_argument(
        "--model-path",
        default="./outputs/quick_demo/quick_brats_segmenter.pth",
    )
    quick_predict_parser.add_argument(
        "--output-dir", default="./outputs/quick_demo/predictions"
    )
    quick_predict_parser.add_argument("--batch-size", type=int, default=8)
    quick_predict_parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
    )

    predict_parser = commands.add_parser(
        "predict", help="Dört modaliteli MRI vakalarını segmentle ve özetle"
    )
    predict_parser.add_argument("--input-dir", required=True)
    predict_parser.add_argument("--output-dir", default="./outputs/brats_predictions")
    predict_parser.add_argument("--raw-dir", default="./nnUNet_raw")
    predict_parser.add_argument(
        "--preprocessed-dir", default="./nnUNet_preprocessed"
    )
    predict_parser.add_argument("--results-dir", default="./nnUNet_results")
    predict_parser.add_argument("--fold", type=int, choices=range(5), default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "prepare":
        prepare(args.source_dir, args.raw_dir)
    elif args.command == "prepare-predict":
        prepare_inference(args.source_dir, args.output_dir)
    elif args.command == "train":
        train(args)
    elif args.command == "quick-train":
        from quick_demo import train_quick

        train_quick(args)
    elif args.command == "quick-predict":
        from quick_demo import predict_quick

        predict_quick(args)
    elif args.command == "predict":
        predict(args)


if __name__ == "__main__":
    main()
