import tempfile
import unittest
from pathlib import Path
import json

import numpy as np
import torch

from brats_pipeline import (
    DATASET_NAME,
    _nifti_path,
    _select_training_device,
    _save_prediction_overview,
    _write_dataset_report,
    normalize_brats_labels,
    prepare,
    summarize_segmentation,
)
from quick_demo import QuickUNet2D, _normalize_slice

try:
    import nibabel as nib
except ModuleNotFoundError:
    nib = None


class BratsPipelineTests(unittest.TestCase):
    def test_normalizes_brats_enhancing_tumor_label(self):
        labels = np.array([0, 1, 2, 4], dtype=np.int16)

        normalized = normalize_brats_labels(labels)

        np.testing.assert_array_equal(normalized, [0, 1, 2, 3])
        self.assertEqual(normalized.dtype, np.uint8)

    def test_rejects_unknown_segmentation_labels(self):
        with self.assertRaisesRegex(ValueError, "beklenmeyen"):
            normalize_brats_labels(np.array([0, 3], dtype=np.uint8))

    def test_finds_uncompressed_nifti_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            case_dir = Path(temp_dir)
            path = case_dir / "case_flair.nii"
            path.touch()

            self.assertEqual(_nifti_path(case_dir, "flair"), path)

    def test_auto_device_prefers_available_accelerator_and_falls_back_to_cpu(self):
        self.assertEqual(_select_training_device("auto", True, True), "cuda")
        self.assertEqual(_select_training_device("auto", False, True), "mps")
        self.assertEqual(_select_training_device("auto", False, False), "cpu")

    def test_device_selection_rejects_unavailable_accelerator(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            _select_training_device("cuda", False, False)
        with self.assertRaisesRegex(RuntimeError, "MPS"):
            _select_training_device("mps", False, False)

    def test_quick_model_returns_four_segmentation_classes(self):
        model = QuickUNet2D()

        logits = model(torch.zeros((2, 4, 32, 32)))

        self.assertEqual(tuple(logits.shape), (2, 4, 32, 32))

    def test_quick_slice_normalization_returns_channel_first_image(self):
        image = np.ones((24, 20, 4), dtype=np.float32)

        normalized = _normalize_slice(image, 32)

        self.assertEqual(tuple(normalized.shape), (4, 32, 32))
        self.assertTrue(np.isfinite(normalized).all())

    def test_dataset_report_visualizes_cleaning_and_class_imbalance(self):
        record = {
            "case": "case001",
            "nnunet_case": "brats_00001",
            "voxel_counts": {
                "background": 90,
                "NCR_NET": 3,
                "ED": 5,
                "ET": 2,
            },
            "regions_present": ["NCR_NET", "ED", "ET"],
        }
        rejected = [{"case": "case002", "reasons": ["missing segmentation"]}]

        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir)
            _write_dataset_report(dataset_dir, [record], rejected)

            report_path = dataset_dir / "reports" / "data_quality_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["cases_accepted"], 1)
            self.assertEqual(report["cases_rejected"], 1)
            self.assertEqual(report["class_voxel_counts"]["ET"], 2)
            self.assertTrue(
                (dataset_dir / "reports" / "dataset_overview.png").is_file()
            )

    def test_prediction_report_visualizes_region_volumes(self):
        summary = {
            "case": "case001.nii.gz",
            "regions": {
                "NCR_NET": {"volume_ml": 0.1},
                "ED": {"volume_ml": 0.2},
                "ET": {"volume_ml": 0.05},
            },
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "segmentation_overview.png"

            _save_prediction_overview([summary], output_path)

            self.assertTrue(output_path.is_file())

    @unittest.skipIf(nib is None, "nibabel is required")
    def test_region_report_maps_labels_and_spacing_to_volume(self):
        labels = np.zeros((3, 3, 3), dtype=np.uint8)
        labels[0, 0, 0] = 1
        labels[0, 0, 1:3] = 2
        labels[0, 1, :] = 3
        affine = np.diag([1.0, 1.0, 2.0, 1.0])

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "case.nii.gz"
            nib.save(nib.Nifti1Image(labels, affine), path)

            report = summarize_segmentation(path)

        json.dumps(report)
        self.assertEqual(report["tumor_regions_present"], ["NCR_NET", "ED", "ET"])
        self.assertEqual(report["regions"]["NCR_NET"]["volume_ml"], 0.002)
        self.assertEqual(report["regions"]["ED"]["volume_ml"], 0.004)
        self.assertEqual(report["regions"]["ET"]["volume_ml"], 0.006)

    @unittest.skipIf(nib is None, "nibabel is required")
    def test_prepare_converts_case_and_preserves_four_modalities(self):
        affine = np.eye(4)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            case_dir = source / "case001"
            case_dir.mkdir(parents=True)
            for channel in ("t1", "t1ce", "t2", "flair"):
                image = np.full((2, 3, 4), 10, dtype=np.int16)
                nib.save(
                    nib.Nifti1Image(image, affine),
                    case_dir / f"case001_{channel}.nii.gz",
                )
            seg = np.zeros((2, 3, 4), dtype=np.uint8)
            seg.flat[:4] = [0, 1, 2, 4]
            nib.save(
                nib.Nifti1Image(seg, affine),
                case_dir / "case001_seg.nii.gz",
            )

            dataset_dir = prepare(str(source), str(root / "raw"))

            self.assertEqual(dataset_dir.name, DATASET_NAME)
            self.assertTrue((dataset_dir / "imagesTr/brats_00001_0000.nii.gz").is_file())
            output_seg = nib.load(
                str(dataset_dir / "labelsTr/brats_00001.nii.gz")
            )
            np.testing.assert_array_equal(
                np.unique(np.asarray(output_seg.dataobj)), [0, 1, 2, 3]
            )
            dataset_config = json.loads(
                (dataset_dir / "dataset.json").read_text(encoding="utf-8")
            )
            self.assertEqual(dataset_config["numTraining"], 1)
            self.assertEqual(dataset_config["labels"]["ET"], 3)


if __name__ == "__main__":
    unittest.main()
