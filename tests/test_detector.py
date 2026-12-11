"""Tests for the choice of what runs the model: PyTorch, or an ONNX export on an ARM CPU.

They cover the decision and the name of the cached export. They do not load a model.
"""

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from purrari import config
from purrari.detector import export_cache_path, file_digest, uses_export


class UsesExportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.weights = self.folder / "emotion.pt"
        with zipfile.ZipFile(self.weights, "w") as archive:  # ordinary .pt weights are a zip file
            archive.writestr("emotion/data.pkl", b"weights")

    def test_pt_weights_on_an_arm_cpu_are_exported(self):
        self.assertTrue(uses_export(self.weights, "cpu", "aarch64"))
        self.assertTrue(uses_export(self.weights, "cpu", "arm64"))

    def test_other_processors_and_gpus_keep_pytorch(self):
        self.assertFalse(uses_export(self.weights, "cpu", "x86_64"))
        self.assertFalse(uses_export(self.weights, "cuda:0", "aarch64"))

    def test_only_ordinary_pt_weights_are_exported(self):
        onnx = self.folder / "emotion.onnx"
        onnx.write_bytes(b"onnx")
        self.assertFalse(uses_export(onnx, "cpu", "aarch64"))
        script = self.folder / "script.pt"  # a TorchScript export saved with a .pt name
        with zipfile.ZipFile(script, "w") as archive:
            archive.writestr("script/code/__torch__.py", b"code")
        self.assertFalse(uses_export(script, "cpu", "aarch64"))

    def test_the_setting_turns_it_off(self):
        with mock.patch.object(config, "ARM_CPU_EXPORT", False):
            self.assertFalse(uses_export(self.weights, "cpu", "aarch64"))


class ExportCachePathTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.weights = Path(folder.name) / "emotion.pt"
        self.weights.write_bytes(b"first training run")

    def test_name_has_the_weights_name_the_image_size_and_a_hash(self):
        path = export_cache_path(self.weights)
        self.assertEqual(path.parent, config.OUTPUTS_DIR / ".cache")
        self.assertEqual(path.name, f"emotion-{config.IMAGE_SIZE}-{file_digest(self.weights)}.onnx")

    def test_same_file_gives_the_same_path(self):
        self.assertEqual(export_cache_path(self.weights), export_cache_path(self.weights))

    def test_retrained_weights_with_the_same_name_get_another_export(self):
        before = export_cache_path(self.weights)
        self.weights.write_bytes(b"second training run")
        self.assertNotEqual(before, export_cache_path(self.weights))


if __name__ == "__main__":
    unittest.main()
