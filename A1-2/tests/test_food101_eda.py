import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "food101_eda.py"


class Food101EdaTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.csv"
        rows = []
        for split in ("train", "validation", "test"):
            for name in ("alpha", "beta"):
                directory = self.root / "images" / name
                directory.mkdir(parents=True, exist_ok=True)
                for index in range(2):
                    path = directory / f"{split}_{index}.jpg"
                    Image.new("RGB", (20 + index, 10)).save(path)
                    rows.append({"image_path": path.relative_to(self.root).as_posix(), "class_name": name, "split": split})
        with self.manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=("image_path", "class_name", "split"))
            writer.writeheader()
            writer.writerows(rows)

    def tearDown(self):
        self.temp.cleanup()

    def run_eda(self, output):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--dataset-root", str(self.root),
             "--manifest", str(self.manifest), "--output-dir", str(output), "--per-group", "1"],
            capture_output=True, text=True,
        )

    def test_stratified_sample_is_reproducible(self):
        first, second = self.root / "out1", self.root / "out2"
        self.assertEqual(self.run_eda(first).returncode, 0)
        self.assertEqual(self.run_eda(second).returncode, 0)
        self.assertEqual((first / "image_sample.csv").read_bytes(), (second / "image_sample.csv").read_bytes())
        summary = json.loads((first / "summary.json").read_text())
        self.assertEqual(summary["sample_counts"], {"train": 2, "validation": 2, "test": 2})
        self.assertEqual(summary["decoded"], 6)
        self.assertEqual(summary["orientation"]["landscape"], 6)
        self.assertTrue((first / "image_dimensions.png").is_file())
        self.assertNotEqual(self.run_eda(first).returncode, 0)

    def test_missing_image_is_reported_and_fails(self):
        for image in (self.root / "images" / "alpha").glob("train_*.jpg"):
            image.unlink()
        output = self.root / "missing"
        result = self.run_eda(output)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads((output / "summary.json").read_text())["failed"], 1)
        self.assertIn("FileNotFoundError", (output / "image_sample.csv").read_text())


if __name__ == "__main__":
    unittest.main()
