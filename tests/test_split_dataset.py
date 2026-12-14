import tempfile
import unittest
from pathlib import Path

from utils.split_dataset import split_dataset


class SplitDatasetTests(unittest.TestCase):
    def create_class(self, source, name="cat", count=20):
        class_dir = source / name
        class_dir.mkdir(parents=True)
        for index in range(count):
            (class_dir / f"image_{index}.jpg").write_bytes(b"image")

    def test_split_is_complete_and_has_no_overlap(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "source"
            source.mkdir()
            destination = root / "output"
            self.create_class(source)

            split_dataset(source, destination)

            train = sorted((destination / "train" / "cat").glob("*.jpg"))
            validation = sorted((destination / "validation" / "cat").glob("*.jpg"))
            test = sorted((destination / "test" / "cat").glob("*.jpg"))

            self.assertEqual(len(train) + len(validation) + len(test), 20)
            names = [path.name for path in train + validation + test]
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual((len(train), len(validation), len(test)), (14, 3, 3))

    def test_split_is_reproducible(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "source"
            source.mkdir()
            self.create_class(source)
            first, second = root / "first", root / "second"

            split_dataset(source, first)
            split_dataset(source, second)

            for split_name in ("train", "validation", "test"):
                first_names = sorted(path.name for path in (first / split_name / "cat").iterdir())
                second_names = sorted(path.name for path in (second / split_name / "cat").iterdir())
                self.assertEqual(first_names, second_names)

    def test_missing_source_raises_error(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            with self.assertRaises(FileNotFoundError):
                split_dataset(root / "missing", root / "output")

    def test_small_class_raises_error_before_splitting(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "source"
            source.mkdir()
            self.create_class(source, count=5)

            with self.assertRaises(ValueError):
                split_dataset(source, root / "output")
            self.assertFalse((root / "output").exists())


if __name__ == "__main__":
    unittest.main()
