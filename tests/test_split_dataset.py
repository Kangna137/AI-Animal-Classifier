import tempfile
import unittest
from pathlib import Path

from utils.split_dataset import split_dataset


class SplitDatasetTests(unittest.TestCase):
    def test_split_is_complete_and_has_no_overlap(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "source"
            destination = root / "output"
            class_dir = source / "cat"
            class_dir.mkdir(parents=True)

            for index in range(20):
                (class_dir / f"image_{index}.jpg").write_bytes(b"image")

            split_dataset(source, destination)

            train = sorted((destination / "train" / "cat").glob("*.jpg"))
            validation = sorted(
                (destination / "validation" / "cat").glob("*.jpg")
            )
            test = sorted((destination / "test" / "cat").glob("*.jpg"))

            self.assertEqual(
                len(train) + len(validation) + len(test), 20
            )

            names = [path.name for path in train + validation + test]
            self.assertEqual(len(names), len(set(names)))

            self.assertEqual(len(train), 14)
            self.assertEqual(len(validation), 3)
            self.assertEqual(len(test), 3)

    def test_missing_source_raises_error(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            missing = Path(temporary_dir) / "missing"

            with self.assertRaises(FileNotFoundError):
                split_dataset(missing, Path(temporary_dir) / "output")


if __name__ == "__main__":
    unittest.main()
