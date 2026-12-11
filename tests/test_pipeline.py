import io
import json
import logging
from pathlib import Path
import tempfile
import unittest

import numpy as np

import get_data
import train


class TestPipeline(unittest.TestCase):
    def test_generate_data_creates_deterministic_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            get_data.generate_data(output_dir=tmp1, n_samples=200, seed=42)
            # Re-running against an existing directory must succeed cleanly.
            get_data.generate_data(output_dir=tmp1, n_samples=200, seed=42)
            get_data.generate_data(output_dir=tmp2, n_samples=200, seed=42)

            for filename in (
                "train_features.csv",
                "test_features.csv",
                "train_labels.csv",
                "test_labels.csv",
            ):
                p1 = Path(tmp1) / filename
                p2 = Path(tmp2) / filename
                self.assertTrue(p1.is_file())
                self.assertEqual(
                    p1.read_text(encoding="utf-8"),
                    p2.read_text(encoding="utf-8"),
                )

    def test_generate_data_rejects_non_positive_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                get_data.generate_data(output_dir=tmp, n_samples=0)

    def test_train_produces_deterministic_metrics_and_plot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            get_data.generate_data(
                output_dir=str(data_dir), n_samples=200, seed=42
            )

            metrics_1 = Path(tmp) / "metrics1.txt"
            plot_1 = Path(tmp) / "plot1.png"
            metrics_2 = Path(tmp) / "metrics2.txt"
            plot_2 = Path(tmp) / "plot2.png"

            acc1 = train.train(
                data_dir=str(data_dir),
                metrics_path=str(metrics_1),
                plot_path=str(plot_1),
                max_depth=2,
                random_state=42,
            )
            acc2 = train.train(
                data_dir=str(data_dir),
                metrics_path=str(metrics_2),
                plot_path=str(plot_2),
                max_depth=2,
                random_state=42,
            )

            self.assertEqual(acc1, acc2)
            self.assertGreaterEqual(acc1, 0.0)
            self.assertLessEqual(acc1, 1.0)
            self.assertEqual(
                metrics_1.read_text(encoding="utf-8"),
                f"Accuracy: {acc1}\n",
            )
            png_header = plot_1.read_bytes()[:8]
            self.assertEqual(png_header, b"\x89PNG\r\n\x1a\n")

    def test_train_runs_against_checked_in_data(self) -> None:
        repo_data = Path(__file__).resolve().parent.parent / "data"
        with tempfile.TemporaryDirectory() as tmp:
            metrics_path = Path(tmp) / "metrics.txt"
            plot_path = Path(tmp) / "plot.png"
            acc = train.train(
                data_dir=str(repo_data),
                metrics_path=str(metrics_path),
                plot_path=str(plot_path),
            )
            self.assertGreaterEqual(acc, 0.0)
            self.assertLessEqual(acc, 1.0)
            self.assertTrue(metrics_path.is_file())
            self.assertTrue(plot_path.is_file())

    def test_load_dataset_missing_files_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                train.load_dataset(tmp)

    def test_load_dataset_mismatched_rows_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            np.savetxt(base / "train_features.csv", np.zeros((10, 4)))
            np.savetxt(base / "train_labels.csv", np.zeros(9))
            np.savetxt(base / "test_features.csv", np.zeros((5, 4)))
            np.savetxt(base / "test_labels.csv", np.zeros(5))
            with self.assertRaises(ValueError):
                train.load_dataset(tmp)

    def test_load_dataset_nan_values_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            features = np.zeros((10, 4))
            features[0, 0] = np.nan
            np.savetxt(base / "train_features.csv", features)
            np.savetxt(base / "train_labels.csv", np.zeros(10))
            np.savetxt(base / "test_features.csv", np.zeros((5, 4)))
            np.savetxt(base / "test_labels.csv", np.zeros(5))
            with self.assertRaises(ValueError):
                train.load_dataset(tmp)

    def test_train_rejects_non_positive_max_depth(self) -> None:
        with self.assertRaises(ValueError):
            train.train(max_depth=0)

    def test_structured_json_logging(self) -> None:
        stream = io.StringIO()
        logger = logging.getLogger("example-cml.train")
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp) / "data"
                get_data.generate_data(
                    output_dir=str(data_dir), n_samples=100, seed=42
                )
                train.train(
                    data_dir=str(data_dir),
                    metrics_path=str(Path(tmp) / "metrics.txt"),
                    plot_path=str(Path(tmp) / "plot.png"),
                )
        finally:
            logger.removeHandler(handler)

        lines = [line for line in stream.getvalue().splitlines() if line.strip()]
        self.assertTrue(lines)
        record = json.loads(lines[-1])
        self.assertEqual(record["service_name"], "example-cml")
        self.assertEqual(record["event_name"], "training_completed")
        self.assertEqual(record["level"], "INFO")


if __name__ == "__main__":
    unittest.main()
