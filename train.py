import json
import logging
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402

SERVICE_NAME = "example-cml"
DEFAULT_MAX_DEPTH = 2
DEFAULT_RANDOM_STATE = 42


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger(f"{SERVICE_NAME}.train")
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def _log_event(
    logger: logging.Logger, level: int, event_name: str, **fields: object
) -> None:
    payload = {
        "service_name": SERVICE_NAME,
        "event_name": event_name,
        "level": logging.getLevelName(level),
        **fields,
    }
    logger.log(level, json.dumps(payload))


def load_dataset(
    data_dir: str = "data",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = Path(data_dir)
    required = {
        "train_features": base / "train_features.csv",
        "train_labels": base / "train_labels.csv",
        "test_features": base / "test_features.csv",
        "test_labels": base / "test_labels.csv",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required dataset files: {', '.join(missing)}"
        )

    X_train = np.genfromtxt(required["train_features"])
    y_train = np.genfromtxt(required["train_labels"])
    X_test = np.genfromtxt(required["test_features"])
    y_test = np.genfromtxt(required["test_labels"])

    for name, arr in (
        ("train_features", X_train),
        ("train_labels", y_train),
        ("test_features", X_test),
        ("test_labels", y_test),
    ):
        if arr.size == 0:
            raise ValueError(f"Dataset '{name}' is empty")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Dataset '{name}' contains NaN or infinite values")

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("Feature matrices must be 2-dimensional")
    if y_train.ndim != 1 or y_test.ndim != 1:
        raise ValueError("Label vectors must be 1-dimensional")
    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            "Train features and labels have mismatched row counts: "
            f"{X_train.shape[0]} vs {y_train.shape[0]}"
        )
    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError(
            "Test features and labels have mismatched row counts: "
            f"{X_test.shape[0]} vs {y_test.shape[0]}"
        )
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            "Train and test features have mismatched feature counts: "
            f"{X_train.shape[1]} vs {X_test.shape[1]}"
        )

    return X_train, y_train, X_test, y_test


def train(
    data_dir: str = "data",
    metrics_path: str = "metrics.txt",
    plot_path: str = "plot.png",
    max_depth: int = DEFAULT_MAX_DEPTH,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> float:
    logger = _configure_logger()
    if max_depth <= 0:
        raise ValueError(f"max_depth must be positive, got {max_depth}")

    X_train, y_train, X_test, y_test = load_dataset(data_dir)

    clf = RandomForestClassifier(
        max_depth=max_depth, random_state=random_state
    )
    clf.fit(X_train, y_train)

    acc = float(clf.score(X_test, y_test))
    print(acc)
    with open(metrics_path, "w", encoding="utf-8") as outfile:
        outfile.write(f"Accuracy: {acc}\n")

    disp = ConfusionMatrixDisplay.from_estimator(
        clf, X_test, y_test, normalize="true", cmap=plt.cm.Blues
    )
    try:
        disp.figure_.savefig(plot_path)
    finally:
        plt.close(disp.figure_)

    _log_event(
        logger,
        logging.INFO,
        "training_completed",
        accuracy=acc,
        max_depth=max_depth,
        random_state=random_state,
        metrics_path=str(metrics_path),
        plot_path=str(plot_path),
    )
    return acc


def main() -> int:
    logger = _configure_logger()
    try:
        train()
    except (FileNotFoundError, OSError, ValueError) as exc:
        _log_event(logger, logging.ERROR, "training_failed", error=str(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
