import json
import logging
import os
import sys

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

SERVICE_NAME = "example-cml"


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger(f"{SERVICE_NAME}.get_data")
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


def generate_data(
    output_dir: str = "data", n_samples: int = 1000, seed: int = 42
) -> None:
    logger = _configure_logger()
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")

    X, y = make_classification(n_samples=n_samples, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=seed
    )

    os.makedirs(output_dir, exist_ok=True)
    np.savetxt(os.path.join(output_dir, "train_features.csv"), X_train)
    np.savetxt(os.path.join(output_dir, "test_features.csv"), X_test)
    np.savetxt(os.path.join(output_dir, "train_labels.csv"), y_train)
    np.savetxt(os.path.join(output_dir, "test_labels.csv"), y_test)

    _log_event(
        logger,
        logging.INFO,
        "data_generated",
        output_dir=output_dir,
        train_samples=int(X_train.shape[0]),
        test_samples=int(X_test.shape[0]),
        seed=seed,
    )


def main() -> int:
    logger = _configure_logger()
    try:
        generate_data()
    except (OSError, ValueError) as exc:
        _log_event(
            logger, logging.ERROR, "data_generation_failed", error=str(exc)
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
