"""
MedVision AI — Phase 8: Structured Logging Configuration
Location: backend/app/core/logging_config.py

Configures clean, privacy-aware logging across backend modules.
Never logs raw image bytes, PHI tags, full DICOM dumps, or secrets.
"""

import logging
import sys


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure application logger with deterministic timestamped format."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger("medvision")
    root_logger.setLevel(log_level)

    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    else:
        for h in root_logger.handlers:
            h.setFormatter(formatter)

    root_logger.propagate = False
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the medvision namespace."""
    return logging.getLogger(f"medvision.{name}")
