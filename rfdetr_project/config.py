"""Load YAML training configs and resolve the RF-DETR model class."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


SUPPORTED_MODELS = {
    # Detection
    "RFDETRNano",
    "RFDETRSmall",
    "RFDETRMedium",
    "RFDETRLarge",
    "RFDETRXLarge",
    "RFDETR2XLarge",
    # Segmentation
    "RFDETRSegNano",
    "RFDETRSegSmall",
    "RFDETRSegMedium",
    "RFDETRSegLarge",
    "RFDETRSegXLarge",
    "RFDETRSeg2XLarge",
}


# Keys that are passed straight through to `model.train(...)`.
_TRAIN_KWARG_KEYS = (
    "dataset_dir",
    "output_dir",
    "epochs",
    "batch_size",
    "grad_accum_steps",
    "lr",
    "lr_encoder",
    "weight_decay",
    "resolution",
    "device",
    "use_ema",
    "gradient_checkpointing",
    "checkpoint_interval",
    "resume",
    "early_stopping",
    "early_stopping_patience",
    "early_stopping_min_delta",
    "early_stopping_use_ema",
    "tensorboard",
    "wandb",
    "project",
    "run",
)


@dataclass
class TrainConfig:
    """Parsed training configuration."""

    model: str
    dataset_dir: str
    output_dir: str
    pretrain_weights: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        for required in ("model", "dataset_dir", "output_dir"):
            if not data.get(required):
                raise ValueError(
                    f"Config {path} is missing required field: {required!r}"
                )

        model_name = data["model"]
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model {model_name!r}. "
                f"Choose one of: {sorted(SUPPORTED_MODELS)}"
            )

        return cls(
            model=model_name,
            dataset_dir=data["dataset_dir"],
            output_dir=data["output_dir"],
            pretrain_weights=data.get("pretrain_weights"),
            raw=data,
        )

    def train_kwargs(self) -> dict[str, Any]:
        """Return the kwargs to forward to `model.train(...)`."""
        kwargs: dict[str, Any] = {}
        for key in _TRAIN_KWARG_KEYS:
            if key in self.raw and self.raw[key] is not None:
                kwargs[key] = self.raw[key]
        kwargs["dataset_dir"] = self.dataset_dir
        kwargs["output_dir"] = self.output_dir
        return kwargs


def load_model_class(name: str):
    """Import an RF-DETR model class by name (e.g. ``RFDETRMedium``)."""
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model {name!r}")
    module = importlib.import_module("rfdetr")
    try:
        return getattr(module, name)
    except AttributeError as e:
        raise ImportError(
            f"Could not find {name} in the installed `rfdetr` package. "
            "Upgrade with `pip install -U rfdetr` (and `rfdetr[plus]` for XL/2XL)."
        ) from e
