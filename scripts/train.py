"""Fine-tune an RF-DETR model on a COCO-format dataset.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml \
        --dataset-dir data/my-dataset --epochs 20 --batch-size 8

Any CLI flag overrides the value loaded from the YAML config.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rfdetr_project.config import TrainConfig, load_model_class


def configure_runtime(device: str | None) -> None:
    """Set env vars and sanity-check the requested device."""
    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch

            if not torch.backends.mps.is_available():
                print(
                    "WARNING: device='mps' requested but MPS is not available. "
                    "Falling back to CPU will be very slow; install PyTorch with "
                    "MPS support or set device: cpu.",
                    file=sys.stderr,
                )
        except ImportError:
            pass
    elif device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                print(
                    "WARNING: device='cuda' requested but no CUDA GPU is visible. "
                    "Training will fail. Switch device to 'mps' (Apple Silicon) "
                    "or 'cpu'.",
                    file=sys.stderr,
                )
        except ImportError:
            pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, default="configs/default.yaml",
                   help="Path to a YAML training config.")
    p.add_argument("--dataset-dir", type=str, default=None,
                   help="Override config.dataset_dir.")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Override config.output_dir.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--resolution", type=int, default=None)
    p.add_argument("--device", type=str, default=None, choices=[None, "cuda", "cpu", "mps"])
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a checkpoint.pth to resume from.")
    p.add_argument("--pretrain-weights", type=str, default=None,
                   help="Path to a local .pth to initialize the model.")
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--wandb", action="store_true")
    return p.parse_args()


def apply_overrides(cfg: TrainConfig, args: argparse.Namespace) -> None:
    overrides = {
        "dataset_dir": args.dataset_dir,
        "output_dir": args.output_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "lr": args.lr,
        "resolution": args.resolution,
        "device": args.device,
        "resume": args.resume,
    }
    if args.tensorboard:
        overrides["tensorboard"] = True
    if args.wandb:
        overrides["wandb"] = True

    for key, value in overrides.items():
        if value is not None:
            cfg.raw[key] = value

    if args.pretrain_weights is not None:
        cfg.pretrain_weights = args.pretrain_weights

    if args.dataset_dir is not None:
        cfg.dataset_dir = args.dataset_dir
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir


def validate_dataset(dataset_dir: Path) -> None:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    for split in ("train", "valid"):
        split_dir = dataset_dir / split
        ann = split_dir / "_annotations.coco.json"
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {split_dir}")
        if not ann.is_file():
            raise FileNotFoundError(
                f"Missing COCO annotations file: {ann}. "
                "Export your dataset in COCO JSON format."
            )


def main() -> int:
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"Config not found: {config_path}", file=sys.stderr)
        return 2

    cfg = TrainConfig.from_yaml(config_path)
    apply_overrides(cfg, args)

    dataset_dir = Path(cfg.dataset_dir)
    output_dir = Path(cfg.output_dir)
    validate_dataset(dataset_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "resolved_config.json").write_text(
        json.dumps(cfg.raw, indent=2, default=str), encoding="utf-8"
    )

    device = cfg.raw.get("device")
    configure_runtime(device)

    ModelCls = load_model_class(cfg.model)
    model_kwargs = {}
    if cfg.pretrain_weights:
        model_kwargs["pretrain_weights"] = cfg.pretrain_weights

    print(f"Model:        {cfg.model}")
    print(f"Dataset:      {dataset_dir}")
    print(f"Output dir:   {output_dir}")
    print(f"Device:       {device or '(model default)'}")
    print(f"Pretrained:   {cfg.pretrain_weights or '(default COCO weights)'}")

    model = ModelCls(**model_kwargs)
    model.train(**cfg.train_kwargs())

    print("\nTraining complete.")
    print(f"Checkpoints written to: {output_dir}")
    print("  - checkpoint.pth                (latest)")
    print("  - checkpoint_best_ema.pth       (best EMA weights)")
    print("  - checkpoint_best_regular.pth   (best raw weights)")
    print("  - checkpoint_best_total.pth     (use this for inference/export)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
