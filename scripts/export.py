"""Export a fine-tuned RF-DETR checkpoint to ONNX.

Requires the ONNX export extra:
    pip install "rfdetr[onnxexport]"

Usage:
    python scripts/export.py \
        --weights outputs/run1/checkpoint_best_total.pth \
        --model RFDETRMedium
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rfdetr_project.config import load_model_class


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="Path to a .pth checkpoint.")
    p.add_argument("--model", default="RFDETRMedium",
                   help="Model class (must match the one used for training).")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not Path(args.weights).is_file():
        print(f"Checkpoint not found: {args.weights}", file=sys.stderr)
        return 2

    ModelCls = load_model_class(args.model)
    model = ModelCls(pretrain_weights=args.weights)

    try:
        model.export()
    except ModuleNotFoundError as e:
        print(
            f"ONNX export dependencies missing: {e}. "
            'Install with: pip install "rfdetr[onnxexport]"',
            file=sys.stderr,
        )
        return 2

    print("ONNX export complete. Look inside the `output/` directory next to your checkpoint.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
