"""Run a fine-tuned RF-DETR checkpoint on an image.

Usage:
    python scripts/predict.py \
        --weights outputs/run1/checkpoint_best_total.pth \
        --image path/to/image.jpg \
        --classes data/my-dataset/train/_annotations.coco.json \
        --output predictions.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rfdetr_project.config import load_model_class


def load_class_names(path: str | None) -> list[str] | None:
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    categories = data.get("categories", [])
    if not categories:
        return None
    max_id = max(c["id"] for c in categories)
    names = ["" for _ in range(max_id + 1)]
    for c in categories:
        names[c["id"]] = c["name"]
    return names


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="Path to a fine-tuned .pth checkpoint.")
    p.add_argument("--image", required=True, help="Path or URL to an input image.")
    p.add_argument("--model", default="RFDETRMedium",
                   help="Model class (must match the one used for training).")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--classes", default=None,
                   help="Optional: path to _annotations.coco.json to look up class names.")
    p.add_argument("--output", default="prediction.jpg",
                   help="Where to write the annotated image.")
    p.add_argument("--segmentation", action="store_true",
                   help="Render instance masks instead of bounding boxes.")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    try:
        import supervision as sv
    except ImportError:
        print("Missing dependency `supervision`. Install with: pip install supervision",
              file=sys.stderr)
        return 2

    ModelCls = load_model_class(args.model)
    model = ModelCls(pretrain_weights=args.weights)

    detections = model.predict(args.image, threshold=args.threshold)

    class_names = load_class_names(args.classes)
    if class_names:
        labels = [
            f"{class_names[c] if 0 <= c < len(class_names) else c} {s:.2f}"
            for c, s in zip(detections.class_id, detections.confidence)
        ]
    else:
        labels = [
            f"class_{c} {s:.2f}"
            for c, s in zip(detections.class_id, detections.confidence)
        ]

    source = detections.metadata["source_image"]
    if args.segmentation:
        annotated = sv.MaskAnnotator().annotate(source, detections)
    else:
        annotated = sv.BoxAnnotator().annotate(source, detections)
    annotated = sv.LabelAnnotator().annotate(annotated, detections, labels)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from PIL import Image
        import numpy as np

        if isinstance(annotated, np.ndarray):
            Image.fromarray(annotated).save(out_path)
        else:
            annotated.save(out_path)
    except Exception:
        import cv2
        cv2.imwrite(str(out_path), annotated)

    print(f"Detected {len(detections)} objects. Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
