# RF-DETR Fine-Tuning Project

A minimal scaffold for fine-tuning [RF-DETR](https://github.com/roboflow/rf-detr)
object detection (and optionally instance segmentation) models on your own
COCO-format dataset.

## Project layout

```
.
├── configs/
│   └── default.yaml              # Training hyperparameters + model choice
├── data/                         # Your datasets live here (gitignored)
├── outputs/                      # Checkpoints + logs land here (gitignored)
├── rfdetr_project/
│   ├── __init__.py
│   └── config.py                 # YAML loader + model-class resolver
├── scripts/
│   ├── train.py                  # Fine-tune on a COCO dataset
│   ├── predict.py                # Run a trained checkpoint on an image
│   ├── export.py                 # Export to ONNX
│   └── download_dataset.py       # Pull a dataset from Roboflow Universe
├── requirements.txt
└── README.md
```

## 1. Install

RF-DETR requires **Python >= 3.10**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On an **Apple Silicon Mac** (M1/M2/M3/M4), `pip install torch` already gives
you a build with MPS support — no extra steps. Verify with:

```bash
python -c "import torch; print('mps available:', torch.backends.mps.is_available())"
```

Optional extras (install only what you need):

```bash
pip install "rfdetr[metrics]"      # TensorBoard + Weights & Biases logging
pip install "rfdetr[onnxexport]"   # ONNX export
pip install "rfdetr[plus]"         # RF-DETR XL / 2XL (PML 1.0 license)
pip install roboflow               # For scripts/download_dataset.py
```

## 2. Get a dataset

The default config is wired to the
[basketball-detection-srfkd (v1)](https://universe.roboflow.com/basketball-6vyfz/basketball-detection-srfkd)
dataset on Roboflow Universe. To download it:

```bash
pip install roboflow
export ROBOFLOW_API_KEY=<your key>     # https://app.roboflow.com/settings/api

# convenience wrapper (uses VERSION=1 by default)
./scripts/download_basketball.sh
# or: VERSION=2 ./scripts/download_basketball.sh
```

That writes the dataset to `data/basketball-detection-srfkd-1/` with the
COCO-format layout RF-DETR expects:

```
data/basketball-detection-srfkd-1/
├── train/
│   ├── _annotations.coco.json
│   ├── img1.jpg
│   └── ...
├── valid/
│   ├── _annotations.coco.json
│   └── ...
└── test/
    ├── _annotations.coco.json
    └── ...
```

### Other datasets

To use a different Roboflow Universe dataset, call the generic helper directly:

```bash
python scripts/download_dataset.py \
    --workspace <workspace> \
    --project   <project> \
    --version   <version> \
    --output    data
```

…and then update `dataset_dir` in `configs/default.yaml` (or pass
`--dataset-dir` to `scripts/train.py`).

You can also bring your own dataset: label images in
[Roboflow](https://roboflow.com/annotate) and export as **COCO JSON**, then
drop the folder under `data/`.

## 3. Configure

Edit `configs/default.yaml`. The most important fields:

| Field              | Description |
|--------------------|-------------|
| `model`            | `RFDETRNano`/`Small`/`Medium`/`Large` (or Seg variants). |
| `dataset_dir`      | Path to your dataset root (e.g. `data/my-dataset`). |
| `output_dir`       | Where checkpoints and logs are written. |
| `epochs`           | Number of full passes over the training set. |
| `batch_size`       | Keep `batch_size * grad_accum_steps ≈ 16` for good results. |
| `grad_accum_steps` | Use `4` on a T4-class GPU, `1` on an A100. |
| `lr`               | Base learning rate (default `1e-4`). |
| `resolution`       | Must be divisible by 56; leave `null` to use the model default. |

## 4. Fine-tune

With the basketball dataset downloaded, you can train right away:

```bash
python scripts/train.py --config configs/default.yaml
```

### Training on an Apple Silicon Mac (M1/M2/M3/M4)

The default config targets MPS:

- `model: RFDETRNano` — smallest variant; fits comfortably in 16 GB of unified
  memory and trains in a reasonable time.
- `device: mps`, `batch_size: 2`, `grad_accum_steps: 8` — effective batch size
  still ≈ 16.
- `gradient_checkpointing: true` — trades ~20% speed for less RAM.

`scripts/train.py` automatically sets `PYTORCH_ENABLE_MPS_FALLBACK=1`, so any
op that's not implemented in MPS falls back to the CPU instead of crashing.
Some RF-DETR internals (e.g. deformable attention) rely on this.

**Realistic expectations:**

- An M4 Pro / Max will be perhaps **5–15× slower per step** than a mid-range
  NVIDIA GPU on this workload. Plan for minutes-to-hours per epoch, not
  seconds.
- If you hit out-of-memory errors, drop `batch_size` to `1` and bump
  `grad_accum_steps` to `16`, or switch to `resolution: 336` (must stay
  divisible by 56).
- For a serious run (long epochs, big model), consider the
  [Colab notebook](https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/how-to-finetune-rf-detr-on-detection-dataset.ipynb)
  — free T4s train RF-DETR much faster than any Mac.
- Running on UW–Madison's **CHTC cluster** (`ap2002.chtc.wisc.edu`)? See
  [`chtc/README.md`](chtc/README.md) for a Docker-based HTCondor setup
  (build image → push to Docker Hub → `condor_submit chtc/train.sub`).

**Quick smoke test** to validate the full pipeline end-to-end in a few
minutes before committing to a long run:

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --epochs 2 \
    --batch-size 1 \
    --grad-accum-steps 1 \
    --output-dir outputs/smoke-test
```

Any YAML field can be overridden on the CLI:

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --dataset-dir data/my-dataset \
    --output-dir outputs/experiment1 \
    --epochs 30 \
    --batch-size 8 \
    --grad-accum-steps 2 \
    --tensorboard
```

To resume an interrupted run:

```bash
python scripts/train.py \
    --config configs/default.yaml \
    --resume outputs/experiment1/checkpoint.pth
```

## 5. Inspect checkpoints

After training you will find in `output_dir`:

- `checkpoint.pth` — latest epoch (full training state).
- `checkpoint_best_ema.pth` — best EMA weights.
- `checkpoint_best_regular.pth` — best raw weights.
- `checkpoint_best_total.pth` — **use this one for inference/export**.

## 6. Run inference

```bash
python scripts/predict.py \
    --weights outputs/basketball-v1/checkpoint_best_total.pth \
    --model   RFDETRMedium \
    --image   path/to/image.jpg \
    --classes data/basketball-detection-srfkd-1/train/_annotations.coco.json \
    --output  prediction.jpg
```

Add `--segmentation` when you trained an `RFDETRSeg*` model to render masks
instead of boxes.

## 7. Export to ONNX

```bash
pip install "rfdetr[onnxexport]"
python scripts/export.py \
    --weights outputs/basketball-v1/checkpoint_best_total.pth \
    --model   RFDETRMedium
```

## Model sizes (detection)

| Class            | Resolution | License    |
|------------------|-----------:|------------|
| `RFDETRNano`     | 384×384    | Apache 2.0 |
| `RFDETRSmall`    | 512×512    | Apache 2.0 |
| `RFDETRMedium`   | 576×576    | Apache 2.0 |
| `RFDETRLarge`    | 704×704    | Apache 2.0 |
| `RFDETRXLarge`   | 700×700    | PML 1.0 (needs `rfdetr[plus]`) |
| `RFDETR2XLarge`  | 880×880    | PML 1.0 (needs `rfdetr[plus]`) |

Segmentation counterparts: `RFDETRSegNano`, `RFDETRSegSmall`, `RFDETRSegMedium`,
`RFDETRSegLarge`, `RFDETRSegXLarge`, `RFDETRSeg2XLarge`.

## References

- [RF-DETR GitHub](https://github.com/roboflow/rf-detr)
- [RF-DETR docs](https://rfdetr.roboflow.com/)
- [Fine-tuning notebook](https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/how-to-finetune-rf-detr-on-detection-dataset.ipynb)
- Paper: [arXiv:2511.09554](https://arxiv.org/abs/2511.09554)
