# Datasets

Place your COCO-format datasets in this folder. RF-DETR expects each dataset to
have `train/`, `valid/`, and `test/` subdirectories, each containing an
`_annotations.coco.json` file and the corresponding images.

```
data/
└── my-dataset/
    ├── train/
    │   ├── _annotations.coco.json
    │   ├── image1.jpg
    │   └── ...
    ├── valid/
    │   ├── _annotations.coco.json
    │   └── ...
    └── test/
        ├── _annotations.coco.json
        └── ...
```

## Where to get a dataset

- Label your own images in [Roboflow](https://roboflow.com/annotate) and
  export in **COCO JSON** format.
- Pick a pre-labeled dataset from
  [Roboflow Universe](https://universe.roboflow.com/).
- Convert an existing dataset (YOLO, Pascal VOC, etc.) to COCO JSON using
  Roboflow or a tool like `fiftyone`.

You can also use `scripts/download_dataset.py` to pull a Roboflow Universe
dataset directly into this folder.
