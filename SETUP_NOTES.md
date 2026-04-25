# RF-DETR Basketball Fine-Tuning — Setup Notes

A condensed record of how this repo was put together and how to run it, so
future-me (or anyone picking this up) doesn't have to re-derive the
decisions.

---

## Goal

Fine-tune [RF-DETR](https://github.com/roboflow/rf-detr) on the
[basketball-detection-srfkd](https://universe.roboflow.com/basketball-6vyfz/basketball-detection-srfkd)
dataset (v1), with two execution targets:

1. **Local Apple Silicon Mac (M4)** — for smoke tests and iteration.
2. **UW–Madison CHTC cluster** (`ap2002.chtc.wisc.edu`, user `twu353`) — for
   serious training, via HTCondor + a Docker image on Docker Hub.

---

## Project layout

```
rf-detr/
├── README.md                 # User-facing project docs
├── SETUP_NOTES.md            # (this file)
├── requirements.txt          # Python deps (rfdetr, supervision, pyyaml, ...)
├── .gitignore
├── configs/
│   ├── default.yaml          # Mac/MPS defaults (RFDETRNano, batch 2, grad_accum 8)
│   └── chtc.yaml             # CUDA defaults (RFDETRMedium, batch 8, grad_accum 2)
├── rfdetr_project/
│   ├── __init__.py
│   └── config.py             # YAML loader + model-class resolver
├── scripts/
│   ├── train.py              # Fine-tune (reads a YAML config, CLI overrides)
│   ├── predict.py            # Run a trained checkpoint on an image
│   ├── export.py             # ONNX export
│   ├── download_dataset.py   # Generic Roboflow Universe downloader
│   └── download_basketball.sh# One-liner for this specific dataset (v1)
├── docker/
│   └── Dockerfile            # PyTorch-CUDA + rfdetr; code NOT baked in
├── chtc/
│   ├── README.md             # Docker-based HTCondor workflow
│   ├── train.sh              # Entry point run inside the container
│   └── train.sub             # HTCondor submit file (universe = container)
├── data/                     # Datasets (gitignored)
│   └── Basketball-detection-1/{train,valid,test}/_annotations.coco.json
├── outputs/                  # Mac training artifacts (gitignored)
└── runs/                     # CHTC training artifacts returned via HTCondor
```

---

## Key design decisions

| Decision | Why |
|----------|-----|
| Use the official `rfdetr` package instead of cloning the repo | Clean `model.train(dataset_dir=..., epochs=..., ...)` API; upgrades are `pip install -U rfdetr`. |
| Wrap everything in a YAML config + thin CLI | Same code path on Mac and CHTC; differences live entirely in `configs/*.yaml`. |
| Dataset format: COCO JSON | What `rfdetr` expects (`train/valid/test` + `_annotations.coco.json`). Roboflow exports this directly. |
| Local default = `RFDETRNano`, `device: mps`, `batch_size=2`, `grad_accum_steps=8`, `gradient_checkpointing=true` | M4 unified memory + MPS op support makes the smallest variant practical. Target effective batch size ~16. |
| Auto-set `PYTORCH_ENABLE_MPS_FALLBACK=1` in `scripts/train.py` when `device=mps` | Some RF-DETR ops (e.g. deformable attention) aren't implemented on MPS. Fallback to CPU for those ops prevents crashes. |
| CHTC default = `RFDETRMedium`, `device: cuda`, `batch_size=8`, `grad_accum_steps=2` | Typical CHTC GPU slot has ≥16 GB VRAM; this is the sweet spot for AP/latency. |
| CHTC uses `universe = container` + Docker Hub image | Same pattern that worked for the user's prior YOLO training; avoids the fragility of shipping conda envs to heterogeneous execute nodes. |
| Docker image contains deps only — code is transferred per job | Iterate on code without rebuilding/pushing the image. |
| `transfer_output_files = runs`, `when_to_transfer_output = ON_EXIT_OR_EVICT` | Checkpoints survive preemption on backfilled GPUs (`+is_resumable = true`). |

---

## Local workflow (Mac M4)

```bash
# One-time
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download dataset
pip install roboflow
export ROBOFLOW_API_KEY=<key from https://app.roboflow.com/settings/api>
./scripts/download_basketball.sh        # -> data/Basketball-detection-1/

# Smoke test (a few minutes)
python scripts/train.py \
    --config configs/default.yaml \
    --epochs 2 --batch-size 1 --grad-accum-steps 1 \
    --output-dir outputs/smoke-test

# Full local run
python scripts/train.py --config configs/default.yaml

# Inference
python scripts/predict.py \
    --weights outputs/basketball-v1/checkpoint_best_total.pth \
    --model   RFDETRNano \
    --image   path/to/frame.jpg \
    --classes data/Basketball-detection-1/train/_annotations.coco.json \
    --output  prediction.jpg
```

Expect **5–15× slower per step** on M4 than a mid-range NVIDIA GPU. Use the
Mac only for pipeline validation; do real training on CHTC or Colab.

---

## CHTC workflow (Docker + HTCondor)

### Prereqs

- **Docker Hub account**. Based on the prior YOLO submit file, the username
  is `930404d`. Verify with `docker info | grep Username` or check
  <https://hub.docker.com/u/930404d>.
- SSH access to `ap2002.chtc.wisc.edu` as `twu353` (set up in Cursor via
  Remote-SSH → add Host block to `~/.ssh/config`).

### 1. Build & push the Docker image (on the Mac, one-time)

Apple Silicon → x86 CUDA image requires `buildx` with an explicit platform:

```bash
cd /Users/diegowu/rf-detr
docker login
docker buildx create --use --name rfdetr-builder   # first time only
docker buildx build \
    --platform linux/amd64 \
    -t 930404d/rfdetr-train:latest \
    -f docker/Dockerfile \
    --push \
    .
docker buildx imagetools inspect 930404d/rfdetr-train:latest  # verify amd64
```

Make the Docker Hub repo **Public** (Settings → Visibility) — HTCondor pulls
anonymously, so a private repo causes "failed to download docker image"
holds.

Then set the image in `chtc/train.sub`:

```
docker_image = 930404d/rfdetr-train:latest
```

Rebuild + push only when `requirements.txt` or the Dockerfile changes.

### 2. Upload the project to the access point

```bash
rsync -avz --exclude '.venv' --exclude 'outputs' --exclude 'runs' \
    /Users/diegowu/rf-detr/ twu353@ap2002.chtc.wisc.edu:~/rf-detr/
```

(Or `scp -r ./ twu353@ap2002.chtc.wisc.edu:./` — which is what was used in
this session.)

This includes `data/Basketball-detection-1/` so HTCondor will transfer it
into the job. If the dataset grows past a few hundred MB, move it to
`/staging/twu353/` and have `chtc/train.sh` pull from there.

### 3. Submit the training job (on the access point)

```bash
ssh twu353@ap2002.chtc.wisc.edu
cd ~/rf-detr
mkdir -p logs
condor_submit chtc/train.sub
```

Monitor:

```bash
condor_q                          # queued / running
condor_q -hold                    # any held jobs + reason
condor_tail -f <ClusterId>.0      # live stdout
tail -f logs/<ClusterId>.out      # same thing via the streamed log
```

When the job finishes (or gets evicted), HTCondor rsyncs `runs/` back to
`~/rf-detr/runs/` on the access point.

### 4. Pull results back to the Mac

```bash
rsync -avz twu353@ap2002.chtc.wisc.edu:~/rf-detr/runs/ \
    /Users/diegowu/rf-detr/runs/
```

---

## Cursor Remote-SSH (UI setup)

1. Install the Anysphere Remote-SSH extension (`@id:anysphere.remote-ssh`),
   not the Microsoft fork.
2. `⌘⇧P` → **`Remote-SSH: Open SSH Configuration File...`** → pick
   `~/.ssh/config` → paste:

   ```text
   Host ap2002.chtc.wisc.edu
     HostName ap2002.chtc.wisc.edu
     User twu353
     IdentityFile ~/.ssh/id_ed25519
     ServerAliveInterval 60
     ServerAliveCountMax 5
   ```

3. `⌘⇧P` → **`Remote-SSH: Connect to Host...`** → pick the host. Select
   Linux as the remote platform on first connect.
4. `⌘O` on the new window → type `/home/twu353/rf-detr` to open the project.

Troubleshooting: if the remote Cursor server hangs, run
**`Remote-SSH: Kill VS Code Server on Host...`** and reconnect.

---

## Key files cheat sheet

| Change | Edit |
|--------|------|
| Dataset path | `configs/default.yaml` and/or `configs/chtc.yaml` → `dataset_dir` |
| Model size | `configs/*.yaml` → `model:` (e.g. `RFDETRLarge`, `RFDETRSegMedium`) |
| Epochs / batch | `configs/*.yaml` or CLI (`--epochs`, `--batch-size`, `--grad-accum-steps`) |
| CHTC GPU VRAM requirement | `chtc/train.sub` → `gpus_minimum_memory = 24000` for 24 GB |
| CHTC CPUs / RAM / disk | `chtc/train.sub` → `request_cpus/memory/disk` |
| Dockerfile deps | `docker/Dockerfile` → rebuild & push image |

---

## Outstanding / nice-to-have

- [ ] Confirm Docker Hub username `930404d` and drop it into `chtc/train.sub`
      (currently `CHANGE_ME/rfdetr-train:latest`).
- [ ] Decide if the dataset should move to `/staging/twu353/` (only if it
      grows past ~500 MB).
- [ ] Optional: GitHub Action to auto-rebuild and push the Docker image on
      commits to `main`.
- [ ] Optional: enrol in CHTC GPU Lab for faster matching; then uncomment
      `+WantGPULab = true` / `+GPUJobLength = "short"` in `chtc/train.sub`.

---

## References

- RF-DETR repo: <https://github.com/roboflow/rf-detr>
- RF-DETR docs: <https://rfdetr.roboflow.com/>
- Fine-tuning Colab: <https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/how-to-finetune-rf-detr-on-detection-dataset.ipynb>
- Dataset: <https://universe.roboflow.com/basketball-6vyfz/basketball-detection-srfkd>
- CHTC guides: <https://chtc.cs.wisc.edu/uw-research-computing/guides>
- PyTorch MPS docs: <https://pytorch.org/docs/stable/notes/mps.html>
