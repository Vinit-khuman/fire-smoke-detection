# Fire & Smoke Detection — YOLOv26n

Real-time fire and smoke detection trained on a merged dataset of **8,400+ annotated images** using the YOLO26n architecture. Detects two classes: **fire** and **smoke**.

---

## Results

| Metric | Value |
|---|---|
| mAP50 | see `assets/results.csv` |
| Classes | fire, smoke |
| Input size | 640 × 640 |
| Architecture | YOLO26n |

Training plots are in [assets/](assets/).

---

## Project Structure

```
fire-smoke-detection/
├── train.py          # Training script
├── predict.py        # Inference script
├── data.yaml         # Dataset config (update paths to your dataset)
├── requirements.txt
├── assets/           # Training curves and label plots
└── best.pt           # Trained weights (download from Releases)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

The dataset was built and exported from [Roboflow](https://roboflow.com) (8,427 images, YOLO format).  
Download and extract it so you have:

```
merged/
├── train/images/
├── valid/images/
└── test/images/
```

Then update `data.yaml` with the correct paths if needed.

### 3. Download base model

```bash
# Ultralytics will auto-download on first run, or:
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo26n.pt
```

### 4. Train

```bash
python train.py --model yolo26n.pt --data data.yaml --epochs 100 --batch 20
```

Resume a cancelled run:

```bash
python train.py --resume --project runs/train --name fire_smoke_v1
```

### 5. Run inference

```bash
# On a video file
python predict.py --source fire_test.mp4 --weights best.pt --conf 0.25

# On a webcam
python predict.py --source 0 --weights best.pt --show
```

---

## Training on Kaggle (free GPU)

1. Upload the dataset to Kaggle as a dataset (or link the Roboflow export).
2. Upload `yolo26n.pt` as a separate Kaggle dataset.
3. Add both as inputs to your notebook.
4. Run `train.py` with paths pointing to `/kaggle/input/...`.
5. To resume after a session ends: download `last.pt` from the output panel, re-upload as a new Kaggle dataset, and pass `--resume`.

---

## Augmentation Strategy

The model was trained with augmentations tuned for fire/smoke characteristics (small objects, far distances, colour variation):

| Parameter | Value |
|---|---|
| HSV saturation | 0.85 |
| HSV value | 0.50 |
| Scale | 0.70 |
| Mosaic | 1.0 |
| Copy-paste | 0.30 |
| Auto-augment | RandAugment |

---

## License

Dataset sourced from Roboflow (Private). Model weights released under MIT.
