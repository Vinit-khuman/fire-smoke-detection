import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO fire & smoke detection model")
    parser.add_argument("--model", default="yolo26n.pt", help="Base model weights path")
    parser.add_argument("--data", default="data.yaml", help="Dataset config path")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--device", default="0", help="Device: 0 for GPU, cpu for CPU")
    parser.add_argument("--project", default="runs/train", help="Output directory")
    parser.add_argument("--name", default="fire_smoke_v1", help="Run name")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if it exists")
    return parser.parse_args()


def main():
    args = parse_args()

    last_pt = Path(args.project) / args.name / "weights" / "last.pt"

    if args.resume and last_pt.exists():
        print(f"Resuming from {last_pt}")
        model = YOLO(str(last_pt))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=2,
            device=args.device,
            project=args.project,
            name=args.name,
            patience=15,
            cos_lr=True,
            close_mosaic=10,

            # Augmentation tuned for small, far, colour-varied fire/smoke
            hsv_h=0.02,
            hsv_s=0.85,
            hsv_v=0.50,
            scale=0.70,
            degrees=5.0,
            translate=0.10,
            fliplr=0.50,
            mosaic=1.0,
            copy_paste=0.30,
            erasing=0.30,
            auto_augment="randaugment",
        )

    print("Training complete — best weights saved to:", Path(args.project) / args.name / "weights" / "best.pt")


if __name__ == "__main__":
    main()
