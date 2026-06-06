import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Run fire & smoke detection on a video or image")
    parser.add_argument("--source", required=True, help="Path to video, image, or 0 for webcam")
    parser.add_argument("--weights", default="best.pt", help="Model weights path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="Device: 0 for GPU, cpu for CPU")
    parser.add_argument("--save", action="store_true", default=True, help="Save annotated output")
    parser.add_argument("--show", action="store_true", help="Display output in a window")
    parser.add_argument("--project", default="runs/predict", help="Output directory")
    parser.add_argument("--name", default="exp", help="Run name")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=args.save,
        show=args.show,
        project=args.project,
        name=args.name,
    )

    print(f"Results saved to {args.project}/{args.name}")
    return results


if __name__ == "__main__":
    main()
