import argparse
import json
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Инференс выбранной модели PCB")
    parser.add_argument("--source", required=True, help="Путь к изображению или папке")
    parser.add_argument("--weights", default=str(Path(__file__).with_name("best.pt")))
    parser.add_argument("--meta", default=str(Path(__file__).with_name("selection.json")))
    args = parser.parse_args()

    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        imgsz=meta["imgsz"],
        conf=meta["conf"],
        iou=meta["iou"],
        save=True,
    )
    print(f"Обработано кадров: {len(results)}")


if __name__ == "__main__":
    main()
