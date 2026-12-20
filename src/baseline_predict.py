from pathlib import Path
from typing import Any
from ultralytics import YOLO


def predict_pcb(
    image_path: str | Path,
    weights_path: str | Path = "models/baseline_yolo11n/best.pt",
    conf: float = 0.25,
    save_dir: str | Path = "runs/baseline_predict",
) -> dict[str, Any]:
    model = YOLO(str(weights_path))
    results = model.predict(
        source=str(image_path),
        conf=conf,
        save=True,
        project=str(Path(save_dir).parent),
        name=Path(save_dir).name,
        exist_ok=True,
        verbose=False,
    )
    r = results[0]
    names = r.names
    detections = []
    for box in r.boxes:
        cls_id = int(box.cls[0].item())
        xyxy = [round(float(x), 2) for x in box.xyxy[0].tolist()]
        detections.append(
            {
                "class_id": cls_id,
                "class_name": names[cls_id],
                "confidence": round(float(box.conf[0].item()), 4),
                "bbox_xyxy": xyxy,
            }
        )
    vis_path = Path(r.save_dir) / Path(image_path).name
    return {"image": str(image_path), "vis_image": str(vis_path), "detections": detections}
