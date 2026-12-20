import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = ROOT / "experiment_results" / "best.pt"
SELECTION_PATH = ROOT / "experiment_results" / "selection.json"
MAX_BYTES = 30 * 1024 * 1024
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@st.cache_resource
def load_model_and_config(weights_path: Path, selection_path: Path):
    if not weights_path.exists():
        raise FileNotFoundError(f"Не найден файл весов: {weights_path}")
    cfg = {"imgsz": 640, "conf": 0.001, "iou": 0.7}
    if selection_path.exists():
        try:
            loaded = json.loads(selection_path.read_text(encoding="utf-8"))
            for key in ("imgsz", "conf", "iou"):
                if key in loaded:
                    cfg[key] = loaded[key]
        except json.JSONDecodeError as exc:
            raise ValueError(f"Повреждён selection.json: {exc}") from exc
    model = YOLO(str(weights_path))
    return model, cfg


def decode_image(raw_bytes: bytes, filename: str) -> Image.Image:
    if not raw_bytes:
        raise ValueError("Файл пустой (0 байт).")
    if len(raw_bytes) > MAX_BYTES:
        raise ValueError(f"Файл превышает лимит {MAX_BYTES // (1024 * 1024)} МБ.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(
            f"Неподдерживаемый формат '{ext}'. Допустимы: {', '.join(sorted(ALLOWED_EXT))}."
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Не удалось прочитать изображение — файл повреждён или не является картинкой.") from exc


st.set_page_config(page_title="PCB Defect Detection — Stage 05", layout="wide")
st.title("Детекция дефектов печатных плат (h3_yolo11s_640)")

try:
    model, default_cfg = load_model_and_config(WEIGHTS_PATH, SELECTION_PATH)
except Exception as exc:
    st.error(f"Ошибка инициализации модели: {exc}")
    st.stop()

with st.sidebar:
    st.header("Параметры инференса")
    conf = st.slider("Порог уверенности (conf)", 0.001, 0.95, float(default_cfg["conf"]), 0.005)
    iou = st.slider("Порог IoU (NMS)", 0.1, 0.95, float(default_cfg["iou"]), 0.05)
    imgsz = st.selectbox(
        "Размер входа (imgsz)",
        [640, 960],
        index=0 if int(default_cfg["imgsz"]) == 640 else 1,
    )
    device_label = st.selectbox("Устройство", ["0 (GPU)", "cpu"], index=0)

uploaded = st.file_uploader(
    "Загрузите изображение печатной платы",
    type=[ext.lstrip(".") for ext in sorted(ALLOWED_EXT)],
)

if uploaded is None:
    st.info("Загрузите изображение для запуска детекции.")
    st.stop()

try:
    image = decode_image(uploaded.getvalue(), uploaded.name)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

run_device = 0 if device_label.startswith("0") else "cpu"

try:
    results = model.predict(
        source=np.array(image),
        imgsz=int(imgsz),
        conf=float(conf),
        iou=float(iou),
        device=run_device,
        workers=0,
        verbose=False,
    )
except Exception as exc:
    err_text = str(exc).lower()
    if "out of memory" in err_text or "cuda" in err_text:
        st.error("Не хватило видеопамяти GPU. Переключите устройство на `cpu` или уменьшите `imgsz`.")
    else:
        st.error(f"Ошибка при выполнении инференса: {exc}")
    st.stop()

res = results[0]
annotated = Image.fromarray(res.plot()[:, :, ::-1])

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Исходное изображение")
    st.image(image, use_container_width=True)
with col_right:
    st.subheader("Выделенные дефекты")
    st.image(annotated, use_container_width=True)

names = res.names or {}
detections = []
if res.boxes is not None and len(res.boxes) > 0:
    xyxy = res.boxes.xyxy.cpu().numpy()
    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
    confs = res.boxes.conf.cpu().numpy()
    for (x1, y1, x2, y2), cid, score in zip(xyxy, cls_ids, confs):
        detections.append(
            {
                "class_id": cid,
                "class_name": names.get(cid, str(cid)),
                "confidence": round(float(score), 4),
                "x1": round(float(x1), 1),
                "y1": round(float(y1), 1),
                "x2": round(float(x2), 1),
                "y2": round(float(y2), 1),
            }
        )

elapsed_ms = sum(res.speed.values()) if getattr(res, "speed", None) else 0.0
st.caption(f"Найдено объектов: {len(detections)} | Время инференса (Ultralytics): {elapsed_ms:.1f} мс")

if detections:
    df = pd.DataFrame(detections)
    st.subheader("Таблица детекций")
    st.dataframe(df, use_container_width=True)
    st.subheader("Распределение по классам")
    st.bar_chart(df["class_name"].value_counts())
    st.download_button(
        "Скачать CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"{Path(uploaded.name).stem}_detections.csv",
        mime="text/csv",
    )
else:
    st.warning("С текущими параметрами `conf`/`iou` дефекты не обнаружены.")