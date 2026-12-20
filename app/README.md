# Приложение — Этап 05

Локальный веб-интерфейс на Streamlit для запуска выбранной модели `h3_yolo11s_640` (`experiment_results/best.pt`).

## Компоненты
- `app/main.py` — UI, валидация входных файлов, вызов `YOLO11s`, отрисовка боксов, таблица, график и выгрузка CSV.
- `experiment_results/best.pt` — веса лучшей модели.
- `experiment_results/selection.json` — параметры по умолчанию (`imgsz`, `conf`, `iou`).

## Запуск
```powershell
.\.venv\Scripts\streamlit.exe run .\app\main.py