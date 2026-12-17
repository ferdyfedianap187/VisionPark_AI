from pathlib import Path
from threading import Lock
import cv2
import numpy as np
from src.parking_counter import count_classes, validate_names

COLORS = {'empty': (68, 220, 65), 'occupied': (45, 45, 245), 'moving_car': (0, 190, 255)}


class Detector:
    def __init__(self, path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'Model tidak ditemukan: {path}')
        from ultralytics import YOLO
        # Hanya checkpoint lokal yang disediakan pengguna; tidak ada fallback model.
        self.model = YOLO(str(path), task='detect')
        self.names = validate_names(self.model.names)
        self.lock = Lock()  # Predictor YOLO tidak dipakai paralel antar sesi.

    def predict(self, frame, conf=0.45, imgsz=640):
        with self.lock:
            result = self.model.predict(source=frame, conf=conf, imgsz=imgsz,
                                        device='cpu', verbose=False, save=False)[0]
            boxes = result.boxes
            if boxes is None:
                return frame.copy(), count_classes([], self.names)
            coords = boxes.xyxy.detach().cpu().numpy()
            ids = np.asarray(boxes.cls.detach().cpu().numpy(), dtype=int)
            scores = boxes.conf.detach().cpu().numpy()
        counts = count_classes(ids, self.names)
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        scale = max(0.4, min(0.8, w / 1500))
        for xyxy, cid, score in zip(coords, ids, scores):
            x1, y1, x2, y2 = map(int, xyxy)
            x1, x2 = max(0, min(w-1, x1)), max(0, min(w-1, x2))
            y1, y2 = max(0, min(h-1, y1)), max(0, min(h-1, y2))
            name = self.names[int(cid)]
            color = COLORS[name]
            label = f'{name.replace("_", " ").upper()} {score:.0%}'
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            top = max(0, y1-th-baseline-6)
            cv2.rectangle(annotated, (x1, top), (min(w-1,x1+tw+6), min(h-1,top+th+baseline+6)), color, -1)
            cv2.putText(annotated, label, (x1+3, min(h-1,top+th+2)), cv2.FONT_HERSHEY_SIMPLEX, scale, (10,10,10), 1, cv2.LINE_AA)
        return annotated, counts


class DetectorResource:
    """Resource yang di-cache Streamlit; model dimuat lazy oleh worker CPU."""
    def __init__(self, path):
        self.path = path
        self._detector = None
        self._load_lock = Lock()

    def get(self):
        with self._load_lock:
            if self._detector is None:
                self._detector = Detector(self.path)
            return self._detector
