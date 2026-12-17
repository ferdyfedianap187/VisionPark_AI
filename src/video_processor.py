from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Thread, Event, RLock
from time import monotonic
from uuid import uuid4
import math
import cv2
from src.parking_counter import Counts
from src.statistics import Statistics
from src.history_manager import HistoryManager
from src.utils import remove_temp


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int

    @property
    def duration(self):
        return self.frames / self.fps if self.fps > 0 else 0.0


def open_video(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Video tidak ditemukan: {path.name}')
    if path.suffix.lower() != '.mp4' or not path.stat().st_size:
        raise ValueError('Video kosong atau format bukan MP4.')
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError('Video tidak dapat dibuka. Periksa format atau codec MP4.')
    return cap


def inspect_video(path):
    cap = open_video(path)
    try:
        width, height, fps, frames = [cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT)]
        if not all(math.isfinite(x) and x > 0 for x in (width,height,fps,frames)):
            raise ValueError('Metadata video tidak valid atau video kosong.')
        ok, frame = cap.read()
        if not ok or frame is None or not frame.size:
            raise ValueError('Frame pertama tidak dapat dibaca.')
        return VideoInfo(int(width), int(height), float(fps), int(frames))
    finally:
        cap.release()


@dataclass(frozen=True)
class Settings:
    conf: float = 0.45
    imgsz: int = 640
    interval: int = 3
    smoothing: int = 5

    def __post_init__(self):
        if not 0 < self.conf <= 1 or self.imgsz < 32 or self.interval < 1 or self.smoothing < 1:
            raise ValueError('Pengaturan deteksi tidak valid.')


class VideoJob:
    """Satu worker per sesi. Tidak memanggil API Streamlit dari thread."""
    def __init__(self, path, name, info, settings, detector_factory, temporary=False, history=None):
        self.path, self.name, self.info, self.settings = Path(path), name, info, settings
        self.detector_factory, self.temporary = detector_factory, temporary
        self.history = history if history is not None else HistoryManager()
        self.id = str(uuid4())
        self.lock = RLock()
        self.stop_event = Event()
        self.stats = Statistics(settings.smoothing)
        self.counts = Counts()
        self.status = 'starting'
        self.error = ''
        self.warning = ''
        self.jpeg = None
        self.frame = 0
        self.last_detection_frame = 0
        self.elapsed = 0.0
        self.started = datetime.now().astimezone()
        self.heartbeat = monotonic()
        self.thread = Thread(target=self._run, daemon=True, name=f'visionpark-{self.id[:8]}')

    def start(self):
        try:
            self.thread.start()
        except Exception:
            if self.temporary:
                remove_temp(self.path)
            raise
        return self

    def touch(self):
        with self.lock:
            self.heartbeat = monotonic()

    def stop(self):
        with self.lock:
            if self.status in ('starting','running'):
                self.stop_event.set()
                self.status = 'stopping'

    def snapshot(self):
        with self.lock:
            return dict(id=self.id, name=self.name, status=self.status, error=self.error,
                        warning=self.warning, counts=self.counts, jpeg=self.jpeg, frame=self.frame,
                        last_detection_frame=self.last_detection_frame, total=self.info.frames,
                        processed=self.stats.n, elapsed=self.elapsed,
                        fps=self.stats.n/self.elapsed if self.elapsed else 0.0,
                        points=list(self.stats.points), averages=self.stats.averages(), settings=self.settings)

    def _run(self):
        cap = None
        t0 = monotonic()
        final = 'completed'
        try:
            if self.stop_event.is_set():
                return
            detector = self.detector_factory()
            if self.stop_event.is_set():
                return
            cap = open_video(self.path)
            with self.lock:
                if not self.stop_event.is_set():
                    self.status = 'running'
            index = 0
            while not self.stop_event.is_set():
                if monotonic() - self.heartbeat > 120:
                    self.stop_event.set()
                    final = 'stopped'
                    break
                # grab melewati frame tanpa mendekode ke array Python.
                if not cap.grab():
                    if index < self.info.frames - 1:
                        raise ValueError(f'Pembacaan video terputus pada frame {index}/{self.info.frames}.')
                    break
                index += 1
                if (index-1) % self.settings.interval == 0:
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        raise ValueError(f'Frame {index} gagal dibaca.')
                    annotated, counts = detector.predict(frame, self.settings.conf, self.settings.imgsz)
                    if self.stop_event.is_set():
                        break
                    # Simpan hanya JPEG terbaru, bukan seluruh video.
                    h,w = annotated.shape[:2]
                    if w > 1280:
                        annotated = cv2.resize(annotated,(1280, max(1,round(h*1280/w))))
                    ok, encoded = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if not ok:
                        raise ValueError('Frame hasil deteksi tidak dapat ditampilkan.')
                    with self.lock:
                        self.counts = counts
                        self.jpeg = encoded.tobytes()
                        self.last_detection_frame = index
                        self.stats.add(index, (index-1)/self.info.fps, counts)
                with self.lock:
                    self.frame = index
                    self.elapsed = monotonic()-t0
            if self.stop_event.is_set():
                final = 'stopped'
            elif not self.stats.n:
                raise ValueError('Tidak ada frame yang berhasil diproses.')
        except Exception as exc:
            final = 'stopped' if self.stop_event.is_set() else 'error'
            if final == 'error':
                with self.lock:
                    self.error = str(exc)
        finally:
            if cap is not None:
                cap.release()
            if self.temporary:
                remove_temp(self.path)
            elapsed = monotonic()-t0
            with self.lock:
                # Stop yang masuk sebelum finalisasi juga membatalkan penyimpanan.
                if self.stop_event.is_set():
                    final = 'stopped'
                self.elapsed = elapsed
                if final == 'completed':
                    try:
                        self.history.save(dict(session_id=self.id,date=self.started.date().isoformat(),
                            start_time=self.started.isoformat(timespec='seconds'),video_name=self.name,
                            frames_processed=self.stats.n, duration_seconds=round(elapsed,3), **self.stats.averages()))
                    except Exception as exc:
                        self.warning = f'Deteksi selesai, tetapi riwayat gagal disimpan: {exc}'
                self.status = final
