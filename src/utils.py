from pathlib import Path
import tempfile
import os

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'models' / 'best.pt'
DEFAULT_VIDEO = ROOT / 'assets' / 'videos' / 'parking_1920_1080_loop.mp4'
IMAGES = ROOT / 'assets' / 'images'
HISTORY_PATH = ROOT / 'data' / 'history' / 'detection_history.csv'
MAX_UPLOAD_MB = 250


def make_upload_file(upload):
    """Salin upload ke disk tanpa membuat salinan bytes video penuh di RAM."""
    if not upload.name.lower().endswith('.mp4'):
        raise ValueError('Format tidak didukung. Pilih video MP4.')
    if not 0 < upload.size <= MAX_UPLOAD_MB * 1024**2:
        raise ValueError(f'Ukuran video harus lebih dari 0 dan maksimal {MAX_UPLOAD_MB} MB.')
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix='.mp4', prefix='visionpark_', delete=False) as tmp:
            path = Path(tmp.name)
            tmp.write(upload.getbuffer())
        return path
    except Exception:
        if path is not None:
            remove_temp(path)
        raise


def remove_temp(path):
    if path is not None:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            # Jangan menutupi error deteksi dengan error penghapusan.
            pass


def duration_text(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'
