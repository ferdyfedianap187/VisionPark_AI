import csv
import os
import tempfile
from pathlib import Path
from threading import RLock
from src.utils import HISTORY_PATH

FIELDS = ['session_id','date','start_time','video_name','frames_processed','avg_empty','avg_occupied','avg_moving_car','avg_occupancy','duration_seconds']
_LOCK = RLock()


class HistoryManager:
    def __init__(self, path=HISTORY_PATH):
        self.path = Path(path)

    def read(self):
        with _LOCK:
            if not self.path.exists():
                return []
            with self.path.open(encoding='utf-8-sig', newline='') as f:
                return list(csv.DictReader(f))

    def _write(self, rows):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='', dir=self.path.parent, delete=False) as f:
                temp = Path(f.name)
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temp, self.path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def save(self, row):
        with _LOCK:
            rows = self.read()
            if not any(r['session_id'] == row['session_id'] for r in rows):
                self._write(rows + [row])

    def delete(self, ids):
        with _LOCK:
            self._write([r for r in self.read() if r['session_id'] not in ids])
