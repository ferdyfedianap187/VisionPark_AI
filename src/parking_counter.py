from dataclasses import dataclass
from collections import deque

EXPECTED_NAMES = {0: 'empty', 1: 'moving_car', 2: 'occupied'}


def validate_names(names):
    actual = dict(enumerate(names)) if isinstance(names, (list, tuple)) else {int(k): str(v) for k, v in names.items()}
    if actual != EXPECTED_NAMES:
        raise ValueError(f'Metadata kelas tidak sesuai. Diharapkan {EXPECTED_NAMES}; ditemukan {actual}. Deteksi diblokir agar statistik tidak salah.')
    return actual


@dataclass(frozen=True)
class Counts:
    empty: int = 0
    occupied: int = 0
    moving_car: int = 0

    @property
    def total(self):
        return self.empty + self.occupied

    @property
    def occupancy(self):
        return 100 * self.occupied / self.total if self.total else 0.0

    @property
    def availability(self):
        return 100 * self.empty / self.total if self.total else 0.0


def count_classes(class_ids, names):
    names = validate_names(names)
    counts = {name: 0 for name in names.values()}
    for class_id in class_ids:
        if int(class_id) not in names:
            raise ValueError(f'Class ID tidak dikenal: {class_id}')
        counts[names[int(class_id)]] += 1
    return Counts(**counts)


def parking_status(rate):
    if rate <= 30:
        return 'Area parkir masih lengang', '#34d399'
    if rate <= 70:
        return 'Area parkir mulai ramai', '#fbbf24'
    return 'Area parkir hampir penuh', '#fb7185'


class Smoother:
    """Rata-rata bergerak hanya untuk visual tren, bukan kartu atau riwayat."""
    def __init__(self, window=5):
        self.values = deque(maxlen=max(1, window))

    def add(self, rate):
        self.values.append(rate)
        return sum(self.values) / len(self.values)
